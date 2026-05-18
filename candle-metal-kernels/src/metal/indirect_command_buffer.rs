//! Indirect Command Buffer (ICB) wrapper.
//!
//! ICBs hold pre-recorded compute dispatches that can be replayed via
//! `ComputeCommandEncoder::execute_commands_in_buffer` with O(1) CPU cost
//! per execute call. Each `MTLIndirectComputeCommand` inside an ICB binds
//! a pipeline state + kernel buffers + threadgroup count at record time,
//! so the per-dispatch encoding work is paid once at ICB build time and
//! amortized over every replay.
//!
//! Validated 2026-05-10 in lumen-rs Phase 17 PoC #3:
//! - 64 commands × 4 distinct weight buffers
//! - Bit-identical to standard `dispatchThreadgroups` output
//! - Per-dispatch CPU savings ≈ 8.5 µs (real qmv_fast on M3 Max)
//! - Projected 27B Dense decode: +13.9% throughput
//!
//! Pipeline state used inside an ICB MUST be created via
//! `Device::new_compute_pipeline_state_with_function_for_icb` (sets
//! `supportIndirectCommandBuffers=true` on the pipeline descriptor).
//! Plain function-based pipelines crash at `setComputePipelineState`
//! when assigned to an indirect compute command.

use crate::metal::{Buffer, ComputePipeline};
use crate::MetalKernelError;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLDevice, MTLIndirectCommandBuffer as MTLIndirectCommandBufferTrait,
    MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLIndirectComputeCommand,
    MTLResourceOptions, MTLSize,
};

#[derive(Clone)]
pub struct IndirectCommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLIndirectCommandBufferTrait>>,
    capacity: usize,
}

impl IndirectCommandBuffer {
    /// Allocate an ICB sized for `max_commands` `concurrentDispatch` entries.
    /// `max_kernel_buffer_bind_count` is the maximum number of distinct
    /// kernel buffers any single command in this ICB will bind (e.g., 7
    /// for `affine4_qmv_fast_bf16in_bf16out`).
    pub fn new(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        max_commands: usize,
        max_kernel_buffer_bind_count: usize,
    ) -> Result<Self, MetalKernelError> {
        let desc = MTLIndirectCommandBufferDescriptor::new();
        desc.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        desc.setInheritPipelineState(false);
        desc.setInheritBuffers(false);
        desc.setMaxKernelBufferBindCount(max_kernel_buffer_bind_count);

        let raw = unsafe {
            device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &desc,
                max_commands,
                MTLResourceOptions::StorageModePrivate,
            )
        }
        .ok_or_else(|| {
            MetalKernelError::FailedToCreateResource("MTLIndirectCommandBuffer".to_string())
        })?;

        Ok(Self {
            raw,
            capacity: max_commands,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Record a single concurrent compute dispatch into the ICB at `index`.
    /// `buffers` is a slice of (buffer_ref, byte_offset, kernel_index)
    /// tuples — one per kernel-side `device const T*` argument. The pipeline
    /// must have been built with `supportIndirectCommandBuffers=true`.
    pub fn record_compute(
        &self,
        index: usize,
        pipeline: &ComputePipeline,
        buffers: &[(&Buffer, usize, usize)],
        threadgroups_per_grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) {
        self.record_compute_full(
            index,
            pipeline,
            buffers,
            &[],
            threadgroups_per_grid,
            threads_per_threadgroup,
        );
    }

    /// Like [`Self::record_compute`] but also declares per-command
    /// `threadgroup` memory bindings. `threadgroup_memory_lengths` is a slice
    /// of `(byte_length, atIndex)` tuples — one per `threadgroup T*` kernel
    /// argument. Required for kernels that use shared/threadgroup memory
    /// (e.g., RmsNorm partial-sum reductions). For kernels that don't use
    /// threadgroup memory, prefer the shorter [`Self::record_compute`].
    pub fn record_compute_full(
        &self,
        index: usize,
        pipeline: &ComputePipeline,
        buffers: &[(&Buffer, usize, usize)],
        threadgroup_memory_lengths: &[(usize, usize)],
        threadgroups_per_grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) {
        assert!(
            index < self.capacity,
            "ICB record index {index} exceeds capacity {}",
            self.capacity
        );
        let icc = unsafe { self.raw.indirectComputeCommandAtIndex(index) };
        icc.setComputePipelineState(pipeline.as_ref());
        for (buf, offset, kernel_index) in buffers {
            unsafe {
                icc.setKernelBuffer_offset_atIndex(buf.as_ref(), *offset, *kernel_index);
            }
        }
        for (length, kernel_index) in threadgroup_memory_lengths {
            unsafe {
                icc.setThreadgroupMemoryLength_atIndex(*length, *kernel_index);
            }
        }
        icc.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            threadgroups_per_grid,
            threads_per_threadgroup,
        );
    }

    /// Borrow the raw protocol object (used by encoder.execute_commands_in_buffer).
    pub fn as_ref(&self) -> &ProtocolObject<dyn MTLIndirectCommandBufferTrait> {
        &self.raw
    }
}

unsafe impl Send for IndirectCommandBuffer {}
unsafe impl Sync for IndirectCommandBuffer {}
