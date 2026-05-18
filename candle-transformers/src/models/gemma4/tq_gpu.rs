//! GPU-accelerated TurboQuant using candle Tensor operations.
//!
//! All operations stay on GPU (Metal/CUDA) -- no CPU transfer during inference.
//! Uses `turboquant_core` for offline codebook/rotation computation, then
//! transfers the resulting tables to GPU tensors.

use candle::{DType, Device, Result, Tensor};

/// GPU-resident TurboQuant compressor/scorer.
///
/// Holds the rotation matrix and Lloyd-Max codebook as GPU tensors.
/// All compress/score/weighted_sum operations are pure tensor ops.
pub struct GpuTurboQuant {
    /// Orthogonal rotation matrix [head_dim, head_dim], f32.
    rotation: Tensor,
    /// Lloyd-Max centroids [n_levels], f32.
    centroids: Tensor,
    /// Lloyd-Max decision boundaries [n_levels + 1], f32.
    boundaries: Tensor,
    pub n_levels: usize,
    pub head_dim: usize,
}

impl GpuTurboQuant {
    /// Create a new GPU TurboQuant instance.
    ///
    /// Computes the Lloyd-Max codebook and rotation matrix on CPU using
    /// `turboquant_core`, then transfers them to the specified GPU device.
    pub fn new(
        head_dim: usize,
        bits: u32,
        seed: u64,
        lloyd_max_iter: usize,
        device: &Device,
    ) -> Result<Self> {
        let n_levels = 1usize << bits;

        // Compute codebook on CPU
        let codebook = turboquant_core::lloyd_max::LloydMaxCodebook::compute(bits, lloyd_max_iter)
            .map_err(|e| candle::Error::Msg(format!("Lloyd-Max codebook error: {e}")))?;
        let centroids_f32: Vec<f32> = codebook.centroids.iter().map(|&x| x as f32).collect();
        let boundaries_f32: Vec<f32> = codebook.boundaries.iter().map(|&x| x as f32).collect();

        let centroids =
            Tensor::from_vec(centroids_f32, (n_levels,), &Device::Cpu)?.to_device(device)?;
        let boundaries =
            Tensor::from_vec(boundaries_f32, (n_levels + 1,), &Device::Cpu)?.to_device(device)?;

        // Compute rotation matrix on CPU
        let rot = turboquant_core::rotation::RotationMatrix::random(head_dim, seed);
        let rotation = Tensor::from_vec(rot.matrix.clone(), (head_dim, head_dim), &Device::Cpu)?
            .to_device(device)?;

        Ok(Self {
            rotation,
            centroids,
            boundaries,
            n_levels,
            head_dim,
        })
    }

    /// Quantize normalized scalars via boundary comparison.
    ///
    /// Input: [*, dim] f32 tensor of normalized values.
    /// Output: [*, dim] u32 tensor of code indices.
    fn quantize_gpu(&self, normalized: &Tensor) -> Result<Tensor> {
        // Compare each value against boundaries to find the bin.
        // boundaries[0] = -INF, boundaries[n_levels] = +INF
        // For each value x, code = sum(x >= boundaries[1..n_levels]) clamped to [0, n_levels-1]
        let inner_boundaries = self.boundaries.narrow(0, 1, self.n_levels - 1)?; // [n_levels-1]
        let shape = normalized.shape().clone();
        let flat = normalized.flatten_all()?; // [N]
        let n = flat.dim(0)?;

        // [N, 1] >= [1, n_levels-1] -> [N, n_levels-1] bool
        let flat_2d = flat.reshape((n, 1))?;
        let bounds_2d = inner_boundaries.reshape((1, self.n_levels - 1))?;
        let ge = flat_2d.broadcast_ge(&bounds_2d)?;
        // Sum across boundaries dimension to get code index
        let codes = ge.to_dtype(DType::U32)?.sum(D::Minus1)?;
        codes.reshape(shape.dims())
    }

    /// Dequantize code indices to centroid values.
    ///
    /// Input: [*, dim] u32 tensor of code indices.
    /// Output: [*, dim] f32 tensor of reconstructed values.
    fn dequantize_gpu(&self, codes: &Tensor) -> Result<Tensor> {
        // Flatten, gather from centroids, reshape back
        let shape = codes.shape().clone();
        let flat = codes.flatten_all()?.to_dtype(DType::U32)?;
        let values = self.centroids.index_select(&flat, 0)?;
        values.reshape(shape.dims())
    }

    /// Compress KV tensor: rotate, normalize per-head, quantize.
    ///
    /// Input kv: [batch, n_kv_heads, seq_len, head_dim] f32
    /// Returns (codes: [batch, n_kv_heads, seq_len, head_dim] u32,
    ///          scales: [batch, n_kv_heads, seq_len, 1] f32)
    pub fn compress(&self, kv: &Tensor, n_kv_heads: usize) -> Result<(Tensor, Tensor)> {
        let kv_f32 = kv.to_dtype(DType::F32)?;
        let (b, h, _s, d) = kv_f32.dims4()?;
        let _ = n_kv_heads;

        // Rotate: kv @ R^T  (R is [head_dim, head_dim])
        let rt = self.rotation.t()?.unsqueeze(0)?.unsqueeze(0)?;
        let rt = rt.broadcast_as((b, h, d, d))?;
        let rotated = kv_f32.matmul(&rt)?;

        // Per-vector normalization: scale = RMS(rotated)
        let sq_mean = rotated.sqr()?.mean_keepdim(D::Minus1)?;
        let scale = (sq_mean + 1e-8)?.sqrt()?;
        let normalized = rotated.broadcast_div(&scale)?;

        // Quantize
        let codes = self.quantize_gpu(&normalized)?;

        Ok((codes, scale))
    }

    /// Score: compute attention logits Q * dequantized-K^T.
    ///
    /// query: [batch, n_heads, seq_len_q, head_dim]
    /// key_codes: [batch, n_kv_heads, seq_len_k, head_dim] u32
    /// key_scales: [batch, n_kv_heads, seq_len_k, 1] f32
    /// Returns scores: [batch, n_heads, seq_len_q, seq_len_k]
    pub fn score(
        &self,
        query: &Tensor,
        key_codes: &Tensor,
        key_scales: &Tensor,
        num_kv_groups: usize,
    ) -> Result<Tensor> {
        let q_f32 = query.to_dtype(DType::F32)?;

        // Rotate query
        let (b, h, _sq, d) = q_f32.dims4()?;
        let rt = self.rotation.t()?.unsqueeze(0)?.unsqueeze(0)?;
        let rt = rt.broadcast_as((b, h, d, d))?;
        let q_rotated = q_f32.matmul(&rt)?;

        // Dequantize keys and denormalize
        let k_dequant = self.dequantize_gpu(key_codes)?;
        let k_denorm = k_dequant.broadcast_mul(key_scales)?;

        // Repeat KV for GQA
        let k_repeated = crate::utils::repeat_kv(k_denorm, num_kv_groups)?.contiguous()?;

        // Q @ K^T (no scaling -- E4B uses scale=1.0)
        q_rotated.matmul(&k_repeated.transpose(2, 3)?)
    }

    /// Weighted sum: weights @ dequantized-V, then inverse-rotate.
    ///
    /// weights: [batch, n_heads, seq_len_q, seq_len_k]
    /// val_codes: [batch, n_kv_heads, seq_len_k, head_dim] u32
    /// val_scales: [batch, n_kv_heads, seq_len_k, 1] f32
    /// Returns output: [batch, n_heads, seq_len_q, head_dim]
    pub fn weighted_sum(
        &self,
        weights: &Tensor,
        val_codes: &Tensor,
        val_scales: &Tensor,
        num_kv_groups: usize,
    ) -> Result<Tensor> {
        // Dequantize and denormalize values
        let v_dequant = self.dequantize_gpu(val_codes)?;
        let v_denorm = v_dequant.broadcast_mul(val_scales)?;

        // Repeat KV for GQA
        let v_repeated = crate::utils::repeat_kv(v_denorm, num_kv_groups)?.contiguous()?;

        // weights @ V
        let output_rotated = weights.matmul(&v_repeated)?;

        // Inverse rotate: output @ R (R^-1 = R^T for orthogonal, so multiply by R)
        let (b, h, _s, d) = output_rotated.dims4()?;
        let r = self.rotation.unsqueeze(0)?.unsqueeze(0)?;
        let r = r.broadcast_as((b, h, d, d))?;
        output_rotated.matmul(&r)
    }
}

use candle::D;

/// Per-layer compressed KV cache for TurboQuant GPU path.
pub struct GpuCompressedCache {
    /// [layer][accumulated codes tensor] -- concatenated along seq dimension
    key_codes: Vec<Option<Tensor>>,
    key_scales: Vec<Option<Tensor>>,
    val_codes: Vec<Option<Tensor>>,
    val_scales: Vec<Option<Tensor>>,
    n_layers: usize,
}

impl GpuCompressedCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            key_codes: vec![None; n_layers],
            key_scales: vec![None; n_layers],
            val_codes: vec![None; n_layers],
            val_scales: vec![None; n_layers],
            n_layers,
        }
    }

    /// Append new compressed KV to the cache for a given layer.
    pub fn append(
        &mut self,
        layer_idx: usize,
        key_codes: &Tensor,
        key_scales: &Tensor,
        val_codes: &Tensor,
        val_scales: &Tensor,
    ) -> Result<()> {
        // Concatenate along seq_len dimension (dim 2)
        self.key_codes[layer_idx] = Some(match &self.key_codes[layer_idx] {
            Some(existing) => Tensor::cat(&[existing, key_codes], 2)?,
            None => key_codes.clone(),
        });
        self.key_scales[layer_idx] = Some(match &self.key_scales[layer_idx] {
            Some(existing) => Tensor::cat(&[existing, key_scales], 2)?,
            None => key_scales.clone(),
        });
        self.val_codes[layer_idx] = Some(match &self.val_codes[layer_idx] {
            Some(existing) => Tensor::cat(&[existing, val_codes], 2)?,
            None => val_codes.clone(),
        });
        self.val_scales[layer_idx] = Some(match &self.val_scales[layer_idx] {
            Some(existing) => Tensor::cat(&[existing, val_scales], 2)?,
            None => val_scales.clone(),
        });
        Ok(())
    }

    /// Get accumulated key codes and scales for a layer.
    pub fn get_keys(&self, layer_idx: usize) -> Result<(Tensor, Tensor)> {
        let codes = self.key_codes[layer_idx]
            .as_ref()
            .ok_or_else(|| candle::Error::Msg(format!("No key cache for layer {layer_idx}")))?;
        let scales = self.key_scales[layer_idx]
            .as_ref()
            .ok_or_else(|| candle::Error::Msg(format!("No key scales for layer {layer_idx}")))?;
        Ok((codes.clone(), scales.clone()))
    }

    /// Get accumulated value codes and scales for a layer.
    pub fn get_values(&self, layer_idx: usize) -> Result<(Tensor, Tensor)> {
        let codes = self.val_codes[layer_idx]
            .as_ref()
            .ok_or_else(|| candle::Error::Msg(format!("No val cache for layer {layer_idx}")))?;
        let scales = self.val_scales[layer_idx]
            .as_ref()
            .ok_or_else(|| candle::Error::Msg(format!("No val scales for layer {layer_idx}")))?;
        Ok((codes.clone(), scales.clone()))
    }

    /// Clear all cached data.
    pub fn clear(&mut self) {
        for i in 0..self.n_layers {
            self.key_codes[i] = None;
            self.key_scales[i] = None;
            self.val_codes[i] = None;
            self.val_scales[i] = None;
        }
    }
}
