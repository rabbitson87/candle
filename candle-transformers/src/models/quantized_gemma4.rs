//! Gemma 4 E4B quantized model (GGUF) with full E4B support:
//! - Per-layer head_count_kv and key_length arrays
//! - Sliding/global attention patterns
//! - Proportional RoPE for global layers
//! - V-norm (RMS without learned scale)
//! - Attention scaling = 1.0
//! - Final logit softcapping
//! - PLE (Per-Layer Embedding) with gate + projection
//! - KV sharing (layers >= num_layers - shared_kv_layers reuse donor KV)
//! - Layer output scaling
//! - Metal SDPA kernel for fused attention

use crate::quantized_nn::RmsNorm;
use candle::quantized::gguf_file;
use candle::quantized::QTensor;
use candle::D;
use candle::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Module};

/// Maximum sequence length for RoPE precomputation.
/// Configurable via MAX_SEQ_LEN env var (default: 8192).
/// Larger values use more memory but support longer contexts.
pub fn max_seq_len() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("MAX_SEQ_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192)
    })
}
pub const MAX_SEQ_LEN: usize = 131072; // kept for backward compat, use max_seq_len() instead

/// Initial KV cache buffer size per layer (global layers).
/// Grows automatically if sequence exceeds this. Start small to avoid OOM on large models.
const KV_CACHE_INIT_SEQ: usize = 256;
pub const DEFAULT_SLIDING_WINDOW_PATTERN: usize = 6;
pub const DEFAULT_ROPE_FREQUENCY: f32 = 1_000_000.;
pub const DEFAULT_ROPE_FREQUENCY_SLIDING: f32 = 10_000.;

// ── Compressed KV Cache Backend ──────────────────────────────────────────

/// Trait for GPU-accelerated compressed KV cache backends (e.g., TurboQuant Metal).
///
/// Operates on Candle Tensors directly to enable zero-copy GPU buffer access.
/// The implementation extracts Metal buffers from tensors and runs all kernels
/// in batched command buffers (minimal GPU sync points).
pub trait CompressedKVBackend: Send {
    /// Compress and store new K,V tokens for one layer (all heads).
    ///
    /// `k`: [1, n_kv_head, seq_len, head_dim] — new key tokens (post-RoPE)
    /// `v`: [1, n_kv_head, seq_len, head_dim] — new value tokens
    ///
    /// Returns false if this layer's head_dim doesn't match (skipped).
    fn store_kv(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> bool;

    /// Compute full compressed attention output for one layer (decode only).
    ///
    /// `q`: [1, n_head, 1, head_dim] — query tensor
    ///
    /// Returns: [1, n_head, 1, head_dim] attention output tensor,
    /// or None if this layer isn't compressed (caller falls back to SDPA).
    fn compressed_attention(
        &mut self,
        layer: usize,
        q: &Tensor,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
    ) -> Option<Tensor>;

    /// Current cached sequence length for a layer.
    fn seq_len(&self, layer: usize) -> usize;

    /// Clear all caches (new request).
    fn clear(&mut self);

    /// Drop the tail of `layer`'s cache so it holds at most `n_keep` tokens.
    /// Required for speculative decoding rollback after partial accept.
    /// Default: no-op (backends without rollback support skip it; calling
    /// spec-decode against such a backend will diverge).
    fn truncate(&mut self, _layer: usize, _n_keep: usize) {}

    // ── Multi-sequence extensions (Phase 5) ────────────────────────────
    //
    // Default implementations preserve single-seq behavior for backends that
    // don't support batching (e.g. the TurboQuant GpuCompressor). A paged
    // backend overrides these to drive per-seq state explicitly.

    /// Register a new sequence id. Default: no-op.
    fn new_seq(&mut self, _seq_id: u64) {}

    /// Switch the active sequence. Subsequent `store_kv`/`compressed_attention`
    /// calls operate on this seq. Default: no-op (backend is single-seq).
    fn set_current_seq(&mut self, _seq_id: u64) {}

    /// Free a sequence's state. Default: no-op.
    fn remove_seq(&mut self, _seq_id: u64) {}

    /// Per-seq cached length for a layer. Default: forwards to `seq_len`.
    fn seq_len_for(&self, _seq_id: u64, layer: usize) -> usize {
        self.seq_len(layer)
    }

    /// Seq-addressed K/V store (bypasses implicit current-seq selection).
    /// Default: temporarily switches current seq, delegates to `store_kv`.
    fn store_kv_for_seq(&mut self, seq_id: u64, layer: usize, k: &Tensor, v: &Tensor) -> bool {
        self.set_current_seq(seq_id);
        self.store_kv(layer, k, v)
    }

    /// Batched decode attention across N sequences.
    ///
    /// `q`: [N_seqs, n_head, 1, head_dim] F32. Returns output of the same
    /// shape. Default: `None` (caller falls back to per-seq SDPA).
    fn compressed_attention_batched(
        &mut self,
        _layer: usize,
        _q: &Tensor,
        _seq_ids: &[u64],
        _n_head: usize,
        _n_kv_head: usize,
        _head_dim: usize,
    ) -> Option<Tensor> {
        None
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn value_to_u32(v: &gguf_file::Value, layer_idx: usize) -> Result<u32> {
    match v {
        gguf_file::Value::U32(x) => Ok(*x),
        gguf_file::Value::U16(x) => Ok(*x as u32),
        gguf_file::Value::U8(x) => Ok(*x as u32),
        gguf_file::Value::I32(x) => Ok(*x as u32),
        gguf_file::Value::Array(arr) => {
            if let Some(item) = arr.get(layer_idx) {
                value_to_u32(item, 0)
            } else {
                candle::bail!("array index {layer_idx} out of bounds (len {})", arr.len())
            }
        }
        other => candle::bail!("expected u32-like value, got {:?}", other),
    }
}

fn value_first_u32(v: &gguf_file::Value) -> Result<u32> {
    value_to_u32(v, 0)
}

fn value_to_bool(v: &gguf_file::Value, layer_idx: usize) -> Result<bool> {
    match v {
        gguf_file::Value::Bool(x) => Ok(*x),
        gguf_file::Value::Array(arr) => {
            if let Some(item) = arr.get(layer_idx) {
                value_to_bool(item, 0)
            } else {
                candle::bail!("array index {layer_idx} out of bounds")
            }
        }
        _ => candle::bail!("expected bool value"),
    }
}

// ── QMatMul ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle::quantized::QMatMul,
    span: tracing::Span,
}

impl QMatMul {
    fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let inner = candle::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self { inner, span })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }
}

// ── MLP ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct Mlp {
    /// Fused `[2*intermediate, hidden]` = `cat(gate, up, dim=0)`.
    /// One QMatMul dispatch per layer instead of two; split on last dim
    /// after forward. Uses the shared `QTensor::cat` quantized concat.
    gate_up_proj: QMatMul,
    feed_forward_down: QMatMul,
    intermediate_size: usize,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // One matmul → [.., 2*I] → split into gate/up on last dim.
        let gate_up = self.gate_up_proj.forward(xs)?;
        let gate = gate_up.narrow(D::Minus1, 0, self.intermediate_size)?;
        let up = gate_up.narrow(D::Minus1, self.intermediate_size, self.intermediate_size)?;
        // Gemma 4 uses GeLU activation (not SiLU) — matches HF gelu_pytorch_tanh
        let activated = gate.gelu()?;
        let gated = (activated * up)?;
        self.feed_forward_down.forward(&gated)
    }
}

// ── Public RoPE test helpers (Stage 2b-lite) ───────────────────────────────

/// Numerical equivalence check for batched per-seq RoPE.
///
/// Creates a `RotaryEmbedding` (standard sliding), generates random `q, k` of
/// shape `[N, h, 1, head_dim]`, and compares:
///   * batched: `apply_rotary_emb_qkv_batched(q, k, positions)` → `[N, h, 1, d]`
///   * reference: for each i, `apply_rotary_emb_qkv(q_i, k_i, positions[i])` stacked.
///
/// Returns `(max|Δq|, max|Δk|)`. Both should be ≤ 1e-5 on Metal/CPU.
pub fn test_rope_batched_equivalence(
    device: &Device,
    head_dim: usize,
    n_head: usize,
    positions: &[usize],
    rope_frequency: f32,
) -> Result<(f32, f32)> {
    let n = positions.len();
    let rope = RotaryEmbedding::new(head_dim, rope_frequency, device)?;

    // Deterministic pseudo-random [N, h, 1, d] via idx-based sin seeding.
    let total: usize = n * n_head * head_dim;
    let data: Vec<f32> = (0..total).map(|i| (i as f32 * 0.137).sin()).collect();
    let q = Tensor::new(data.as_slice(), device)?.reshape((n, n_head, 1, head_dim))?;
    let k = Tensor::new(
        (0..total)
            .map(|i| (i as f32 * 0.211 + 1.0).cos())
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    )?
    .reshape((n, n_head, 1, head_dim))?;

    let (q_bat, k_bat) = rope.apply_rotary_emb_qkv_batched(&q, &k, positions)?;

    let mut q_rows = Vec::with_capacity(n);
    let mut k_rows = Vec::with_capacity(n);
    for (i, &position) in positions.iter().enumerate() {
        let qi = q.narrow(0, i, 1)?; // [1, h, 1, d]
        let ki = k.narrow(0, i, 1)?;
        let (qr, kr) = rope.apply_rotary_emb_qkv(&qi, &ki, position)?;
        q_rows.push(qr);
        k_rows.push(kr);
    }
    let q_ref = Tensor::cat(&q_rows, 0)?;
    let k_ref = Tensor::cat(&k_rows, 0)?;

    let dq = (&q_bat - &q_ref)?
        .abs()?
        .max_keepdim(0)?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    let dk = (&k_bat - &k_ref)?
        .abs()?
        .max_keepdim(0)?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    Ok((dq, dk))
}

// ── RotaryEmbedding (standard, for sliding layers) ─────────────────────────

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(head_dim: usize, rope_frequency: f32, device: &Device) -> Result<Self> {
        let max_sl = max_seq_len();
        let theta: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_frequency.powf(i as f32 / head_dim as f32))
            .collect();
        let theta = Tensor::new(theta.as_slice(), device)?;
        let idx_theta = Tensor::arange(0, max_sl as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_sl, 1))?
            .matmul(&theta.reshape((1, theta.elem_count()))?)?;
        let cos = idx_theta.cos()?;
        let sin = idx_theta.sin()?;
        Ok(Self { sin, cos })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }

    /// Batched per-seq RoPE for single-token decode.
    ///
    /// `q`, `k`: shape `[N, h, 1, head_dim]`, one new token per sequence.
    /// `positions`: length N, per-seq RoPE offset.
    /// Returns tensors of the same shape with rotation applied per-row.
    ///
    /// Trick: transpose `[N, h, 1, d]` ↔ `[1, h, N, d]` so the "seq" axis of
    /// the rope kernel lines up with the batch of per-seq positions, and
    /// feed `cos/sin` of shape `[N, d/2]` gathered via `index_select`.
    fn apply_rotary_emb_qkv_batched(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (n, _h, seq_one, _d) = q.dims4()?;
        if seq_one != 1 {
            candle::bail!("apply_rotary_emb_qkv_batched expects seq=1 per row, got {seq_one}");
        }
        if positions.len() != n {
            candle::bail!(
                "apply_rotary_emb_qkv_batched: positions len {} != batch {}",
                positions.len(),
                n
            );
        }
        let idx: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        let indices = Tensor::new(idx.as_slice(), q.device())?;
        let cos = self.cos.index_select(&indices, 0)?; // [N, d/2]
        let sin = self.sin.index_select(&indices, 0)?;
        let q_m = q.transpose(0, 2)?.contiguous()?; // [1, h, N, d]
        let k_m = k.transpose(0, 2)?.contiguous()?;
        let q_r = candle_nn::rotary_emb::rope(&q_m, &cos, &sin)?;
        let k_r = candle_nn::rotary_emb::rope(&k_m, &cos, &sin)?;
        let q_out = q_r.transpose(0, 2)?.contiguous()?; // [N, h, 1, d]
        let k_out = k_r.transpose(0, 2)?.contiguous()?;
        Ok((q_out, k_out))
    }
}

// ── ProportionalRotaryEmbedding (for global layers) ────────────────────────

#[derive(Debug, Clone)]
struct ProportionalRotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl ProportionalRotaryEmbedding {
    fn new(
        head_dim: usize,
        rope_frequency: f32,
        partial_rotary_factor: f64,
        device: &Device,
    ) -> Result<Self> {
        let rope_angles = (partial_rotary_factor * head_dim as f64 / 2.0) as usize;
        let half_dim = head_dim / 2;

        let mut inv_freq_vec = Vec::with_capacity(half_dim);
        for i in 0..rope_angles {
            inv_freq_vec.push(1f32 / rope_frequency.powf((2 * i) as f32 / head_dim as f32));
        }
        inv_freq_vec.resize(half_dim, 0f32);

        let max_sl = max_seq_len();
        let inv_freq = Tensor::new(inv_freq_vec.as_slice(), device)?;
        let idx = Tensor::arange(0, max_sl as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_sl, 1))?;
        let freqs = idx.matmul(&inv_freq.reshape((1, half_dim))?)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;
        Ok(Self { sin, cos })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }

    /// Batched per-seq RoPE (see `RotaryEmbedding::apply_rotary_emb_qkv_batched`).
    fn apply_rotary_emb_qkv_batched(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (n, _h, seq_one, _d) = q.dims4()?;
        if seq_one != 1 {
            candle::bail!("apply_rotary_emb_qkv_batched expects seq=1 per row, got {seq_one}");
        }
        if positions.len() != n {
            candle::bail!(
                "apply_rotary_emb_qkv_batched: positions len {} != batch {}",
                positions.len(),
                n
            );
        }
        let idx: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        let indices = Tensor::new(idx.as_slice(), q.device())?;
        let cos = self.cos.index_select(&indices, 0)?;
        let sin = self.sin.index_select(&indices, 0)?;
        let q_m = q.transpose(0, 2)?.contiguous()?;
        let k_m = k.transpose(0, 2)?.contiguous()?;
        let q_r = candle_nn::rotary_emb::rope(&q_m, &cos, &sin)?;
        let k_r = candle_nn::rotary_emb::rope(&k_m, &cos, &sin)?;
        let q_out = q_r.transpose(0, 2)?.contiguous()?;
        let k_out = k_r.transpose(0, 2)?.contiguous()?;
        Ok((q_out, k_out))
    }
}

// ── V-norm (RMS without learned weight) ────────────────────────────────────

fn v_norm(v: &Tensor, eps: f64) -> Result<Tensor> {
    let v_f32 = v.contiguous()?.to_dtype(DType::F32)?;
    let mean_sq = v_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let rms = (mean_sq + eps)?.sqrt()?;
    v_f32.broadcast_div(&rms)
}

// ── LayerWeights ───────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    /// Fused `cat(wq, wk, wv, dim=0)` when all three share dtype — one
    /// QMatMul call replaces three; split on last dim post-forward.
    attention_wqkv_fused: Option<QMatMul>,
    /// Fallback: `cat(wk, wv, dim=0)` when wq has a different dtype from
    /// wk/wv (e.g. Gemma4 E4B Q6K wq vs Q5K wk/wv). Saves one QMatMul
    /// dispatch per layer even when full QKV fusion isn't possible.
    attention_wkv_fused: Option<QMatMul>,
    attention_wo: QMatMul,

    attention_q_norm: RmsNorm,
    attention_k_norm: RmsNorm,

    attention_norm: RmsNorm,
    post_attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    post_ffn_norm: RmsNorm,

    mlp: Mlp,

    // PLE (Per-Layer Embedding)
    inp_gate: Option<QMatMul>,
    proj: Option<QMatMul>,
    post_norm: Option<RmsNorm>,
    layer_output_scale: Option<f64>,

    // KV sharing
    is_kv_shared: bool,
    kv_shared_donor_idx: Option<usize>,
    store_kv_for_sharing: bool,
    layer_idx: usize,

    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    q_dim: usize,
    rms_norm_eps: f64,

    is_sliding: bool,
    sliding_window_size: Option<usize>,
    kv_f16: bool,

    rotary_emb_sliding: RotaryEmbedding,
    rotary_emb_global: ProportionalRotaryEmbedding,
    #[allow(dead_code)]
    neg_inf: Tensor,

    kv_cache: LayerKvCache,
    /// Per-seq stash for non-current sequences (Phase 5b-full-α).
    /// `kv_cache` holds the currently-active seq's state; inactive seqs
    /// are stashed here. Empty for single-seq flows.
    kv_caches_other: std::collections::HashMap<u64, LayerKvCache>,
    current_seq_id: u64,

    span_attn: tracing::Span,
    #[allow(dead_code)]
    span_mlp: tracing::Span,
}

/// KV cache variant: fixed-growth for global layers, rotating for sliding window.
#[derive(Debug, Clone)]
enum LayerKvCache {
    /// Grows up to max_seq_len. Used for global attention layers.
    Growing(candle_nn::kv_cache::KvCache),
    /// Fixed-size rotating buffer. Used for sliding window layers.
    Rotating(candle_nn::kv_cache::RotatingKvCache),
}

impl LayerKvCache {
    fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Growing(c) => c.append(k, v),
            Self::Rotating(c) => c.append(k, v),
        }
    }

    fn current_seq_len(&self) -> usize {
        match self {
            Self::Growing(c) => c.current_seq_len(),
            Self::Rotating(c) => c.current_seq_len(),
        }
    }

    /// Current (K, V) tensors (committed view), used by bulk migration
    /// into the paged compressed backend.
    fn kv(&self) -> Result<(Option<Tensor>, Option<Tensor>)> {
        match self {
            Self::Growing(c) => Ok((c.k()?, c.v()?)),
            Self::Rotating(c) => Ok((c.k()?, c.v()?)),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Growing(c) => c.reset(),
            Self::Rotating(c) => c.reset(),
        }
    }

    /// Set seq_len for rollback (speculative decoding).
    /// No-op for rotating cache (it self-manages).
    fn set_seq_len(&mut self, len: usize) {
        match self {
            Self::Growing(c) => {
                c.k_cache_mut().set_current_seq_len(len);
                c.v_cache_mut().set_current_seq_len(len);
            }
            Self::Rotating(_) => {
                // Rotating cache manages its own window — no rollback needed
            }
        }
    }
}

impl LayerWeights {
    /// Factory for a fresh empty kv_cache matching this layer's type.
    fn fresh_kv_cache(&self) -> LayerKvCache {
        if self.is_sliding {
            let ws = self.sliding_window_size.unwrap_or(KV_CACHE_INIT_SEQ);
            LayerKvCache::Rotating(candle_nn::kv_cache::RotatingKvCache::new(2, ws))
        } else {
            LayerKvCache::Growing(candle_nn::kv_cache::KvCache::new(2, KV_CACHE_INIT_SEQ))
        }
    }

    /// Swap active kv_cache to the one bound to `seq_id`. No-op if already active.
    /// Stashes the previous active cache under its old seq_id.
    fn set_current_seq_id(&mut self, seq_id: u64) {
        if seq_id == self.current_seq_id {
            return;
        }
        let new_cache = self
            .kv_caches_other
            .remove(&seq_id)
            .unwrap_or_else(|| self.fresh_kv_cache());
        let old_cache = std::mem::replace(&mut self.kv_cache, new_cache);
        self.kv_caches_other.insert(self.current_seq_id, old_cache);
        self.current_seq_id = seq_id;
    }

    /// Drop a seq's kv_cache slot (if active, leaves fresh empty in its place).
    #[allow(dead_code)]
    fn remove_seq(&mut self, seq_id: u64) {
        if seq_id == self.current_seq_id {
            self.kv_cache = self.fresh_kv_cache();
        } else {
            self.kv_caches_other.remove(&seq_id);
        }
    }

    /// Clear all per-seq caches (current + stashed).
    fn clear_all_seqs(&mut self) {
        self.kv_cache.reset();
        self.kv_caches_other.clear();
    }

    fn mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        device: &Device,
    ) -> Result<Tensor> {
        // Use f32 mask with NEG_INFINITY/0.0 (matches BF16 reference + compatible with SDPA)
        let mask: Vec<_> = if let Some(sw) = self.sliding_window_size {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| {
                        if i < j || j + sw < i {
                            f32::NEG_INFINITY
                        } else {
                            0f32
                        }
                    })
                })
                .collect()
        } else {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| if i < j { f32::NEG_INFINITY } else { 0f32 })
                })
                .collect()
        };
        let mask = Tensor::from_slice(&mask, (seq_len, seq_len), device)?;
        let mask = if index_pos > 0 {
            let mask0 = Tensor::zeros((seq_len, index_pos), DType::F32, device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_sz, 1, seq_len, seq_len + index_pos))?
            .to_dtype(DType::F32)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv_states: &mut [Option<(Tensor, Tensor)>],
        compressed_kv: &mut Option<Box<dyn CompressedKVBackend>>,
        allow_compressed: bool,
        allow_store: bool,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, _) = x.dims3()?;

        // Q (and K/V for non-KV-shared layers) projection.
        // Fusion priority for non-shared layers:
        //   1. Full QKV fused → one QMatMul, split into Q/K/V.
        //   2. KV-only fused + separate Q → two QMatMul calls (still saves one).
        //   3. No fusion → three separate QMatMul calls.
        // KV-shared layers: only Q (K/V come from donor state).
        let kv_dim = self.n_kv_head * self.head_dim;
        let (q_raw, kv_from_fused) = if self.is_kv_shared {
            (self.attention_wq.forward(x)?, None)
        } else if let Some(qkv) = self.attention_wqkv_fused.as_ref() {
            let qkv = qkv.forward(x)?;
            let q = qkv.narrow(D::Minus1, 0, self.q_dim)?;
            let k = qkv.narrow(D::Minus1, self.q_dim, kv_dim)?;
            let v = qkv.narrow(D::Minus1, self.q_dim + kv_dim, kv_dim)?;
            (q, Some((k, v)))
        } else if let Some(kv) = self.attention_wkv_fused.as_ref() {
            let q = self.attention_wq.forward(x)?;
            let kv = kv.forward(x)?;
            let k = kv.narrow(D::Minus1, 0, kv_dim)?;
            let v = kv.narrow(D::Minus1, kv_dim, kv_dim)?;
            (q, Some((k, v)))
        } else {
            (self.attention_wq.forward(x)?, None)
        };

        // Reshape Q into [b, n_head, seq, head_dim] layout + RMS norm.
        // At seq_len=1 the flat [b, 1, n_head*head_dim] output is already
        // contiguous in [b, n_head, 1, head_dim] layout — skip the
        // transpose + `.contiguous()` copy kernel.
        let q = if seq_len == 1 {
            q_raw.reshape((b_sz, self.n_head, seq_len, self.head_dim))?
        } else {
            q_raw
                .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?
        };
        let q = self.attention_q_norm.forward(&q)?;

        // Get K/V: compute own or reuse shared
        let (q, k, v) = if self.is_kv_shared {
            let donor_idx = self.kv_shared_donor_idx.unwrap();
            let (k_shared, v_shared) = shared_kv_states[donor_idx].as_ref().ok_or_else(|| {
                candle::Error::Msg(format!(
                    "Layer {} needs shared KV from layer {}, but it's not available",
                    self.layer_idx, donor_idx
                ))
            })?;
            // KV-shared layer: apply RoPE to Q only (donor K already has RoPE).
            // Use dummy_k so apply_rotary_emb_qkv works, then discard it.
            let dummy_k = q.narrow(1, 0, self.n_kv_head)?;
            let (q, _) = if self.is_sliding {
                self.rotary_emb_sliding
                    .apply_rotary_emb_qkv(&q, &dummy_k, index_pos)?
            } else {
                self.rotary_emb_global
                    .apply_rotary_emb_qkv(&q, &dummy_k, index_pos)?
            };
            (q, k_shared.clone(), v_shared.clone())
        } else {
            // Prefer K/V already split from fused QKV; fall back to
            // separate projections if fusion wasn't set up at load time.
            let (k, v) = match kv_from_fused {
                Some((k, v)) => (k, v),
                None => {
                    let k = self.attention_wk.forward(x)?;
                    let v = self.attention_wv.forward(x)?;
                    (k, v)
                }
            };

            let (k, v) = if seq_len == 1 {
                // Flat [b, 1, n_kv*d] is already contiguous in
                // [b, n_kv, 1, d] — avoid transpose + copy.
                let k = k.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
                let v = v.reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?;
                (k, v)
            } else {
                let k = k
                    .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = v
                    .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                    .transpose(1, 2)?;
                (k, v)
            };

            let k = self.attention_k_norm.forward(&k)?;
            let v = v_norm(&v, self.rms_norm_eps)?;

            // RoPE for both Q and K
            let (q, k) = if self.is_sliding {
                self.rotary_emb_sliding
                    .apply_rotary_emb_qkv(&q, &k, index_pos)?
            } else {
                self.rotary_emb_global
                    .apply_rotary_emb_qkv(&q, &k, index_pos)?
            };

            // KV cache: F16 for small models (≤42 layers), F32 for large (60+ layers)
            // F16 saves 2× memory but precision loss accumulates over many layers.
            let (k, v) = if self.kv_f16 {
                let k_f16 = k.to_dtype(DType::F16)?;
                let v_f16 = v.to_dtype(DType::F16)?;
                self.kv_cache.append(&k_f16, &v_f16)?
            } else {
                self.kv_cache.append(&k, &v)?
            };

            // Store new K,V to compressed cache (only when context >= threshold)
            // Below threshold: SDPA is faster, skip TQ compression overhead.
            static TQ_THRESHOLD_STORE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let tq_thresh = *TQ_THRESHOLD_STORE.get_or_init(|| {
                std::env::var("TQ_THRESHOLD")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(2048)
            });
            if allow_store
                && compressed_kv.is_some()
                && self.kv_cache.current_seq_len() >= tq_thresh
            {
                let ckv = compressed_kv.as_mut().unwrap();
                ckv.store_kv(self.layer_idx, &k, &v);
            }

            // Sliding window eviction is handled by RotatingKvCache automatically.

            if self.store_kv_for_sharing {
                shared_kv_states[self.layer_idx] = Some((k.clone(), v.clone()));
            }

            (q, k, v)
        };

        // Try compressed attention for decode when context is long enough.
        // Short context → SDPA (faster, no dispatch overhead).
        // Long context → TQ (8× memory savings outweigh overhead).
        // Threshold configurable via TQ_THRESHOLD env var (default: 2048).
        static TQ_THRESHOLD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let tq_threshold = *TQ_THRESHOLD.get_or_init(|| {
            std::env::var("TQ_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2048)
        });
        let total_kv = self.kv_cache.current_seq_len();
        let use_compressed = allow_compressed
            && compressed_kv.is_some()
            && seq_len == 1
            && !self.is_kv_shared
            && total_kv >= tq_threshold;

        // Attention: compressed (GPU-native), Metal SDPA, or manual matmul
        let attn_output = if use_compressed {
            let ckv = compressed_kv.as_mut().unwrap();
            match ckv.compressed_attention(
                self.layer_idx,
                &q,
                self.n_head,
                self.n_kv_head,
                self.head_dim,
            ) {
                Some(output) => output,
                None => {
                    if self.kv_f16 {
                        let q_f16 = q.to_dtype(DType::F16)?;
                        candle_nn::ops::sdpa(&q_f16, &k, &v, None, false, 1.0, 1.0)?
                            .to_dtype(DType::F32)?
                    } else {
                        candle_nn::ops::sdpa(&q, &k, &v, None, false, 1.0, 1.0)?
                    }
                }
            }
        } else if q.device().is_metal() && seq_len == 1 {
            if self.kv_f16 {
                let q_f16 = q.to_dtype(DType::F16)?;
                candle_nn::ops::sdpa(&q_f16, &k, &v, None, false, 1.0, 1.0)?.to_dtype(DType::F32)?
            } else {
                candle_nn::ops::sdpa(&q, &k, &v, None, false, 1.0, 1.0)?
            }
        } else {
            // CPU / prefill path: manual GQA repeat + matmul with f32 mask
            let k = if self.kv_f16 {
                k.to_dtype(DType::F32)?
            } else {
                k
            };
            let v = if self.kv_f16 {
                v.to_dtype(DType::F32)?
            } else {
                v
            };
            let k = crate::utils::repeat_kv(k, self.n_head / self.n_kv_head)?;
            let v = crate::utils::repeat_kv(v, self.n_head / self.n_kv_head)?;

            let mut attn_weights = q.matmul(&k.transpose(2, 3)?)?;

            if let Some(mask) = mask {
                attn_weights = attn_weights.broadcast_add(mask)?;
            }

            let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
            attn_weights.matmul(&v)?
        };

        let attn_output = attn_output
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, self.q_dim))?;

        self.attention_wo.forward(&attn_output)
    }
}

// ── ModelWeights ───────────────────────────────────────────────────────────

pub struct ModelWeights {
    tok_embeddings: QTensor,
    tok_embeddings_device: Device,
    embedding_length: usize,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    final_logit_softcapping: Option<f64>,
    // PLE model-level weights
    per_layer_token_embd: Option<Embedding>,
    per_layer_model_proj: Option<QMatMul>,
    per_layer_proj_norm: Option<RmsNorm>,
    ple_dim: usize,
    block_count: usize,
    // KV sharing state
    shared_kv_states: Vec<Option<(Tensor, Tensor)>>,
    /// Per-seq stash for non-current sequences (Phase 5b-full-α).
    shared_kv_states_other: std::collections::HashMap<u64, Vec<Option<(Tensor, Tensor)>>>,
    current_seq_id: u64,
    // PLE cache: computed once during prefill, reused during decode
    #[allow(dead_code)]
    ple_cache: Option<Vec<Tensor>>,
    // Optional compressed KV cache backend (e.g., TurboQuant Metal)
    compressed_kv: Option<Box<dyn CompressedKVBackend>>,
    /// Runtime gate: when true, non-shared decode attention uses the paged
    /// compressed kernel (needed for batched multi-seq dispatch). When false,
    /// falls through to Metal SDPA on the local kv_cache (faster at short ctx
    /// for single-seq calls). Paged store still happens regardless, so seq
    /// state stays valid for promotion to batched mode.
    use_compressed_for_attn: bool,
    /// Runtime gate for paged `store_kv`. When false, skips the per-layer
    /// Metal dispatch that writes new K/V into paged blocks — saves ~8 ms/step
    /// on single-seq decode. Must be re-enabled (and the active seq's
    /// kv_cache migrated into paged via `migrate_seq_to_paged`) before
    /// switching to batched multi-seq mode.
    paged_store_enabled: bool,
    span: tracing::Span,
    #[allow(dead_code)]
    span_output: tracing::Span,
}

impl ModelWeights {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let prefix = ["gemma4", "gemma3", "gemma2", "gemma"]
            .iter()
            .find(|p| {
                ct.metadata
                    .contains_key(&format!("{}.attention.head_count", p))
            })
            .copied()
            .unwrap_or("gemma4");

        let md_get = |s: &str| {
            let key = format!("{prefix}.{s}");
            match ct.metadata.get(&key) {
                None => candle::bail!("cannot find {key} in metadata"),
                Some(v) => Ok(v),
            }
        };

        let head_count_val = md_get("attention.head_count")?;
        let head_count = value_first_u32(head_count_val)? as usize;
        let head_count_kv_val = md_get("attention.head_count_kv")?.clone();
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let key_length_global = md_get("attention.key_length")?.to_u32()? as usize;
        let key_length_swa = md_get("attention.key_length_swa")
            .and_then(|v| Ok(v.to_u32()? as usize))
            .unwrap_or(key_length_global);
        eprintln!("  key_length_global={key_length_global}, key_length_swa={key_length_swa}");
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let sliding_window_size = md_get("attention.sliding_window")?.to_u32()? as usize;
        eprintln!("  sliding_window_size={sliding_window_size}");

        // KV sharing
        let shared_kv_layers = md_get("attention.shared_kv_layers")
            .and_then(|v| Ok(v.to_u32()? as usize))
            .unwrap_or(0);
        let kv_sharing_start = block_count.saturating_sub(shared_kv_layers);

        // PLE dim
        let ple_dim = md_get("embedding_length_per_layer_input")
            .and_then(|v| Ok(v.to_u32()? as usize))
            .unwrap_or(0);

        // Sliding window pattern — can be bool array or integer pattern
        let sliding_window_pat: Vec<bool> =
            if let Ok(pat_val) = md_get("attention.sliding_window_pattern") {
                // Bool array: direct per-layer sliding flag
                let pat: Vec<bool> = (0..block_count)
                    .map(|i| value_to_bool(pat_val, i).unwrap_or(true))
                    .collect();
                let n_global = pat.iter().filter(|&&x| !x).count();
                let n_sliding = pat.iter().filter(|&&x| x).count();
                eprintln!("  sliding_window_pattern: {n_sliding} sliding, {n_global} global");
                for (i, &is_sl) in pat.iter().enumerate() {
                    if !is_sl {
                        eprintln!("    Layer {i}: GLOBAL");
                    }
                }
                pat
            } else {
                let pattern = md_get("attention.sliding_window_type")
                    .and_then(|m| Ok(m.to_u32()? as usize))
                    .unwrap_or(DEFAULT_SLIDING_WINDOW_PATTERN);
                eprintln!("  sliding_window_type: pattern={pattern}");
                (0..block_count).map(|i| (i + 1) % pattern > 0).collect()
            };
        eprintln!("  shared_kv_layers={shared_kv_layers}, kv_sharing_start={kv_sharing_start}");

        let rope_freq_base = md_get("rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY);

        let rope_freq_base_sliding = md_get("rope.freq_base_swa")
            .and_then(|m| m.to_f32())
            .or_else(|_| md_get("rope.local_freq_base").and_then(|m| m.to_f32()))
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_SLIDING);

        // partial_rotary_factor: fraction of head_dim that gets rotary embedding.
        // For Gemma 4, rope.dimension_count represents total RoPE dims but the actual
        // effective rotation is controlled by rope_freqs freq_factors tensor.
        // For 31B: rope_freqs has 64/256 active values → factor=0.25 (not 1.0!)
        // For E4B: same 0.25 factor (Gemma 4 architecture standard).
        // Note: rope.dimension_count is misleading — it's the number of dims that
        // PARTICIPATE in the computation, not the number that actually get rotated.
        let partial_rotary_factor = md_get("rope.dimension_scale")
            .and_then(|m| Ok(m.to_f32()? as f64))
            .unwrap_or(0.25);
        eprintln!("  partial_rotary_factor={partial_rotary_factor}");

        let final_logit_softcapping = md_get("final_logit_softcapping")
            .and_then(|m| Ok(m.to_f32()? as f64))
            .ok();

        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        // Keep tok_embeddings quantized — dequantize only needed rows per forward.
        // This saves ~2.7GB (F16 full) or ~5.4GB (F32 full) vs full dequantization.
        // Uses QTensor::dequantize_rows() for on-demand row extraction.
        let tok_embeddings = ct.tensor(reader, "token_embd.weight", device)?;
        eprintln!(
            "  tok_embeddings: {:?} ({:?}, quantized — row-level dequant)",
            tok_embeddings.shape(),
            tok_embeddings.dtype()
        );
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        // Output layer: use separate output.weight if available, else re-read token_embd
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(tensor) => tensor,
            Err(_) => ct.tensor(reader, "token_embd.weight", device)?,
        };

        // Load PLE model-level weights
        // per_layer_token_embd: [vocab, n_layers*ple_dim] = [262144, 10752]
        // F32 = 10.5GB (!) → use F16 = 5.25GB to reduce memory pressure
        let per_layer_token_embd =
            if ple_dim > 0 && ct.tensor_infos.contains_key("per_layer_token_embd.weight") {
                let t = ct.tensor(reader, "per_layer_token_embd.weight", device)?;
                let t = t.dequantize_f16(device)?;
                eprintln!("  per_layer_token_embd: {:?} ({:?})", t.shape(), t.dtype());
                Some(Embedding::new(t, block_count * ple_dim))
            } else {
                None
            };

        let per_layer_model_proj =
            if ple_dim > 0 && ct.tensor_infos.contains_key("per_layer_model_proj.weight") {
                Some(QMatMul::from_qtensor(ct.tensor(
                    reader,
                    "per_layer_model_proj.weight",
                    device,
                )?)?)
            } else {
                None
            };

        let per_layer_proj_norm =
            if ple_dim > 0 && ct.tensor_infos.contains_key("per_layer_proj_norm.weight") {
                Some(RmsNorm::from_qtensor(
                    ct.tensor(reader, "per_layer_proj_norm.weight", device)?,
                    rms_norm_eps,
                )?)
            } else {
                None
            };

        // Determine KV sharing donor layers
        // For E4B: last non-shared sliding layer = donor for all shared sliding layers
        //          last non-shared global layer = donor for all shared global layers
        let mut last_non_shared_sliding: Option<usize> = None;
        let mut last_non_shared_global: Option<usize> = None;
        for (i, &is_sliding) in sliding_window_pat.iter().enumerate().take(kv_sharing_start) {
            if is_sliding {
                last_non_shared_sliding = Some(i);
            } else {
                last_non_shared_global = Some(i);
            }
        }

        // Create RoPE tables ONCE and share across all layers (~15GB → ~0.25GB savings)
        let shared_rope_sliding =
            RotaryEmbedding::new(key_length_swa, rope_freq_base_sliding, device)?;
        let shared_rope_global = ProportionalRotaryEmbedding::new(
            key_length_global,
            rope_freq_base,
            partial_rotary_factor,
            device,
        )?;

        let mut layers = Vec::with_capacity(block_count);
        for (layer_idx, &is_sliding) in sliding_window_pat.iter().enumerate().take(block_count) {
            let blk = format!("blk.{layer_idx}");
            let is_kv_shared = layer_idx >= kv_sharing_start && shared_kv_layers > 0;

            // Per-layer head counts and key length (sliding vs global)
            let layer_kv_heads = value_to_u32(&head_count_kv_val, layer_idx)
                .unwrap_or(value_first_u32(&head_count_kv_val).unwrap_or(4))
                as usize;
            let layer_key_length = if is_sliding {
                key_length_swa
            } else {
                key_length_global
            };

            // KV sharing donor
            let kv_shared_donor_idx = if is_kv_shared {
                if is_sliding {
                    last_non_shared_sliding
                } else {
                    last_non_shared_global
                }
            } else {
                None
            };

            // Producer layers: last non-shared of each type
            let store_kv_for_sharing = shared_kv_layers > 0
                && !is_kv_shared
                && (last_non_shared_sliding == Some(layer_idx)
                    || last_non_shared_global == Some(layer_idx));

            let attention_wq = ct.tensor(reader, &format!("{blk}.attn_q.weight"), device)?;
            let attention_wk = ct.tensor(reader, &format!("{blk}.attn_k.weight"), device)?;
            let attention_wv = if ct
                .tensor_infos
                .contains_key(&format!("{blk}.attn_v.weight"))
            {
                ct.tensor(reader, &format!("{blk}.attn_v.weight"), device)?
            } else {
                ct.tensor(reader, &format!("{blk}.attn_k.weight"), device)?
            };
            let attention_wo = ct.tensor(reader, &format!("{blk}.attn_output.weight"), device)?;

            let attention_q_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.attn_q_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let attention_k_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.attn_k_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.attn_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let post_attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.post_attention_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.ffn_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let post_ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{blk}.post_ffw_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let feed_forward_gate = ct.tensor(reader, &format!("{blk}.ffn_gate.weight"), device)?;
            let feed_forward_up = ct.tensor(reader, &format!("{blk}.ffn_up.weight"), device)?;
            let feed_forward_down = ct.tensor(reader, &format!("{blk}.ffn_down.weight"), device)?;

            let gate_dims = feed_forward_gate.shape().dims();
            let up_dims = feed_forward_up.shape().dims();
            if gate_dims.len() != 2 || up_dims.len() != 2 || gate_dims[0] != up_dims[0] {
                candle::bail!(
                    "Gemma4 MLP: expected matching 2D gate/up, got gate {:?} up {:?}",
                    feed_forward_gate.shape(),
                    feed_forward_up.shape()
                )
            }
            let intermediate_size = gate_dims[0];
            let gate_up_qt = QTensor::cat(&[&feed_forward_gate, &feed_forward_up], 0)?;
            let mlp = Mlp {
                gate_up_proj: QMatMul::from_qtensor(gate_up_qt)?,
                feed_forward_down: QMatMul::from_qtensor(feed_forward_down)?,
                intermediate_size,
            };

            // PLE per-layer weights
            let inp_gate = if ct
                .tensor_infos
                .contains_key(&format!("{blk}.inp_gate.weight"))
            {
                Some(QMatMul::from_qtensor(ct.tensor(
                    reader,
                    &format!("{blk}.inp_gate.weight"),
                    device,
                )?)?)
            } else {
                None
            };
            let proj = if ct.tensor_infos.contains_key(&format!("{blk}.proj.weight")) {
                Some(QMatMul::from_qtensor(ct.tensor(
                    reader,
                    &format!("{blk}.proj.weight"),
                    device,
                )?)?)
            } else {
                None
            };
            let post_norm = if ct
                .tensor_infos
                .contains_key(&format!("{blk}.post_norm.weight"))
            {
                Some(RmsNorm::from_qtensor(
                    ct.tensor(reader, &format!("{blk}.post_norm.weight"), device)?,
                    rms_norm_eps,
                )?)
            } else {
                None
            };

            // Layer output scale
            let layer_output_scale = if ct
                .tensor_infos
                .contains_key(&format!("{blk}.layer_output_scale.weight"))
            {
                let t = ct.tensor(reader, &format!("{blk}.layer_output_scale.weight"), device)?;
                let t = t.dequantize(device)?;
                let val = t.to_vec1::<f32>()?;
                Some(val[0] as f64)
            } else {
                None
            };

            let sw = if is_sliding {
                Some(sliding_window_size)
            } else {
                None
            };

            let q_dim = head_count * layer_key_length;

            let rotary_emb_sliding = shared_rope_sliding.clone();
            let rotary_emb_global = shared_rope_global.clone();

            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");

            // Fused QKV projection for non-KV-shared layers. KV-shared layers
            // (L24-41 in E4B) only need Q at forward time — fusion would
            // waste kernel compute on unused K/V columns, so skip fusion.
            //
            // Quantized concat requires matching dtypes. Some GGUF models
            // (e.g. Gemma4 E4B Q4_K_M) use Q6K for wq and Q5K for wk/wv —
            // in that case fall back to fusing just wk+wv (same dtype)
            // and keep wq separate. If even that mismatches, disable fusion.
            let (attention_wqkv_fused, attention_wkv_fused) = if is_kv_shared {
                (None, None)
            } else if attention_wq.dtype() == attention_wk.dtype()
                && attention_wk.dtype() == attention_wv.dtype()
            {
                let fused = QTensor::cat(&[&attention_wq, &attention_wk, &attention_wv], 0)?;
                (Some(QMatMul::from_qtensor(fused)?), None)
            } else if attention_wk.dtype() == attention_wv.dtype() {
                let fused = QTensor::cat(&[&attention_wk, &attention_wv], 0)?;
                (None, Some(QMatMul::from_qtensor(fused)?))
            } else {
                (None, None)
            };

            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_wqkv_fused,
                attention_wkv_fused,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_q_norm,
                attention_k_norm,
                attention_norm,
                post_attention_norm,
                ffn_norm,
                post_ffn_norm,
                mlp,
                inp_gate,
                proj,
                post_norm,
                layer_output_scale,
                is_kv_shared,
                kv_shared_donor_idx,
                store_kv_for_sharing,
                layer_idx,
                n_head: head_count,
                n_kv_head: layer_kv_heads,
                head_dim: layer_key_length,
                q_dim,
                rms_norm_eps,
                is_sliding,
                sliding_window_size: sw,
                kv_f16: {
                    // Default: F16 KV for small models (<=42 layers) to save
                    // memory. Large models use F32 for precision.
                    // Override with KV_F16=0 to force F32 (removes ~4 dtype
                    // conversion kernels per layer per decode step —
                    // meaningful at small N where per-kernel overhead
                    // dominates compute).
                    let default = block_count <= 42;
                    match std::env::var("KV_F16").ok().as_deref() {
                        Some("0") | Some("false") => false,
                        Some("1") | Some("true") => true,
                        _ => default,
                    }
                },
                rotary_emb_sliding,
                rotary_emb_global,
                neg_inf: neg_inf.clone(),
                kv_cache: if is_sliding {
                    let ws = sw.unwrap_or(KV_CACHE_INIT_SEQ);
                    LayerKvCache::Rotating(candle_nn::kv_cache::RotatingKvCache::new(2, ws))
                } else {
                    LayerKvCache::Growing(candle_nn::kv_cache::KvCache::new(2, KV_CACHE_INIT_SEQ))
                },
                kv_caches_other: std::collections::HashMap::new(),
                current_seq_id: 0,
                span_attn,
                span_mlp,
            });
        }

        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        let shared_kv_states = vec![None; block_count];

        Ok(Self {
            tok_embeddings,
            tok_embeddings_device: device.clone(),
            embedding_length,
            layers,
            norm,
            output: QMatMul::from_qtensor(output)?,
            final_logit_softcapping,
            per_layer_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            ple_dim,
            block_count,
            shared_kv_states,
            shared_kv_states_other: std::collections::HashMap::new(),
            current_seq_id: 0,
            ple_cache: None,
            compressed_kv: None,
            use_compressed_for_attn: true,
            paged_store_enabled: true,
            span,
            span_output,
        })
    }

    /// Compute per-layer inputs by combining model projection + per-layer embedding.
    /// Returns [n_layers, B, S, ple_dim] worth of per-layer slices.
    fn compute_per_layer_inputs(
        &self,
        x: &Tensor,
        hidden_states: &Tensor,
    ) -> Result<Option<Vec<Tensor>>> {
        let (per_layer_embd, model_proj, proj_norm) = match (
            &self.per_layer_token_embd,
            &self.per_layer_model_proj,
            &self.per_layer_proj_norm,
        ) {
            (Some(e), Some(p), Some(n)) => (e, p, n),
            _ => return Ok(None),
        };

        // Match llama.cpp PLE computation exactly:
        // 1. Embedding: lookup + scale by sqrt(ple_dim)
        // Embedding is F16 for memory savings, convert to F32 for computation
        let per_layer_emb = per_layer_embd.forward(x)?.to_dtype(DType::F32)?;
        let per_layer_emb = (per_layer_emb * (self.ple_dim as f64).sqrt())?;

        // 2. Projection: matmul + scale by 1/sqrt(hidden_size)
        let model_proj_out = model_proj.forward(hidden_states)?;
        let model_proj_out = (model_proj_out * (1.0 / (self.embedding_length as f64).sqrt()))?;

        // 3. Reshape both to [B, S, n_layers, ple_dim], norm projection
        let (b, s) = x.dims2()?;
        let proj_4d = model_proj_out.reshape((b, s, self.block_count, self.ple_dim))?;
        let proj_normed = proj_norm.forward(&proj_4d)?;

        let emb_4d = per_layer_emb.reshape((b, s, self.block_count, self.ple_dim))?;

        // 4. Combine: (normed_proj + scaled_emb) * 1/sqrt(2)
        let inv_sqrt2 = 1.0 / (2.0f64).sqrt();
        let combined = ((&proj_normed + &emb_4d)? * inv_sqrt2)?;

        // 5. Split into per-layer slices: [B, S, ple_dim] each
        let mut per_layer_inputs = Vec::with_capacity(self.block_count);
        for i in 0..self.block_count {
            let slice = combined.narrow(2, i, 1)?.squeeze(2)?;
            per_layer_inputs.push(slice);
        }

        Ok(Some(per_layer_inputs))
    }

    /// Set a compressed KV cache backend (e.g., TurboQuant Metal GPU kernels).
    ///
    /// When set, decode-path attention uses compressed scores/gather instead of SDPA.
    /// Prefill path still uses standard attention to populate the compressed cache.
    pub fn set_compressed_kv(&mut self, backend: Box<dyn CompressedKVBackend>) {
        self.compressed_kv = Some(backend);
    }

    /// Check if compressed KV cache is enabled.
    pub fn has_compressed_kv(&self) -> bool {
        self.compressed_kv.is_some()
    }

    /// Toggle whether non-shared decode attention uses the paged compressed
    /// kernel (true, needed for batched multi-seq) or falls through to Metal
    /// SDPA on the local kv_cache (false, faster at short ctx for single-seq).
    /// Paged store still happens regardless, so per-seq state stays valid.
    pub fn set_use_compressed_for_attn(&mut self, on: bool) {
        self.use_compressed_for_attn = on;
    }

    /// Toggle whether `forward_attn` writes newly-appended K/V into the
    /// paged compressed backend. Turn this off during long stretches of
    /// single-seq SDPA decode to skip ~42 per-layer Metal dispatches per
    /// step. Turn it back on (after `migrate_seq_to_paged` on the currently
    /// active seq) before issuing a batched multi-seq forward.
    pub fn set_paged_store_enabled(&mut self, on: bool) {
        self.paged_store_enabled = on;
    }

    /// Bulk-copy an active seq's local `kv_cache` contents into the paged
    /// compressed backend. Needed when promoting a seq that was running
    /// under `paged_store_enabled=false` (SDPA fast path) into a batched
    /// multi-seq step that reads from paged blocks.
    ///
    /// For each non-KV-shared layer, reads the layer's current (K, V) from
    /// `LayerWeights.kv_cache` and hands it to `store_kv_for_seq`. Paged's
    /// `seq_len_before`/`cache_seq_len` diffing appends only the tokens
    /// missing from paged state (usually the N tokens produced during the
    /// SDPA-only window).
    pub fn migrate_seq_to_paged(&mut self, seq_id: u64) -> Result<()> {
        self.set_current_seq_id(seq_id);
        let Some(ckv) = self.compressed_kv.as_mut() else {
            return Ok(());
        };
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if layer.is_kv_shared {
                continue;
            }
            let (k_opt, v_opt) = layer.kv_cache.kv()?;
            let (Some(k), Some(v)) = (k_opt, v_opt) else {
                continue;
            };
            ckv.store_kv_for_seq(seq_id, layer_idx, &k, &v);
        }
        Ok(())
    }

    /// Clear all KV caches and shared KV states across all seqs.
    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.clear_all_seqs();
        }
        for state in &mut self.shared_kv_states {
            *state = None;
        }
        self.shared_kv_states_other.clear();
        self.current_seq_id = 0;
        for layer in &mut self.layers {
            layer.current_seq_id = 0;
        }
        if let Some(ref mut ckv) = self.compressed_kv {
            ckv.clear();
        }
    }

    /// Switch the active sequence across layers + compressed_kv + shared_kv_states.
    /// Lazy-creates fresh storage for unseen seq_ids; existing seqs are swapped in.
    pub fn set_current_seq_id(&mut self, seq_id: u64) {
        if seq_id == self.current_seq_id {
            if let Some(ref mut ckv) = self.compressed_kv {
                ckv.set_current_seq(seq_id);
            }
            return;
        }
        // Swap shared_kv_states.
        let fresh = self
            .shared_kv_states_other
            .remove(&seq_id)
            .unwrap_or_else(|| vec![None; self.block_count]);
        let old = std::mem::replace(&mut self.shared_kv_states, fresh);
        self.shared_kv_states_other.insert(self.current_seq_id, old);
        // Swap per-layer kv_cache.
        for layer in &mut self.layers {
            layer.set_current_seq_id(seq_id);
        }
        // Forward to compressed_kv backend (PagedKVBackend).
        if let Some(ref mut ckv) = self.compressed_kv {
            ckv.set_current_seq(seq_id);
        }
        self.current_seq_id = seq_id;
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.forward_with_layers(x, index_pos, None, false)
    }

    /// Forward pass with optional layer limit and all-position logits.
    ///
    /// - `num_layers`: Run only first N layers (for speculative draft). None = all.
    /// - `return_all_logits`: If true, return logits for ALL positions [b, seq, vocab]
    ///   instead of just the last position [b, vocab]. Used for speculative verification.
    pub fn forward_with_layers(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        num_layers: Option<usize>,
        return_all_logits: bool,
    ) -> Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let _enter = self.span.enter();

        // Row-level dequantize: extract only the rows we need from quantized embeddings
        let indices = x.flatten_all()?.to_vec1::<u32>()?;
        let mut layer_in = self
            .tok_embeddings
            .dequantize_rows(&indices, &self.tok_embeddings_device)?;
        layer_in = layer_in.reshape((b_sz, seq_len, self.embedding_length))?;
        layer_in = (layer_in * (self.embedding_length as f64).sqrt())?;

        let per_layer_inputs = self.compute_per_layer_inputs(x, &layer_in)?;

        let n_layers = num_layers.unwrap_or(self.layers.len());
        let allow_compressed = self.use_compressed_for_attn;
        let allow_store = self.paged_store_enabled;
        for (layer_idx, layer) in self.layers.iter_mut().take(n_layers).enumerate() {
            let attention_mask = if seq_len == 1 {
                None
            } else {
                Some(layer.mask(b_sz, seq_len, index_pos, x.device())?)
            };

            let residual = &layer_in;
            let xs = layer.attention_norm.forward(&layer_in)?;
            let xs = layer.forward_attn(
                &xs,
                attention_mask.as_ref(),
                index_pos,
                &mut self.shared_kv_states,
                &mut self.compressed_kv,
                allow_compressed,
                allow_store,
            )?;
            let xs = layer.post_attention_norm.forward(&xs)?;
            let mut hidden_states = (xs + residual)?;

            let residual = &hidden_states;
            let xs = layer.ffn_norm.forward(&hidden_states)?;
            let xs = layer.mlp.forward(&xs)?;
            let xs = layer.post_ffn_norm.forward(&xs)?;
            hidden_states = (residual + xs)?;

            if let (Some(gate), Some(proj), Some(norm)) =
                (&layer.inp_gate, &layer.proj, &layer.post_norm)
            {
                if let Some(ref pli) = per_layer_inputs {
                    let per_layer = &pli[layer_idx];
                    let residual = hidden_states.clone();
                    let gated = gate.forward(&hidden_states)?;
                    let gated = gated.gelu()?;
                    let gated = (gated * per_layer)?;
                    let projected = proj.forward(&gated)?;
                    let projected = norm.forward(&projected)?;
                    hidden_states = (residual + projected)?;
                }
            }

            if let Some(s) = layer.layer_output_scale {
                hidden_states = (hidden_states * s)?;
            }

            layer_in = hidden_states;
        }

        let x = if return_all_logits {
            layer_in // [b_sz, seq_len, hidden]
        } else {
            layer_in.i((.., seq_len - 1, ..))? // [b_sz, hidden]
        };
        let x = self.norm.forward(&x)?;
        let logits = self.output.forward(&x)?;

        match self.final_logit_softcapping {
            None => Ok(logits),
            Some(sc) => {
                let scaled = (&logits / sc)?;
                let capped = scaled.tanh()?;
                Ok((capped * sc)?)
            }
        }
    }

    /// Phase 5b-γ Stage 1: sequential multi-seq decode skeleton.
    ///
    /// Loops over seqs, swapping `compressed_kv` current seq per iteration and
    /// calling the regular single-seq `forward` for each. Used to exercise the
    /// multi-seq API end-to-end before the real batched path lands.
    ///
    /// **Correctness**: exact for N=1. For N>1, KV-sharing layers (which rely
    /// on `LayerWeights.kv_cache`, a single-seq container) will bleed state
    /// across seqs. The batched path in Stage 2+ replaces this with real
    /// per-seq isolation.
    ///
    /// `tokens`: [N, 1] u32 — one new token per sequence.
    /// `seq_ids`: length N — backend sequence identifiers.
    /// `index_positions`: length N — per-seq RoPE offset.
    /// Returns logits of shape [N, vocab].
    pub fn forward_batched_decode(
        &mut self,
        tokens: &Tensor,
        seq_ids: &[u64],
        index_positions: &[usize],
    ) -> Result<Tensor> {
        let n = seq_ids.len();
        if n == 0 {
            candle::bail!("forward_batched_decode: empty batch");
        }
        if tokens.dim(0)? != n || index_positions.len() != n {
            candle::bail!(
                "forward_batched_decode: length mismatch (tokens dim0={}, seq_ids={}, positions={})",
                tokens.dim(0)?,
                n,
                index_positions.len()
            );
        }

        let mut outs = Vec::with_capacity(n);
        for (i, (&seq_id, &index_pos)) in seq_ids.iter().zip(index_positions.iter()).enumerate() {
            self.set_current_seq_id(seq_id);
            let token_i = tokens.narrow(0, i, 1)?; // [1, 1]
            let logits_i = self.forward(&token_i, index_pos)?; // [1, vocab]
            outs.push(logits_i);
        }

        Tensor::cat(&outs, 0)
    }

    /// Phase 5b-γ Stage 2b-full-β: batched decode with per-seq attention loop.
    ///
    /// All non-attention ops (embed, norms, Q/K/V-proj, MLP, PLE, output) run
    /// as single batched kernels over the N-seq input. Attention remains a
    /// sequential per-seq loop internally (requires Stage 2b-full-γ to batch).
    ///
    /// For the linear/norm ops this amortizes 42 layers' worth of kernel
    /// dispatches across N seqs — expected ~1.5–1.8× over Stage 1's N×
    /// full-forward loop at N=4-8.
    ///
    /// `tokens`: [N, 1] u32. `seq_ids`: len N. `index_positions`: len N.
    /// Returns logits [N, vocab].
    pub fn forward_batched_decode_v2(
        &mut self,
        tokens: &Tensor,
        seq_ids: &[u64],
        index_positions: &[usize],
    ) -> Result<Tensor> {
        let n = seq_ids.len();
        if n == 0 {
            candle::bail!("forward_batched_decode_v2: empty batch");
        }
        if tokens.dim(0)? != n || tokens.dim(1)? != 1 || index_positions.len() != n {
            candle::bail!(
                "forward_batched_decode_v2: shape mismatch (tokens={:?}, seq_ids={}, positions={})",
                tokens.dims(),
                n,
                index_positions.len()
            );
        }

        // Batched embed (row-level dequant over all N token ids at once).
        let indices = tokens.flatten_all()?.to_vec1::<u32>()?;
        let mut layer_in = self
            .tok_embeddings
            .dequantize_rows(&indices, &self.tok_embeddings_device)?;
        layer_in = layer_in.reshape((n, 1usize, self.embedding_length))?;
        layer_in = (layer_in * (self.embedding_length as f64).sqrt())?;

        let per_layer_inputs = self.compute_per_layer_inputs(tokens, &layer_in)?;

        let n_layers = self.layers.len();
        for layer_idx in 0..n_layers {
            // Pre-attn norm (batched).
            let residual = layer_in.clone();
            let xs = self.layers[layer_idx].attention_norm.forward(&layer_in)?;

            // Attention: use batched compressed path when eligible
            // (non-shared layer + compressed_kv present). Fall back to per-seq
            // loop for KV-shared layers or when no compressed backend.
            let layer_is_shared = self.layers[layer_idx].is_kv_shared;
            let has_ckv = self.compressed_kv.is_some();
            let batched_disabled = std::env::var("DISABLE_BATCHED_ATTN").is_ok();
            let try_batched = !layer_is_shared && has_ckv && !batched_disabled;
            let try_batched_shared = layer_is_shared && !batched_disabled;

            let attn_out = if try_batched {
                self.forward_attn_batched_compressed(layer_idx, &xs, index_positions, seq_ids)?
            } else if try_batched_shared {
                self.forward_attn_shared_batched(layer_idx, &xs, index_positions, seq_ids)?
            } else {
                let mut attn_outs = Vec::with_capacity(n);
                for (i, (&seq_id, &index_pos)) in
                    seq_ids.iter().zip(index_positions.iter()).enumerate()
                {
                    self.set_current_seq_id(seq_id);
                    let xs_i = xs.narrow(0, i, 1)?;
                    let out_i = {
                        let ModelWeights {
                            layers,
                            shared_kv_states,
                            compressed_kv,
                            ..
                        } = &mut *self;
                        layers[layer_idx].forward_attn(
                            &xs_i,
                            None,
                            index_pos,
                            shared_kv_states,
                            compressed_kv,
                            true, // batched fallback path uses compressed if available
                            true, // batched path always stores into paged
                        )?
                    };
                    attn_outs.push(out_i);
                }
                Tensor::cat(&attn_outs, 0)?
            };

            let post = self.layers[layer_idx]
                .post_attention_norm
                .forward(&attn_out)?;
            let mut hidden_states = (post + &residual)?;

            // FFN block (batched).
            let ffn_residual = hidden_states.clone();
            let xs = self.layers[layer_idx].ffn_norm.forward(&hidden_states)?;
            let xs = self.layers[layer_idx].mlp.forward(&xs)?;
            let xs = self.layers[layer_idx].post_ffn_norm.forward(&xs)?;
            hidden_states = (&ffn_residual + xs)?;

            // PLE (batched).
            let layer = &self.layers[layer_idx];
            if let (Some(gate), Some(proj), Some(norm)) =
                (&layer.inp_gate, &layer.proj, &layer.post_norm)
            {
                if let Some(ref pli) = per_layer_inputs {
                    let per_layer = &pli[layer_idx];
                    let ple_residual = hidden_states.clone();
                    let gated = gate.forward(&hidden_states)?;
                    let gated = gated.gelu()?;
                    let gated = (gated * per_layer)?;
                    let projected = proj.forward(&gated)?;
                    let projected = norm.forward(&projected)?;
                    hidden_states = (ple_residual + projected)?;
                }
            }

            if let Some(s) = self.layers[layer_idx].layer_output_scale {
                hidden_states = (hidden_states * s)?;
            }

            layer_in = hidden_states;
        }

        // Final norm + output (batched).
        let x = layer_in.i((.., 0, ..))?; // seq=1, pick position 0 → [N, H]
        let x = self.norm.forward(&x)?;
        let logits = self.output.forward(&x)?; // [N, vocab]

        match self.final_logit_softcapping {
            None => Ok(logits),
            Some(sc) => {
                let scaled = (&logits / sc)?;
                let capped = scaled.tanh()?;
                Ok((capped * sc)?)
            }
        }
    }

    /// Batched attention for non-shared layers with a compressed KV backend.
    ///
    /// Steps:
    /// 1. Batched Q/K/V projections + norms on `x: [N, 1, H]`.
    /// 2. Batched per-seq RoPE.
    /// 3. Per-seq loop: `set_current_seq_id` → `kv_cache.append` (for threshold
    ///    bookkeeping) → `store_kv_for_seq` → donor stash in `shared_kv_states`.
    /// 4. Batched `compressed_attention_batched` (1 kernel dispatch for N seqs).
    /// 5. Falls back to per-seq SDPA if backend returns `None` (unlikely for
    ///    `PagedKVBackend`) or any seq is below the TQ threshold.
    /// 6. Batched output projection.
    ///
    /// Preconditions: layer is non-shared; `compressed_kv` is `Some`.
    fn forward_attn_batched_compressed(
        &mut self,
        layer_idx: usize,
        x: &Tensor,
        positions: &[usize],
        seq_ids: &[u64],
    ) -> Result<Tensor> {
        let n = seq_ids.len();

        // --- Step 1: batched Q/K/V projections + norms. ---
        // Mirrors the fusion priority in `forward_attn`:
        //   1. full QKV fused (one QMatMul + 3-way split)
        //   2. KV-only fused + separate Q (two QMatMul)
        //   3. three separate QMatMul
        let (q, k, v, n_head, n_kv_head, head_dim, q_dim, kv_f16, is_sliding, rms_eps) = {
            let layer = &self.layers[layer_idx];
            let kv_dim_flat = layer.n_kv_head * layer.head_dim;
            let (q_flat, k_flat, v_flat) = if let Some(qkv) = layer.attention_wqkv_fused.as_ref() {
                let qkv = qkv.forward(x)?;
                let q = qkv.narrow(D::Minus1, 0, layer.q_dim)?;
                let k = qkv.narrow(D::Minus1, layer.q_dim, kv_dim_flat)?;
                let v = qkv.narrow(D::Minus1, layer.q_dim + kv_dim_flat, kv_dim_flat)?;
                (q, k, v)
            } else if let Some(kv) = layer.attention_wkv_fused.as_ref() {
                let q = layer.attention_wq.forward(x)?;
                let kv = kv.forward(x)?;
                let k = kv.narrow(D::Minus1, 0, kv_dim_flat)?;
                let v = kv.narrow(D::Minus1, kv_dim_flat, kv_dim_flat)?;
                (q, k, v)
            } else {
                let q = layer.attention_wq.forward(x)?;
                let k = layer.attention_wk.forward(x)?;
                let v = layer.attention_wv.forward(x)?;
                (q, k, v)
            };
            let q = q_flat
                .reshape((n, 1, layer.n_head, layer.head_dim))?
                .transpose(1, 2)?;
            let q = layer.attention_q_norm.forward(&q.contiguous()?)?;

            let k = k_flat
                .reshape((n, 1, layer.n_kv_head, layer.head_dim))?
                .transpose(1, 2)?;
            let v = v_flat
                .reshape((n, 1, layer.n_kv_head, layer.head_dim))?
                .transpose(1, 2)?;
            let k = layer.attention_k_norm.forward(&k.contiguous()?)?;
            let v = v_norm(&v, layer.rms_norm_eps)?;

            // --- Step 2: batched per-seq RoPE. ---
            let (q, k) = if layer.is_sliding {
                layer
                    .rotary_emb_sliding
                    .apply_rotary_emb_qkv_batched(&q, &k, positions)?
            } else {
                layer
                    .rotary_emb_global
                    .apply_rotary_emb_qkv_batched(&q, &k, positions)?
            };
            (
                q,
                k,
                v,
                layer.n_head,
                layer.n_kv_head,
                layer.head_dim,
                layer.q_dim,
                layer.kv_f16,
                layer.is_sliding,
                layer.rms_norm_eps,
            )
        };
        let _ = (is_sliding, rms_eps); // used above; silence unused vars from capture

        // --- Step 3: per-seq store loop. ---
        static TQ_THRESHOLD_STORE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let tq_thresh = *TQ_THRESHOLD_STORE.get_or_init(|| {
            std::env::var("TQ_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2048)
        });

        let mut all_past_threshold = true;
        for (i, &seq_id) in seq_ids.iter().enumerate() {
            self.set_current_seq_id(seq_id);
            let k_i = k.narrow(0, i, 1)?.contiguous()?;
            let v_i = v.narrow(0, i, 1)?.contiguous()?;
            let (k_app, v_app) = {
                let layer = &mut self.layers[layer_idx];
                if kv_f16 {
                    let k_f16 = k_i.to_dtype(DType::F16)?;
                    let v_f16 = v_i.to_dtype(DType::F16)?;
                    layer.kv_cache.append(&k_f16, &v_f16)?
                } else {
                    layer.kv_cache.append(&k_i, &v_i)?
                }
            };
            let cur_len = self.layers[layer_idx].kv_cache.current_seq_len();
            if cur_len >= tq_thresh {
                if let Some(ref mut ckv) = self.compressed_kv {
                    ckv.store_kv(layer_idx, &k_app, &v_app);
                }
            } else {
                all_past_threshold = false;
            }
            // Donor stash for KV sharing.
            if self.layers[layer_idx].store_kv_for_sharing {
                self.shared_kv_states[layer_idx] = Some((k_app.clone(), v_app.clone()));
            }
        }

        // --- Step 4: batched compressed attention (1 dispatch). ---
        let attn_tensor = if all_past_threshold {
            let ckv = self.compressed_kv.as_mut().unwrap();
            ckv.compressed_attention_batched(layer_idx, &q, seq_ids, n_head, n_kv_head, head_dim)
        } else {
            None
        };

        let attn = match attn_tensor {
            Some(t) => t,
            None => candle::bail!(
                "forward_attn_batched_compressed: compressed_attention_batched returned None for layer {layer_idx}; SDPA fallback not implemented"
            ),
        };

        // --- Step 6: batched output projection. ---
        let attn_reshaped = attn.transpose(1, 2)?.reshape((n, 1usize, q_dim))?;
        self.layers[layer_idx].attention_wo.forward(&attn_reshaped)
    }

    /// Batched attention for KV-shared layers (L24-41 in E4B).
    ///
    /// Avoids the N × 42-layer `set_current_seq_id` swap cost of the per-seq
    /// fallback by peeking directly into `shared_kv_states_other[seq_id]` for
    /// non-current seqs' donor K/V. Each seq's SDPA still runs independently
    /// (variable ctx per seq — padding-based batched SDPA is a future step).
    ///
    /// Steps:
    /// 1. Batched Q proj + norm on `x: [N, 1, H]`.
    /// 2. Batched per-seq RoPE on Q only (donor K already has RoPE).
    /// 3. Gather per-seq donor `(K_i, V_i)` via direct HashMap peek.
    /// 4. Per-seq SDPA (n_q × 1 × d attends to donor K/V of shape 1 × n_kv × ctx_i × d).
    /// 5. Concat + batched output projection.
    ///
    /// Precondition: layer is KV-shared (`is_kv_shared=true`).
    fn forward_attn_shared_batched(
        &mut self,
        layer_idx: usize,
        x: &Tensor,
        positions: &[usize],
        seq_ids: &[u64],
    ) -> Result<Tensor> {
        let n = seq_ids.len();

        // Step 1-2: batched Q proj + norm + RoPE (no K/V proj for shared layers).
        let (q_roped, n_kv_head, q_dim, kv_f16, donor_idx) = {
            let layer = &self.layers[layer_idx];
            let donor_idx = layer.kv_shared_donor_idx.ok_or_else(|| {
                candle::Error::Msg(format!(
                    "forward_attn_shared_batched: layer {layer_idx} has no donor"
                ))
            })?;
            let q = layer.attention_wq.forward(x)?;
            let q = q
                .reshape((n, 1, layer.n_head, layer.head_dim))?
                .transpose(1, 2)?;
            let q = layer.attention_q_norm.forward(&q.contiguous()?)?;
            // Batched RoPE via dummy K (discard K output).
            let dummy_k = q.narrow(1, 0, layer.n_kv_head)?;
            let (q_roped, _) = if layer.is_sliding {
                layer
                    .rotary_emb_sliding
                    .apply_rotary_emb_qkv_batched(&q, &dummy_k, positions)?
            } else {
                layer
                    .rotary_emb_global
                    .apply_rotary_emb_qkv_batched(&q, &dummy_k, positions)?
            };
            (
                q_roped,
                layer.n_kv_head,
                layer.q_dim,
                layer.kv_f16,
                donor_idx,
            )
        };

        // Step 3: gather per-seq donor K/V by peeking into shared_kv_states_other.
        let mut ks: Vec<Tensor> = Vec::with_capacity(n);
        let mut vs: Vec<Tensor> = Vec::with_capacity(n);
        for &sid in seq_ids {
            let kv = if sid == self.current_seq_id {
                self.shared_kv_states[donor_idx].as_ref()
            } else {
                self.shared_kv_states_other
                    .get(&sid)
                    .and_then(|v| v.get(donor_idx))
                    .and_then(|o| o.as_ref())
            };
            let (k, v) = kv.ok_or_else(|| {
                candle::Error::Msg(format!(
                    "forward_attn_shared_batched: seq {sid} missing donor KV for layer {donor_idx}"
                ))
            })?;
            ks.push(k.clone());
            vs.push(v.clone());
        }
        let _ = n_kv_head;

        // Step 4: per-seq SDPA. Each seq has its own ctx length and K/V.
        // Attempted padded-batched SDPA (Stage 2b-full-ε) but candle's Metal
        // vector-SDPA path (qseq=1) silently drops the mask, and manual
        // matmul-softmax-matmul was slower than N per-seq F16 SDPA calls.
        // Staying with δ.
        let mut attn_outs: Vec<Tensor> = Vec::with_capacity(n);
        for (i, (k_i, v_i)) in ks.iter().zip(vs.iter()).enumerate() {
            let q_i = q_roped.narrow(0, i, 1)?.contiguous()?;
            let out_i = if kv_f16 {
                let q_f16 = q_i.to_dtype(DType::F16)?;
                candle_nn::ops::sdpa(&q_f16, k_i, v_i, None, false, 1.0, 1.0)?
                    .to_dtype(DType::F32)?
            } else {
                candle_nn::ops::sdpa(&q_i, k_i, v_i, None, false, 1.0, 1.0)?
            };
            attn_outs.push(out_i);
        }
        let attn = Tensor::cat(&attn_outs, 0)?; // [N, n_head, 1, d]
                                                // attn shape: [N, n_head, 1, d]

        // Step 5: batched output projection.
        let attn_reshaped = attn.transpose(1, 2)?.reshape((n, 1usize, q_dim))?;
        self.layers[layer_idx].attention_wo.forward(&attn_reshaped)
    }

    /// Snapshot KV cache seq lengths for rollback (speculative decoding).
    pub fn snapshot_kv_cache(&self) -> Vec<usize> {
        self.layers
            .iter()
            .map(|l| l.kv_cache.current_seq_len())
            .collect()
    }

    /// Roll back KV caches to a previous snapshot.
    pub fn rollback_kv_cache(&mut self, snapshot: &[usize]) {
        for (layer, &len) in self.layers.iter_mut().zip(snapshot.iter()) {
            layer.kv_cache.set_seq_len(len);
        }
        for state in &mut self.shared_kv_states {
            *state = None;
        }
    }
}
