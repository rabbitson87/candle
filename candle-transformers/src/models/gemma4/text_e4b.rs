//! Gemma 4 E4B text decoder with PLE (Per-Layer Embedding), KV sharing,
//! and optional TurboQuant GPU acceleration.

use std::sync::Arc;

use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{linear_no_bias as linear, Activation, Linear, VarBuilder};

use super::config_e4b::Gemma3nTextConfig;

#[cfg(feature = "turboquant")]
use super::tq_gpu::{GpuCompressedCache, GpuTurboQuant};
#[cfg(feature = "turboquant")]
use std::sync::Mutex;

// ── RmsNorm (Gemma 4 E4B style: weight * x, NOT (1+weight)*x) ─────────────

#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let internal_dtype = match x_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };
        let hidden_size = x.dim(D::Minus1)?;
        let x = x.to_dtype(internal_dtype)?;
        let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        let x_normed = x.broadcast_div(&(norm_x + self.eps)?.sqrt()?)?;
        x_normed.to_dtype(x_dtype)?.broadcast_mul(&self.weight)
    }
}

/// Pure RMS normalization without learned weight (used for V norm).
fn v_norm(v: &Tensor, eps: f64) -> Result<Tensor> {
    let original_dtype = v.dtype();
    let v_f32 = v.to_dtype(DType::F32)?;
    let mean_sq = v_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let rms = (mean_sq + eps)?.sqrt()?;
    v_f32.broadcast_div(&rms)?.to_dtype(original_dtype)
}

// ── RotaryEmbedding (standard, for sliding layers) ─────────────────────────

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(
        dtype: DType,
        head_dim: usize,
        rope_theta: f64,
        max_seq_len: usize,
        dev: &Device,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / head_dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.sin.narrow(0, seqlen_offset, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

// ── ProportionalRotaryEmbedding (for global/full layers) ───────────────────

#[derive(Debug, Clone)]
struct ProportionalRotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl ProportionalRotaryEmbedding {
    fn new(
        dtype: DType,
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f64,
        max_seq_len: usize,
        dev: &Device,
    ) -> Result<Self> {
        let rope_angles = (partial_rotary_factor * head_dim as f64 / 2.0) as usize;
        let half_dim = head_dim / 2;

        let mut inv_freq_vec = Vec::with_capacity(half_dim);
        for i in 0..rope_angles {
            inv_freq_vec.push(1f32 / (rope_theta as f32).powf((2 * i) as f32 / head_dim as f32));
        }
        // Pad with zeros for non-rotated dimensions -> cos=1, sin=0 -> identity
        inv_freq_vec.resize(half_dim, 0f32);

        let inv_freq = Tensor::from_vec(inv_freq_vec, (1, half_dim), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;

        Ok(Self { cos, sin })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.sin.narrow(0, seqlen_offset, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

// ── MLP ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
struct MLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl MLP {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        act: Activation,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gate_proj = linear(hidden_size, intermediate_size, vb.pp("gate_proj"))?;
        let up_proj = linear(hidden_size, intermediate_size, vb.pp("up_proj"))?;
        let down_proj = linear(intermediate_size, hidden_size, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: act,
        })
    }
}

impl Module for MLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

// ── Flash attention ────────────────────────────────────────────────────────

#[cfg(feature = "flash-attn")]
fn flash_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    causal: bool,
) -> Result<Tensor> {
    candle_flash_attn::flash_attn(q, k, v, softmax_scale, causal)
}

#[cfg(not(feature = "flash-attn"))]
fn flash_attn(_: &Tensor, _: &Tensor, _: &Tensor, _: f32, _: bool) -> Result<Tensor> {
    unimplemented!("compile with '--features flash-attn'")
}

// ── KvCache ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
enum KvCache {
    Normal(candle_nn::kv_cache::KvCache),
    Rotating(candle_nn::kv_cache::RotatingKvCache),
}

// ── Attention ──────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Attention {
    q_proj: Linear,
    // K/V projections are None for KV-shared layers (untrained weights skipped)
    k_proj: Option<Linear>,
    v_proj: Option<Linear>,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    is_sliding: bool,
    is_kv_shared: bool,
    /// For KV-shared layers: the layer index to read shared KV from
    kv_shared_layer_index: Option<usize>,
    /// For KV-producer layers: store KV for sharing
    store_kv_for_sharing: bool,
    layer_idx: usize,
    rotary_emb_global: Arc<ProportionalRotaryEmbedding>,
    rotary_emb_local: Arc<RotaryEmbedding>,
    kv_cache: KvCache,
    use_flash_attn: bool,
    #[cfg(feature = "turboquant")]
    tq: Option<Arc<GpuTurboQuant>>,
    #[cfg(feature = "turboquant")]
    tq_cache: Option<Arc<Mutex<GpuCompressedCache>>>,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rotary_emb_global: Arc<ProportionalRotaryEmbedding>,
        rotary_emb_local: Arc<RotaryEmbedding>,
        cfg: &Gemma3nTextConfig,
        layer_idx: usize,
        is_kv_shared: bool,
        kv_shared_layer_index: Option<usize>,
        store_kv_for_sharing: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let is_sliding = cfg.is_sliding(layer_idx);

        let (head_dim, num_kv_heads) = if is_sliding {
            (cfg.head_dim, cfg.num_key_value_heads)
        } else {
            (
                cfg.effective_global_head_dim(),
                cfg.effective_global_kv_heads(),
            )
        };

        let num_kv_groups = num_heads / num_kv_heads;
        let q_proj = linear(hidden_sz, num_heads * head_dim, vb.pp("q_proj"))?;
        let q_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?;

        // KV-shared layers don't have trained K/V projections
        let (k_proj, v_proj, k_norm) = if is_kv_shared {
            (None, None, None)
        } else {
            let kp = linear(hidden_sz, num_kv_heads * head_dim, vb.pp("k_proj"))?;
            let vp = linear(hidden_sz, num_kv_heads * head_dim, vb.pp("v_proj"))?;
            let kn = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?;
            (Some(kp), Some(vp), Some(kn))
        };

        let o_proj = linear(num_heads * head_dim, hidden_sz, vb.pp("o_proj"))?;

        let kv_cache = if is_kv_shared {
            // Shared layers don't maintain their own cache
            KvCache::Normal(candle_nn::kv_cache::KvCache::new(2, 1))
        } else if is_sliding {
            KvCache::Rotating(candle_nn::kv_cache::RotatingKvCache::new(
                2,
                cfg.sliding_window,
            ))
        } else {
            KvCache::Normal(candle_nn::kv_cache::KvCache::new(
                2,
                cfg.max_position_embeddings,
            ))
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            is_sliding,
            is_kv_shared,
            kv_shared_layer_index,
            store_kv_for_sharing,
            layer_idx,
            rotary_emb_global,
            rotary_emb_local,
            kv_cache,
            use_flash_attn: cfg.use_flash_attn,
            #[cfg(feature = "turboquant")]
            tq: None,
            #[cfg(feature = "turboquant")]
            tq_cache: None,
        })
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        sliding_attention_mask: Option<&Tensor>,
        seqlen_offset: usize,
        shared_kv_states: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor> {
        #[cfg(feature = "turboquant")]
        if self.tq.is_some() && self.tq_cache.is_some() && !self.is_kv_shared {
            return self.forward_turboquant_gpu(
                xs,
                attention_mask,
                sliding_attention_mask,
                seqlen_offset,
                shared_kv_states,
            );
        }

        let (b_sz, q_len, _) = xs.dims3()?;

        // Q projection + norm
        let mut q = self.q_proj.forward(xs)?;
        q = q
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        q = self.q_norm.forward(&q)?;

        // Get K/V: compute own or reuse shared
        let (k, v) = if self.is_kv_shared {
            // Reuse KV from the donor layer
            let donor_idx = self.kv_shared_layer_index.unwrap();
            let (k_shared, v_shared) = shared_kv_states[donor_idx].as_ref().ok_or_else(|| {
                candle::Error::Msg(format!(
                    "Layer {} needs shared KV from layer {}, but it's not available",
                    self.layer_idx, donor_idx
                ))
            })?;
            (k_shared.clone(), v_shared.clone())
        } else {
            let k_proj = self.k_proj.as_ref().unwrap();
            let v_proj = self.v_proj.as_ref().unwrap();
            let k_norm_layer = self.k_norm.as_ref().unwrap();

            let mut k = k_proj.forward(xs)?;
            let v = v_proj.forward(xs)?;

            k = k
                .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;

            // K norm + V norm (V norm has NO learned weight)
            k = k_norm_layer.forward(&k)?;
            let v = v_norm(&v, self.rms_norm_eps)?;

            // Apply RoPE
            let (q_r, k_r) = if self.is_sliding {
                self.rotary_emb_local
                    .apply_rotary_emb_qkv(&q, &k, seqlen_offset)?
            } else {
                self.rotary_emb_global
                    .apply_rotary_emb_qkv(&q, &k, seqlen_offset)?
            };
            q = q_r;

            // KV Cache
            let (k_cached, v_cached) = match &mut self.kv_cache {
                KvCache::Normal(cache) => cache.append(&k_r, &v)?,
                KvCache::Rotating(cache) => cache.append(&k_r, &v)?,
            };

            // Store KV for sharing if this is a producer layer
            if self.store_kv_for_sharing {
                shared_kv_states[self.layer_idx] = Some((k_cached.clone(), v_cached.clone()));
            }

            (k_cached, v_cached)
        };

        let mask = if self.is_sliding {
            sliding_attention_mask
        } else {
            attention_mask
        };

        // Attention scaling = 1.0 (E4B: Q/K already RmsNorm'd)
        // Metal SDPA handles GQA natively (no repeat_kv needed)
        let attn_output = if self.use_flash_attn {
            let q = q.transpose(1, 2)?;
            let k = crate::utils::repeat_kv(k, self.num_kv_groups)?
                .contiguous()?
                .transpose(1, 2)?;
            let v = crate::utils::repeat_kv(v, self.num_kv_groups)?
                .contiguous()?
                .transpose(1, 2)?;
            flash_attn(&q, &k, &v, 1.0f32, mask.is_some())?.transpose(1, 2)?
        } else if q.device().is_metal() {
            // Fused Metal SDPA kernel — handles GQA, masking, softmax in one dispatch
            candle_nn::ops::sdpa(&q, &k, &v, mask, false, 1.0, 1.0)?
        } else {
            // CPU/CUDA fallback: manual GQA repeat + matmul
            let k = crate::utils::repeat_kv(k, self.num_kv_groups)?.contiguous()?;
            let v = crate::utils::repeat_kv(v, self.num_kv_groups)?.contiguous()?;
            let attn_weights = q.matmul(&k.transpose(2, 3)?)?;
            let attn_weights = match mask {
                None => attn_weights,
                Some(mask) => attn_weights.broadcast_add(mask)?,
            };
            let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
            attn_weights.matmul(&v)?
        };

        attn_output
            .transpose(1, 2)?
            .reshape((b_sz, q_len, ()))?
            .apply(&self.o_proj)
    }

    #[cfg(feature = "turboquant")]
    fn forward_turboquant_gpu(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        sliding_attention_mask: Option<&Tensor>,
        seqlen_offset: usize,
        shared_kv_states: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor> {
        let tq = self.tq.as_ref().unwrap();
        let tq_cache = self.tq_cache.as_ref().unwrap();
        let (b_sz, q_len, _) = xs.dims3()?;

        // Q projection + norm
        let mut q = self.q_proj.forward(xs)?;
        q = q
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        q = self.q_norm.forward(&q)?;

        // K/V projection + norms
        let k_proj = self.k_proj.as_ref().unwrap();
        let v_proj = self.v_proj.as_ref().unwrap();
        let k_norm_layer = self.k_norm.as_ref().unwrap();

        let mut k = k_proj.forward(xs)?;
        let v = v_proj.forward(xs)?;

        k = k
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        k = k_norm_layer.forward(&k)?;
        let v = v_norm(&v, self.rms_norm_eps)?;

        // Apply RoPE
        let (q, k) = if self.is_sliding {
            self.rotary_emb_local
                .apply_rotary_emb_qkv(&q, &k, seqlen_offset)?
        } else {
            self.rotary_emb_global
                .apply_rotary_emb_qkv(&q, &k, seqlen_offset)?
        };

        // Store uncompressed KV through normal cache for KV-sharing layers to reuse
        if self.store_kv_for_sharing {
            let (k_cached, v_cached) = match &mut self.kv_cache {
                KvCache::Normal(cache) => cache.append(&k, &v)?,
                KvCache::Rotating(cache) => cache.append(&k, &v)?,
            };
            shared_kv_states[self.layer_idx] = Some((k_cached, v_cached));
        }

        // TurboQuant compress K/V and append to cache
        let (key_codes, key_scales) = tq.compress(&k, self.num_kv_heads)?;
        let (val_codes, val_scales) = tq.compress(&v, self.num_kv_heads)?;

        {
            let mut cache = tq_cache
                .lock()
                .map_err(|e| candle::Error::Msg(format!("TQ cache lock failed: {e}")))?;
            cache.append(
                self.layer_idx,
                &key_codes,
                &key_scales,
                &val_codes,
                &val_scales,
            )?;
        }

        // Score: Q x dequantized-K
        let cache = tq_cache
            .lock()
            .map_err(|e| candle::Error::Msg(format!("TQ cache lock failed: {e}")))?;
        let (all_key_codes, all_key_scales) = cache.get_keys(self.layer_idx)?;
        let scores = tq.score(&q, &all_key_codes, &all_key_scales, self.num_kv_groups)?;

        let mask = if self.is_sliding {
            sliding_attention_mask
        } else {
            attention_mask
        };
        let scores = match mask {
            None => scores,
            Some(mask) => scores.broadcast_add(&mask.to_dtype(DType::F32)?)?,
        };
        let weights = candle_nn::ops::softmax_last_dim(&scores)?;

        // Weighted sum over dequantized V
        let (all_val_codes, all_val_scales) = cache.get_values(self.layer_idx)?;
        let attn_output = tq.weighted_sum(
            &weights,
            &all_val_codes,
            &all_val_scales,
            self.num_kv_groups,
        )?;

        // Convert back to model dtype (TQ operates in F32, model uses BF16)
        let input_dtype = xs.dtype();
        attn_output
            .to_dtype(input_dtype)?
            .transpose(1, 2)?
            .reshape((b_sz, q_len, ()))?
            .apply(&self.o_proj)
    }

    fn clear_kv_cache(&mut self) {
        match &mut self.kv_cache {
            KvCache::Normal(c) => c.reset(),
            KvCache::Rotating(c) => c.reset(),
        }
    }
}

// ── DecoderLayer (HF order: Attention → MLP → PLE → layer_scalar) ────────

#[derive(Clone)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    post_feedforward_layernorm: RmsNorm,
    // PLE components (applied AFTER MLP per HF reference)
    per_layer_input_gate: Option<Linear>,
    per_layer_projection: Option<Linear>,
    post_per_layer_input_norm: Option<RmsNorm>,
    ple_act_fn: Activation,
    layer_scalar: Option<Tensor>,
    #[allow(dead_code)]
    is_sliding: bool,
    #[allow(dead_code)]
    layer_idx: usize,
}

impl DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rotary_emb_global: Arc<ProportionalRotaryEmbedding>,
        rotary_emb_local: Arc<RotaryEmbedding>,
        cfg: &Gemma3nTextConfig,
        layer_idx: usize,
        is_kv_shared: bool,
        kv_shared_layer_index: Option<usize>,
        store_kv_for_sharing: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let is_sliding = cfg.is_sliding(layer_idx);
        let self_attn = Attention::new(
            rotary_emb_global,
            rotary_emb_local,
            cfg,
            layer_idx,
            is_kv_shared,
            kv_shared_layer_index,
            store_kv_for_sharing,
            vb.pp("self_attn"),
        )?;

        let intermediate_size = cfg.intermediate_size.for_layer(layer_idx);
        let mlp = MLP::new(
            cfg.hidden_size,
            intermediate_size,
            cfg.hidden_activation,
            vb.pp("mlp"),
        )?;

        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let pre_feedforward_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("pre_feedforward_layernorm"),
        )?;
        let post_feedforward_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_feedforward_layernorm"),
        )?;

        // PLE: per-layer input gate and projection (optional)
        let per_layer_input_gate = vb
            .pp("per_layer_input_gate")
            .get((cfg.hidden_size_per_layer_input, cfg.hidden_size), "weight")
            .ok()
            .map(|w| Linear::new(w, None));
        let per_layer_projection = vb
            .pp("per_layer_projection")
            .get((cfg.hidden_size, cfg.hidden_size_per_layer_input), "weight")
            .ok()
            .map(|w| Linear::new(w, None));
        let post_per_layer_input_norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_per_layer_input_norm"),
        )
        .ok();
        let layer_scalar = vb.get(1, "layer_scalar").ok();

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
            ple_act_fn: cfg.hidden_activation,
            layer_scalar,
            is_sliding,
            layer_idx,
        })
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        per_layer_input: Option<&Tensor>,
        attention_mask: Option<&Tensor>,
        sliding_attention_mask: Option<&Tensor>,
        seqlen_offset: usize,
        shared_kv_states: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor> {
        // 1. Attention block (pre-norm + post-norm sandwich)
        let residual = xs.clone();
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self.self_attn.forward(
            &xs,
            attention_mask,
            sliding_attention_mask,
            seqlen_offset,
            shared_kv_states,
        )?;
        let xs = xs.apply(&self.post_attention_layernorm)?;
        let mut hidden_states = (xs + &residual)?;

        // 2. Feed-forward (MLP) block
        let residual = hidden_states.clone();
        let xs = hidden_states.apply(&self.pre_feedforward_layernorm)?;
        let xs = xs.apply(&self.mlp)?;
        let xs = xs.apply(&self.post_feedforward_layernorm)?;
        hidden_states = (residual + xs)?;

        // 3. PLE block (AFTER MLP, per HF reference)
        //    gate(hidden_states) → act_fn → element-wise * per_layer_input → project → norm → residual add
        if let (Some(gate), Some(proj), Some(norm), Some(per_layer)) = (
            &self.per_layer_input_gate,
            &self.per_layer_projection,
            &self.post_per_layer_input_norm,
            per_layer_input,
        ) {
            let residual = hidden_states.clone();
            let gated = hidden_states.apply(gate)?; // [B,S,2560] → [B,S,256]
            let gated = gated.apply(&self.ple_act_fn)?; // GeLU activation
            let gated = (gated * per_layer)?; // element-wise [B,S,256]
            let projected = gated.apply(proj)?; // [B,S,256] → [B,S,2560]
            let projected = norm.forward(&projected)?; // RmsNorm
            hidden_states = (residual + projected)?;
        }

        // 4. Layer scalar (applied last)
        if let Some(ref scalar) = self.layer_scalar {
            hidden_states = hidden_states.broadcast_mul(scalar)?;
        }

        Ok(hidden_states)
    }

    fn clear_kv_cache(&mut self) {
        self.self_attn.clear_kv_cache()
    }
}

// ── Causal mask ────────────────────────────────────────────────────────────

fn prepare_decoder_attention_mask(
    b_size: usize,
    tgt_len: usize,
    seqlen_offset: usize,
    sliding_window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mask: Vec<_> = if let Some(sliding_window) = sliding_window {
        (0..tgt_len)
            .flat_map(|i| {
                (0..tgt_len).map(move |j| {
                    if i < j || j + sliding_window < i {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect()
    } else {
        (0..tgt_len)
            .flat_map(|i| (0..tgt_len).map(move |j| if i < j { f32::NEG_INFINITY } else { 0f32 }))
            .collect()
    };
    let mask = Tensor::from_slice(&mask, (tgt_len, tgt_len), device)?;
    let mask = if seqlen_offset > 0 {
        let mask0 = Tensor::zeros((tgt_len, seqlen_offset), DType::F32, device)?;
        Tensor::cat(&[&mask0, &mask], D::Minus1)?
    } else {
        mask
    };
    mask.expand((b_size, 1, tgt_len, tgt_len + seqlen_offset))?
        .to_dtype(dtype)
}

// ── TextModel ──────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct TextModel {
    embed_tokens: candle_nn::Embedding,
    embed_tokens_per_layer: Option<candle_nn::Embedding>,
    per_layer_model_projection: Option<Linear>,
    per_layer_projection_norm: Option<RmsNorm>,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    final_logit_softcapping: Option<f64>,
    device: Device,
    dtype: DType,
    hidden_size: usize,
    hidden_size_per_layer_input: usize,
    num_hidden_layers: usize,
    sliding_window: usize,
    /// Per-layer shared KV states for KV sharing
    shared_kv_states: Vec<Option<(Tensor, Tensor)>>,
}

impl TextModel {
    pub fn new(cfg: &Gemma3nTextConfig, vb: VarBuilder) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;

        // Per-layer embedding (PLE)
        // embed_tokens_per_layer outputs [vocab, num_layers * hidden_size_per_layer_input]
        let total_ple_dim = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        let embed_tokens_per_layer = if cfg.hidden_size_per_layer_input > 0 {
            candle_nn::embedding(
                cfg.vocab_size_per_layer_input,
                total_ple_dim,
                vb_m.pp("embed_tokens_per_layer"),
            )
            .ok()
        } else {
            None
        };

        // per_layer_model_projection: hidden_size -> num_layers * hidden_size_per_layer_input
        let per_layer_model_projection = vb_m
            .pp("per_layer_model_projection")
            .get((total_ple_dim, cfg.hidden_size), "weight")
            .ok()
            .map(|w| Linear::new(w, None));

        let per_layer_projection_norm = RmsNorm::new(
            cfg.hidden_size_per_layer_input,
            cfg.rms_norm_eps,
            vb_m.pp("per_layer_projection_norm"),
        )
        .ok();

        let rotary_emb_global = Arc::new(ProportionalRotaryEmbedding::new(
            vb.dtype(),
            cfg.effective_global_head_dim(),
            cfg.rope_theta,
            cfg.effective_partial_rotary_factor(),
            cfg.max_position_embeddings,
            vb_m.device(),
        )?);
        let rotary_emb_local = Arc::new(RotaryEmbedding::new(
            vb.dtype(),
            cfg.head_dim,
            cfg.rope_local_base_freq,
            cfg.max_position_embeddings,
            vb_m.device(),
        )?);

        // Determine KV sharing layout
        // Layers >= (num_hidden_layers - num_kv_shared_layers) are KV-shared
        let first_kv_shared = if cfg.num_kv_shared_layers > 0 {
            cfg.num_hidden_layers - cfg.num_kv_shared_layers
        } else {
            cfg.num_hidden_layers // no sharing
        };

        // Find the last non-shared layer of each type (sliding/global)
        // These are the "donor" layers that store their KV for sharing
        let mut last_non_shared_sliding: Option<usize> = None;
        let mut last_non_shared_global: Option<usize> = None;
        for i in 0..first_kv_shared {
            if cfg.is_sliding(i) {
                last_non_shared_sliding = Some(i);
            } else {
                last_non_shared_global = Some(i);
            }
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_m.pp("layers");
        for layer_idx in 0..cfg.num_hidden_layers {
            let is_kv_shared = layer_idx >= first_kv_shared;
            let kv_shared_layer_index = if is_kv_shared {
                // Find the donor layer of the same type
                if cfg.is_sliding(layer_idx) {
                    last_non_shared_sliding
                } else {
                    last_non_shared_global
                }
            } else {
                None
            };

            // Store KV for sharing if this is the last non-shared layer of its type
            let store_kv_for_sharing = !is_kv_shared
                && ((last_non_shared_sliding == Some(layer_idx))
                    || (last_non_shared_global == Some(layer_idx)));

            let layer = DecoderLayer::new(
                rotary_emb_global.clone(),
                rotary_emb_local.clone(),
                cfg,
                layer_idx,
                is_kv_shared,
                kv_shared_layer_index,
                store_kv_for_sharing,
                vb_l.pp(layer_idx),
            )?;
            layers.push(layer);
        }

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed_tokens.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };

        let shared_kv_states = vec![None; cfg.num_hidden_layers];

        Ok(Self {
            embed_tokens,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_norm,
            layers,
            norm,
            lm_head,
            final_logit_softcapping: cfg.final_logit_softcapping,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            hidden_size: cfg.hidden_size,
            hidden_size_per_layer_input: cfg.hidden_size_per_layer_input,
            num_hidden_layers: cfg.num_hidden_layers,
            sliding_window: cfg.sliding_window,
            shared_kv_states,
        })
    }

    fn create_attention_masks(
        &self,
        batch_size: usize,
        seq_len: usize,
        seqlen_offset: usize,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        if seq_len <= 1 {
            return Ok((None, None));
        }
        let mask = prepare_decoder_attention_mask(
            batch_size,
            seq_len,
            seqlen_offset,
            None,
            self.dtype,
            &self.device,
        )?;
        let sliding_mask = prepare_decoder_attention_mask(
            batch_size,
            seq_len,
            seqlen_offset,
            Some(self.sliding_window),
            self.dtype,
            &self.device,
        )?;
        Ok((Some(mask), Some(sliding_mask)))
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.forward(input_ids)?;
        // E4B scaling: sqrt(hidden_size)
        xs * (self.hidden_size as f64).sqrt()
    }

    /// Compute per-layer inputs from PLE embedding + model projection.
    ///
    /// Returns [batch, seq_len, num_layers, hidden_size_per_layer_input] or None.
    fn compute_per_layer_inputs(
        &self,
        input_ids: &Tensor,
        inputs_embeds: &Tensor,
    ) -> Result<Option<Tensor>> {
        // Per-layer embedding: [B, S] -> [B, S, num_layers * ple_dim]
        let per_layer_emb = if let Some(ref emb) = self.embed_tokens_per_layer {
            let xs = emb.forward(input_ids)?;
            let scaled = (xs * (self.hidden_size_per_layer_input as f64).sqrt())?;
            Some(scaled)
        } else {
            None
        };

        // Model projection: project main embeddings to per-layer space
        let per_layer_proj = if let Some(ref proj) = self.per_layer_model_projection {
            let projected = inputs_embeds.apply(proj)?;
            // Scale by 1/sqrt(hidden_size)
            let projected = (projected * (1.0 / (self.hidden_size as f64).sqrt()))?;
            // Reshape to [B, S, num_layers, ple_dim]
            let (b, s, _) = projected.dims3()?;
            let projected = projected.reshape((
                b,
                s,
                self.num_hidden_layers,
                self.hidden_size_per_layer_input,
            ))?;
            // Apply norm per ple_dim slice
            if let Some(ref norm) = self.per_layer_projection_norm {
                Some(norm.forward(&projected)?)
            } else {
                Some(projected)
            }
        } else {
            None
        };

        // Combine: (projection + embedding) * 1/sqrt(2)
        match (per_layer_proj, per_layer_emb) {
            (Some(proj), Some(emb)) => {
                let (b, s, _) = emb.dims3()?;
                let emb = emb.reshape((
                    b,
                    s,
                    self.num_hidden_layers,
                    self.hidden_size_per_layer_input,
                ))?;
                let combined = (proj + emb)?;
                let scale = 2.0f64.powf(-0.5); // 1/sqrt(2)
                Ok(Some((combined * scale)?))
            }
            (Some(proj), None) => Ok(Some(proj)),
            (None, Some(emb)) => {
                let (b, s, _) = emb.dims3()?;
                Ok(Some(emb.reshape((
                    b,
                    s,
                    self.num_hidden_layers,
                    self.hidden_size_per_layer_input,
                ))?))
            }
            (None, None) => Ok(None),
        }
    }

    pub fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let (b_size, seq_len) = input_ids.dims2()?;
        let xs = self.embed_tokens(input_ids)?;

        // Compute per-layer inputs: [B, S, num_layers, ple_dim]
        let per_layer_inputs = self.compute_per_layer_inputs(input_ids, &xs)?;

        let (attention_mask, sliding_attention_mask) =
            self.create_attention_masks(b_size, seq_len, seqlen_offset)?;

        let mut xs = xs;
        for layer_idx in 0..self.layers.len() {
            // Extract per-layer input for this specific layer: [B, S, ple_dim]
            let per_layer_input = per_layer_inputs
                .as_ref()
                .map(|pli| pli.narrow(2, layer_idx, 1).and_then(|t| t.squeeze(2)));
            let per_layer_input = match per_layer_input {
                Some(Ok(ref t)) => Some(t),
                _ => None,
            };

            xs = self.layers[layer_idx].forward(
                &xs,
                per_layer_input,
                attention_mask.as_ref(),
                sliding_attention_mask.as_ref(),
                seqlen_offset,
                &mut self.shared_kv_states,
            )?;
        }

        let logits = xs
            .narrow(1, seq_len - 1, 1)?
            .apply(&self.norm)?
            .apply(&self.lm_head)?;
        match self.final_logit_softcapping {
            None => Ok(logits),
            Some(sc) => Ok(((logits / sc)?.tanh()? * sc)?),
        }
    }

    /// Forward pass that also captures KV states for benchmarking.
    pub fn forward_capture_kv(
        &mut self,
        input_ids: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let logits = self.forward(input_ids, seqlen_offset)?;
        Ok((logits, None))
    }

    pub fn forward_embeds(
        &mut self,
        input_embeds: &Tensor,
        seqlen_offset: usize,
        b_size: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        let (attention_mask, sliding_attention_mask) =
            self.create_attention_masks(b_size, seq_len, seqlen_offset)?;

        let mut xs = input_embeds.clone();
        for layer_idx in 0..self.layers.len() {
            xs = self.layers[layer_idx].forward(
                &xs,
                None, // no PLE for embeddings-only forward
                attention_mask.as_ref(),
                sliding_attention_mask.as_ref(),
                seqlen_offset,
                &mut self.shared_kv_states,
            )?;
        }

        let logits = xs
            .narrow(1, seq_len - 1, 1)?
            .apply(&self.norm)?
            .apply(&self.lm_head)?;
        match self.final_logit_softcapping {
            None => Ok(logits),
            Some(sc) => Ok(((logits / sc)?.tanh()? * sc)?),
        }
    }

    /// Enable TurboQuant GPU compression on all non-shared attention layers.
    #[cfg(feature = "turboquant")]
    pub fn enable_turboquant_gpu(
        &mut self,
        bits: u32,
        seed: u64,
        lloyd_max_iter: usize,
    ) -> Result<()> {
        let n_layers = self.layers.len();

        // Create per-head-dim TQ instances (different for sliding vs global)
        let mut tq_by_dim: std::collections::HashMap<usize, Arc<GpuTurboQuant>> =
            std::collections::HashMap::new();

        let cache = Arc::new(Mutex::new(GpuCompressedCache::new(n_layers)));

        for layer in self.layers.iter_mut() {
            let attn = &mut layer.self_attn;
            if attn.is_kv_shared {
                continue; // shared layers don't compress their own KV
            }
            let hd = attn.head_dim;
            let tq = tq_by_dim
                .entry(hd)
                .or_insert_with(|| {
                    Arc::new(
                        GpuTurboQuant::new(hd, bits, seed, lloyd_max_iter, &self.device)
                            .expect("Failed to create GpuTurboQuant"),
                    )
                })
                .clone();
            attn.tq = Some(tq);
            attn.tq_cache = Some(cache.clone());
        }
        Ok(())
    }

    pub fn clear_kv_cache(&mut self) {
        // Clear shared KV states
        for s in self.shared_kv_states.iter_mut() {
            *s = None;
        }
        for layer in self.layers.iter_mut() {
            layer.clear_kv_cache();
        }
        #[cfg(feature = "turboquant")]
        {
            for layer in self.layers.iter() {
                if let Some(ref cache) = layer.self_attn.tq_cache {
                    if let Ok(mut c) = cache.lock() {
                        c.clear();
                    }
                    break;
                }
            }
        }
    }
}
