//! Configuration for the Gemma 4 E4B (Efficient 4 Billion) model.
//!
//! This variant uses PLE (Per-Layer Embedding), AltUp, and KV sharing
//! to achieve high efficiency at smaller parameter counts.

use candle_nn::Activation;

// ── Text config defaults ────────────────────────────────────────────────────

fn default_attention_bias() -> bool {
    false
}
fn default_head_dim() -> usize {
    256
}
fn default_hidden_activation() -> Activation {
    Activation::GeluPytorchTanh
}
fn default_num_attention_heads() -> usize {
    8
}
fn default_num_key_value_heads() -> usize {
    2
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    1_000_000.
}
fn default_rope_local_base_freq() -> f64 {
    10_000.
}
fn default_vocab_size() -> usize {
    262400
}
fn default_vocab_size_per_layer_input() -> usize {
    262144
}
fn default_hidden_size_per_layer_input() -> usize {
    256
}
fn default_max_position_embeddings() -> usize {
    32768
}
fn default_tie_word_embeddings() -> bool {
    true
}
fn default_sliding_window() -> usize {
    512
}
fn default_sliding_window_pattern() -> usize {
    4
}
fn default_altup_num_inputs() -> usize {
    4
}
fn default_altup_active_idx() -> usize {
    0
}
fn default_altup_coef_clip() -> f64 {
    120.0
}
fn default_altup_correct_scale() -> bool {
    true
}
fn default_laurel_rank() -> usize {
    64
}
fn default_num_kv_shared_layers() -> usize {
    0
}
fn default_use_flash_attn() -> bool {
    false
}

// ── IntermediateSize ────────────────────────────────────────────────────────

/// Intermediate size can be uniform across layers or specified per layer.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(untagged)]
pub enum IntermediateSize {
    Uniform(usize),
    PerLayer(Vec<usize>),
}

impl IntermediateSize {
    pub fn for_layer(&self, layer_idx: usize) -> usize {
        match self {
            IntermediateSize::Uniform(s) => *s,
            IntermediateSize::PerLayer(v) => v[layer_idx],
        }
    }
}

// ── Gemma3nTextConfig ──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Gemma3nTextConfig {
    #[serde(default = "default_attention_bias")]
    pub attention_bias: bool,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_hidden_activation")]
    pub hidden_activation: Activation,
    pub hidden_size: usize,
    pub intermediate_size: IntermediateSize,
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_local_base_freq")]
    pub rope_local_base_freq: f64,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_vocab_size_per_layer_input")]
    pub vocab_size_per_layer_input: usize,
    #[serde(default = "default_hidden_size_per_layer_input")]
    pub hidden_size_per_layer_input: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    pub final_logit_softcapping: Option<f64>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_sliding_window_pattern")]
    pub sliding_window_pattern: usize,
    pub layer_types: Option<Vec<String>>,
    pub global_head_dim: Option<usize>,
    pub num_global_key_value_heads: Option<usize>,
    pub partial_rotary_factor: Option<f64>,
    #[serde(default = "default_altup_num_inputs")]
    pub altup_num_inputs: usize,
    #[serde(default = "default_altup_active_idx")]
    pub altup_active_idx: usize,
    #[serde(default = "default_altup_coef_clip")]
    pub altup_coef_clip: f64,
    #[serde(default = "default_altup_correct_scale")]
    pub altup_correct_scale: bool,
    #[serde(default = "default_laurel_rank")]
    pub laurel_rank: usize,
    #[serde(default = "default_num_kv_shared_layers")]
    pub num_kv_shared_layers: usize,
    pub activation_sparsity_pattern: Option<Vec<f64>>,
    #[serde(default = "default_use_flash_attn")]
    pub use_flash_attn: bool,
}

impl Gemma3nTextConfig {
    /// Returns the layer type for a given layer index.
    /// Falls back to sliding_window_pattern-based heuristic if layer_types is not set.
    pub fn layer_type(&self, layer_idx: usize) -> &str {
        if let Some(ref types) = self.layer_types {
            if let Some(t) = types.get(layer_idx) {
                return t.as_str();
            }
        }
        // Default pattern: every Nth layer is global (full attention)
        if (layer_idx + 1).is_multiple_of(self.sliding_window_pattern) {
            "full_attention"
        } else {
            "sliding_attention"
        }
    }

    /// Returns true if the layer at the given index uses sliding window attention.
    pub fn is_sliding(&self, layer_idx: usize) -> bool {
        self.layer_type(layer_idx) == "sliding_attention"
    }

    /// Returns the activation sparsity for a given layer, if configured.
    pub fn activation_sparsity(&self, layer_idx: usize) -> Option<f64> {
        self.activation_sparsity_pattern
            .as_ref()
            .and_then(|v| v.get(layer_idx).copied())
    }

    /// Effective partial rotary factor (default 0.25 for global layers).
    pub fn effective_partial_rotary_factor(&self) -> f64 {
        self.partial_rotary_factor.unwrap_or(0.25)
    }

    /// Global head dim, defaulting to local head_dim if not set.
    pub fn effective_global_head_dim(&self) -> usize {
        self.global_head_dim.unwrap_or(self.head_dim)
    }

    /// Global KV heads, defaulting to num_key_value_heads if not set.
    pub fn effective_global_kv_heads(&self) -> usize {
        self.num_global_key_value_heads
            .unwrap_or(self.num_key_value_heads)
    }
}

// ── Gemma3nConfig (wrapper) ────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Gemma3nConfig {
    pub text_config: Gemma3nTextConfig,
}
