use nn::Device;
use serde_json::Value;

use super::Factors;
use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope, StateSpaceConfig},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub state_space: StateSpaceConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub factors: Factors,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.factors.embedding = settings.required("embedding_multiplier")?;
        sizes.factors.scores = settings.required("lm_head_multiplier")?;
        settings.only("hidden_act", "silu")?;
        for name in ["mlp_bias", "projectors_bias", "mamba_norm_before_gate"] {
            settings.only(name, false)?;
        }
        // Every layer has attention.
        settings.only("attn_layer_indices", Value::Null)?;
        settings.only("sliding_window", Value::Null)?;
        settings.ignore(&[
            "num_logits_to_keep",
            // The sizes of the layers say the same.
            "expansion_factor",
            "mamba_use_mlp",
            "mlp_expansion_factor",
            // Only for training
            "time_step_floor",
            "time_step_max",
            "time_step_min",
            "time_step_rank",
        ]);

        let [gate, feed_forward] = settings.required("mlp_multipliers")?;
        let factors = Factors {
            attention_in: settings.required("attention_in_multiplier")?,
            attention: settings.required("attention_out_multiplier")?,
            state_space: settings.required("ssm_out_multiplier")?,
            gate,
            feed_forward,
        };
        // The inputs can be multiplied after the first layer, too.
        let all: f32 = settings.required("ssm_in_multiplier")?;
        let parts: [f32; 5] = settings.required("ssm_multipliers")?;
        let is_normalized: bool = settings.required("mamba_rms_norm")?;
        let state_space = StateSpaceConfig::read(&mut settings, &sizes)?;
        let state_space = StateSpaceConfig {
            norm_groups: is_normalized.then_some(state_space.groups),
            factors: Some(parts.map(|part| part * all)),
            ..state_space
        };

        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let rope = Rope::read(&mut settings, &sizes, device)?;
        // Larger keys give larger products.
        let keys: f32 = settings.required("key_multiplier")?;
        let attention = AttentionConfig {
            bias,
            output_bias: bias,
            scale: Some(keys / (sizes.head_dim as f32).sqrt()),
            ..AttentionConfig::new(&sizes, rope)
        };
        let inner = settings.size("intermediate_size")?;
        settings.finish()?;
        Ok(Self {
            sizes,
            attention,
            state_space,
            inner,
            factors,
        })
    }

    /// For GGUF files, which have the weights already multiplied.
    pub fn without_factors(mut self) -> Self {
        let factors = &mut self.sizes.factors;
        // One weight cannot have both factors.
        factors.scores = if self.sizes.tied {
            factors.scores / factors.embedding
        } else {
            1.0
        };
        factors.embedding = 1.0;
        self.attention.scale = None;
        self.state_space.factors = None;
        self.factors = Factors {
            attention_in: 1.0,
            attention: 1.0,
            state_space: 1.0,
            gate: 1.0,
            feed_forward: 1.0,
        };
        self
    }
}
