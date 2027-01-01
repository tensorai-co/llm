use nn::Device;

use crate::{
    Result,
    config::{Norm, Settings, Sizes},
    layers::{LatentAttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: LatentAttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let turning = settings.size("qk_rope_head_dim")?;
        settings.ignore(&["head_dim", "qk_head_dim"]);
        settings.default("head_dim", turning);
        settings.default("rope_interleave", true);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("num_key_value_heads", sizes.heads)?;
        settings.only("attention_bias", false)?;
        settings.only("mlp_bias", false)?;
        settings.only("hidden_act", "silu")?;
        // How the weights were chosen before training
        settings.ignore(&["embedding_initializer_range"]);
        let config = Self {
            attention: LatentAttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                compressed: settings.size("kv_lora_rank")?,
                compressed_queries: settings.optional("q_lora_rank")?,
                still: settings.size("qk_nope_head_dim")?,
                turning,
                value: settings.size("v_head_dim")?,
                apart: false,
                factors: [1.0; 2],
                gates: None,
                // Not the one from the settings
                norm: Norm {
                    eps: 1e-6,
                    ..sizes.norm
                },
                rope: Some(Rope::read(&mut settings, &sizes, device)?),
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
