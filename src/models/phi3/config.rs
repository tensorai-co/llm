use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        for name in ["attention_bias", "lm_head_bias", "mlp_bias"] {
            settings.only(name, false)?;
        }
        settings.ignore(&[
            "full_attn_mod",
            "interpolate_factor",
            // Without `longrope`, this changes nothing.
            "original_max_position_embeddings",
        ]);
        let window: Option<usize> = settings.optional("sliding_window")?;
        let config = Self {
            attention: AttentionConfig {
                window: window.filter(|&window| window < sizes.context),
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
