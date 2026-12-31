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
    /// Whether what each part gives is normalized, too
    pub norm_after: bool,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        let factors = &mut sizes.factors;
        for (name, factor) in [
            ("embedding_multiplier", &mut factors.embedding),
            ("residual_multiplier", &mut factors.residual),
            // Granite divides by it.
            ("logits_scaling", &mut factors.scores),
        ] {
            *factor = settings.optional(name)?.unwrap_or(1.0);
        }
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                scale: settings.optional("attention_multiplier")?,
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            norm_after: settings.optional("use_post_norm")?.unwrap_or(true),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
