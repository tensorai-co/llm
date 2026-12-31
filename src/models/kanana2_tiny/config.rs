use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::AttentionConfig,
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.default("tie_word_embeddings", true);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let change = |attention| AttentionConfig {
            bias,
            output_bias: bias,
            norm: Some(sizes.norm),
            ..attention
        };
        let config = Self {
            attention: AttentionConfig::of_layers(&mut settings, &sizes, device, change)?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
