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
        // Each value turns together with the one next to it.
        settings.default("rope_interleave", true);
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        let config = Self {
            attention: AttentionConfig {
                bias: settings.optional("attention_bias")?.unwrap_or(false),
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
