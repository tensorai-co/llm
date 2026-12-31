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
        let mut sizes = Sizes::read(&mut settings)?;
        // The tokens after these are for pictures and sound, and it never writes them.
        if let Some(written) = settings.optional("output_vocab_size")? {
            sizes.unused_rows = sizes.vocabulary.saturating_sub(written);
            sizes.vocabulary = written;
        }
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "xielu")?;
        settings.only("mlp_bias", false)?;
        settings.only("post_norm", false)?;
        settings.only("qk_norm", true)?;
        settings.ignore(&["hidden_dropout"]); // only for training
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                norm: Some(sizes.norm),
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
