use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Which layers know where each position is
    pub has_rope: Vec<bool>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        settings.no_sliding_window(sizes.layers)?;
        // Splits the calculation, which gives the same result.
        settings.ignore(&["pretraining_tp"]);
        // Some layers do without. In the list, they have a 0.
        let every = settings
            .optional("no_rope_layer_interval")?
            .unwrap_or(4_usize);
        let has_rope: Option<Vec<u8>> = settings.optional("no_rope_layers")?;
        let has_rope = match has_rope {
            Some(list) if list.len() == sizes.layers => list.iter().map(|&has| has == 1).collect(),
            Some(list) => {
                let (found, wanted) = (list.len(), sizes.layers);
                let message = format!("`no_rope_layers` has {found} layers instead of {wanted}");
                return Err(Error::Config(message));
            }
            None => (1..=sizes.layers).map(|layer| layer % every != 0).collect(),
        };
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                ..AttentionConfig::new(&sizes, rope)
            },
            has_rope,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
