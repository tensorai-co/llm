use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        let window: Option<usize> = settings.optional("sliding_window")?;
        // The file also says it for each layer.
        settings.ignore(&["sliding_window_pattern"]);
        let types = settings.layer_types(sizes.layers)?;
        let types = types.unwrap_or_else(|| vec!["full_attention".into(); sizes.layers]);
        let attention = types.iter().map(|kind| {
            let near = match kind.as_str() {
                "full_attention" => false,
                "sliding_attention" => true,
                other => return Err(unknown_layer(other)),
            };
            // If some layers see only near positions, the others don't know where each one is.
            let rope = (near || window.is_none()).then(|| rope.clone());
            Ok(AttentionConfig {
                norm: Some(sizes.norm),
                window: window.filter(|_| near),
                ..AttentionConfig::new(&sizes, rope)
            })
        });
        let config = Self {
            attention: attention.collect::<Result<_>>()?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
