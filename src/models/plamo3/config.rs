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
        settings.rename("rope_local_theta", "rope_local_base_freq");
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.offset = 1.0;
        settings.only("linear_type", "normal")?;
        settings.no_value("image_feature_size")?;
        // `sliding_window` and `sliding_window_pattern` say the same.
        settings.ignore(&["interleaved_sliding_window", "window_size"]);
        settings.ignore(&["image_proj_type"]);
        let change = |attention| AttentionConfig {
            norm: Some(sizes.norm),
            ..attention
        };
        let mut attention = AttentionConfig::of_layers(&mut settings, &sizes, device, change)?;
        for layer in &mut attention {
            // Each position also sees itself.
            layer.window = layer.window.map(|window| window + 1);
        }
        let config = Self {
            attention,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
