use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(in crate::models) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        // What OpenBMB's code does without these settings
        settings.default("rope_theta", 10_000.0);
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        sizes.factors.embedding = settings.required("scale_emb")?;
        let depth: f32 = settings.required("scale_depth")?;
        sizes.factors.residual = depth / (sizes.layers as f32).sqrt();
        let base: f32 = settings.required("dim_model_base")?;
        sizes.factors.scores = base / sizes.hidden as f32;
        // Only for the start of training
        settings.ignore(&["mup_denominator"]);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
