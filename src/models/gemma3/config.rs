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
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.offset = 1.0;
        sizes.factors.embedding = (sizes.hidden as f32).sqrt();
        sizes.factors.limit = settings.optional("final_logit_softcapping")?;
        settings.only("hidden_activation", "gelu_pytorch_tanh")?;
        settings.only("use_bidirectional_attention", false)?;
        settings.no_value("attn_logit_softcapping")?;
        settings.ignore(&["cache_implementation"]);
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let scale: f32 = settings.required("query_pre_attn_scalar")?;
        let change = |attention| AttentionConfig {
            bias,
            output_bias: bias,
            norm: Some(sizes.norm),
            scale: Some(scale.sqrt().recip()),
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
