use nn::Device;

use crate::{
    Result,
    config::{Norm, Settings, Sizes},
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
        settings.rename("layer_norm_eps", "rms_norm_eps");
        settings.default("tie_word_embeddings", true);
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm = Norm::layer(sizes.norm.eps);
        sizes.factors.scores = settings.required("logit_scale")?;
        settings.only("hidden_act", "silu")?;
        settings.only("position_embedding_type", "rope_gptj")?;
        settings.only("rotary_pct", 1.0)?;
        settings.only("use_embedding_sharing", true)?;
        settings.only("use_gated_activation", true)?;
        settings.only("use_parallel_block", true)?;
        settings.only("use_parallel_embedding", false)?;
        settings.only("use_qk_norm", false)?;
        // `layer_types` says the same.
        settings.ignore(&["layer_switch", "order_of_interleaved_layers"]);
        settings.ignore(&["cache_implementation"]);
        // Each value turns together with the one next to it.
        settings.default("rope_interleave", true);
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let change = |attention: AttentionConfig| AttentionConfig {
            bias,
            output_bias: bias,
            ..attention
        };
        let mut attention = AttentionConfig::of_layers(&mut settings, &sizes, device, change)?;
        // Layers that see all positions do not know where they are.
        for layer in attention.iter_mut().filter(|layer| layer.window.is_none()) {
            layer.rope = None;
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
