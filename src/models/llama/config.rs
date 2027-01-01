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
        // Nanbeige 4.3 33B has these twice, also with the names that NVIDIA's Megatron uses.
        for (name, other) in [
            ("ffn_hidden_size", "intermediate_size"),
            ("kv_channels", "head_dim"),
            ("num_query_groups", "num_key_value_heads"),
            ("rotary_base", "rope_theta"),
            ("seq_length", "max_position_embeddings"),
        ] {
            settings.repeats(name, other)?;
        }
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        // Splits the calculation, which gives the same result.
        settings.ignore(&["pretraining_tp"]);
        // Only for training
        settings.ignore(&["residual_dropout"]);
        settings.only("max_sequence_length", sizes.context)?;
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: settings.optional("attention_out_bias")?.unwrap_or(bias),
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
