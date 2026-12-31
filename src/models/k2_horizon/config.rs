use nn::Device;

use crate::{
    Error, Result,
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
        sizes.norm.groups = settings.size("layernorm_num_groups")?;
        if !sizes.hidden.is_multiple_of(sizes.norm.groups) {
            let message = "`layernorm_num_groups` does not fit `hidden_size`";
            return Err(Error::Config(message.into()));
        }
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("rope_head_dim", sizes.head_dim)?;
        settings.only("query_key_norm", false)?;
        settings.only("num_experts", 0)?;
        settings.no_sliding_window(sizes.layers)?;
        settings.no_value("attention_gate_func")?;
        // All of these are about experts, which these models do not have.
        settings.ignore_parts("moe_");
        settings.ignore_parts("mova_");
        settings.ignore_parts("router_");
        settings.ignore(&["decoder_sparse_step", "mlp_only_layers", "norm_topk_prob"]);
        settings.ignore(&["num_experts_per_tok", "num_shared_experts"]);
        // The group about positions says it, too.
        settings.ignore(&["original_max_position_embeddings"]);
        // What every settings file of Transformers can have
        settings.ignore(&["chunk_size_feed_forward", "id2label", "label2id"]);
        settings.ignore(&["is_encoder_decoder", "return_dict"]);
        settings.ignore_parts("output_");
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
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
