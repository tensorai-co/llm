use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{
        AttentionConfig, ExpertsConfig, Gates, Rope, RouterConfig, Shares, Total,
        ValueExpertsConfig,
    },
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub experts: Option<ExpertLayers>,
}

/// The layers with experts, which are all but a few
pub(super) struct ExpertLayers {
    /// Those without
    without: Vec<usize>,
    every: usize,
    pub config: ExpertsConfig,
    /// The same for the values of attention
    pub values: Option<ValueExpertsConfig>,
}

impl ExpertLayers {
    fn read(settings: &mut Settings, sizes: &Sizes) -> Result<Option<Self>> {
        let count = settings.optional("num_experts")?.unwrap_or(0);
        if count == 0 {
            // All of these are about experts, too.
            settings.ignore_parts("moe_");
            settings.ignore_parts("mova_");
            settings.ignore_parts("router_");
            settings.ignore(&["decoder_sparse_step", "mlp_only_layers", "norm_topk_prob"]);
            settings.ignore(&["num_experts_per_tok", "num_shared_experts"]);
            return Ok(None);
        }
        settings.only("norm_topk_prob", true)?;
        settings.only("moe_gate_bias", true)?;
        settings.only("router_score_func", "sigmoid")?;
        // Only for training
        settings.ignore(&["router_aux_loss_coef"]);
        let router = RouterConfig {
            together: false,
            total: Some(Total {
                sum: settings.required("router_scaling_factor")?,
                eps: 0.0,
            }),
            prefers_early: false,
            groups: None,
        };
        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("num_shared_experts")?;
        let per_token = settings.optional("mova_num_experts_per_tok")?;
        let values = match settings.optional("mova_num_experts")? {
            None | Some(0) => None,
            Some(count) => Some(ValueExpertsConfig {
                count,
                per_token: per_token.unwrap_or(1),
                router,
            }),
        };
        Ok(Some(Self {
            without: settings.optional("mlp_only_layers")?.unwrap_or_default(),
            every: settings.size("decoder_sparse_step")?,
            config: ExpertsConfig {
                hidden: sizes.hidden,
                count,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(router),
            },
            values,
        }))
    }

    pub fn has(&self, index: usize) -> bool {
        !self.without.contains(&index) && (index + 1).is_multiple_of(self.every)
    }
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
        settings.no_sliding_window(sizes.layers)?;
        let experts = ExpertLayers::read(&mut settings, &sizes)?;
        // The group about positions says it, too.
        settings.ignore(&["original_max_position_embeddings"]);
        // What every settings file of Transformers can have
        settings.ignore(&["chunk_size_feed_forward", "id2label", "label2id"]);
        settings.ignore(&["is_encoder_decoder", "return_dict"]);
        settings.ignore_parts("output_");
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let gates: Option<String> = settings.optional("attention_gate_func")?;
        if let Some(kind) = gates.as_deref().filter(|&kind| kind != "softplus") {
            let message = format!("`attention_gate_func` is `{kind}`, which is not supported");
            return Err(Error::Config(message));
        }
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                gates: gates.is_some().then_some(Gates::Values),
                // So that a gate of 0 keeps everything
                open_gates: gates.is_some().then_some(std::f32::consts::LN_2),
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            experts,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
