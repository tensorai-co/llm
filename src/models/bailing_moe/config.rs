use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Rope, RouterConfig, Shares, Total},
};

/// The settings of Ling 1 and 2. Only the newer ones have a `score_function`.
pub(in crate::models) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.even_head = settings.optional("norm_head")?.unwrap_or(false);
        settings.only("norm_softmax", false)?;
        settings.only("hidden_act", "silu")?;
        settings.only("use_rmsnorm", true)?;
        settings.only("norm_topk_prob", true)?;
        settings.only("num_nextn_predict_layers", 0)?;
        // There is no `sliding_window` for it.
        settings.ignore(&["max_window_layers"]);
        // The scores are always in this type.
        settings.ignore(&["router_dtype"]);
        // Only for training
        settings.ignore(&["embedding_dropout", "output_dropout", "pretraining_tp"]);
        settings.ignore(&["mtp_loss_scaling_factor"]);

        let is_normalized = settings.optional("use_qk_norm")?.unwrap_or(false);
        let attention = AttentionConfig {
            bias: settings.optional("use_qkv_bias")?.unwrap_or(false),
            output_bias: settings.optional("use_bias")?.unwrap_or(false),
            norm: is_normalized.then_some(sizes.norm),
            ..AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?)
        };
        let inner = settings.size("moe_intermediate_size")?;
        let shared = settings.optional("num_shared_experts")?.unwrap_or(0);
        // For each of them, or for all together
        if !settings.is_size("moe_shared_expert_intermediate_size", shared * inner) {
            settings.only("moe_shared_expert_intermediate_size", inner)?;
        }
        let shares = if settings.has("score_function") {
            settings.only("score_function", "sigmoid")?;
            settings.only("moe_router_enable_expert_bias", true)?;
            let groups = [settings.size("n_group")?, settings.size("topk_group")?];
            Shares::Router(RouterConfig {
                total: Some(Total {
                    sum: settings.required("routed_scaling_factor")?,
                    eps: 1e-20,
                }),
                together: false,
                prefers_early: false,
                groups: (groups[0] != groups[1]).then_some(groups),
            })
        } else {
            Shares::Chosen
        };
        let config = Self {
            attention,
            inner: settings.size("intermediate_size")?,
            first: settings.optional("first_k_dense_replace")?.unwrap_or(0),
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares,
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
