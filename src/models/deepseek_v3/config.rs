use nn::Device;

use crate::{
    Result,
    config::{Norm, Settings, Sizes},
    layers::{ExpertsConfig, LatentAttentionConfig, Rope, RouterConfig, Shares, Total},
};

/// The settings of DeepSeek V3.
pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: LatentAttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
    /// How many layers come after the others, to guess several tokens at once
    pub guessing: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let turning = settings.size("qk_rope_head_dim")?;
        settings.ignore(&["head_dim", "qk_head_dim"]);
        settings.default("head_dim", turning);
        settings.default("rope_interleave", true);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("num_key_value_heads", sizes.heads)?;
        settings.only("attention_bias", false)?;
        settings.only("hidden_act", "silu")?;
        settings.only("moe_layer_freq", 1)?;
        settings.only("norm_topk_prob", true)?;
        settings.only("scoring_func", "sigmoid")?;
        settings.only("topk_method", "noaux_tc")?;
        // Only for training
        settings.ignore(&["aux_loss_alpha", "ep_size", "pretraining_tp", "seq_aux"]);

        let attention = LatentAttentionConfig {
            hidden: sizes.hidden,
            heads: sizes.heads,
            compressed: settings.size("kv_lora_rank")?,
            compressed_queries: settings.optional("q_lora_rank")?,
            still: settings.size("qk_nope_head_dim")?,
            turning,
            value: settings.size("v_head_dim")?,
            has_gates: false,
            // Not the one from the settings
            norm: Norm {
                eps: 1e-6,
                ..sizes.norm
            },
            rope: Rope::read(&mut settings, &sizes, device)?,
        };
        let groups = [settings.size("n_group")?, settings.size("topk_group")?];
        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("n_shared_experts")?;
        let router = RouterConfig {
            total: Some(Total {
                sum: settings.required("routed_scaling_factor")?,
                eps: 1e-20,
            }),
            prefers_early: false,
            groups: (groups[0] != groups[1]).then_some(groups),
        };
        let experts = ExpertsConfig {
            hidden: sizes.hidden,
            count: settings.size("n_routed_experts")?,
            per_token: settings.size("num_experts_per_tok")?,
            inner,
            shared: Some(shared * inner).filter(|&size| size > 0),
            shares: Shares::Router(router),
        };
        let config = Self {
            attention,
            inner: settings.size("intermediate_size")?,
            first: settings.required("first_k_dense_replace")?,
            experts,
            guessing: settings.optional("num_nextn_predict_layers")?.unwrap_or(0),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
