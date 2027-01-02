use nn::Device;

use super::attention::AttentionConfig;
use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{ExpertsConfig, Rope, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The layers without experts
    pub plain_layers: Vec<usize>,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let turning = settings.size("qk_rope_dim")?;
        let still = settings.size("qk_nope_dim")?;
        settings.only("head_dim", turning + still)?;
        settings.default("head_dim", turning + still);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        // A norm before and after each part of a layer
        settings.only("sandwich_norm", true)?;
        settings.only("param_sink_with_value", true)?;
        settings.only("router_enable_expert_bias", true)?;
        settings.only("norm_topk_prob", true)?;
        // Another layer, which only guesses several tokens at once
        settings.ignore(&["num_mtp_layers", "output_router_logits"]);

        let base: f64 = settings.required("rope_theta")?;
        let shared = settings.size("shared_expert_intermediate_size")?;
        let config = Self {
            attention: AttentionConfig {
                hidden: sizes.hidden,
                heads: sizes.heads,
                key_heads: sizes.key_heads,
                head_dim: sizes.head_dim,
                value: settings.size("v_channels")?,
                start: settings.size("param_sink_number")?,
                norm: sizes.norm,
                rope: Rope::of_neighbors(turning, base, device)?,
            },
            inner: settings.size("intermediate_size")?,
            plain_layers: settings.optional("mlp_only_layers")?.unwrap_or_default(),
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner: settings.size("moe_intermediate_size")?,
                shared: Some(shared),
                shares: Shares::Router(RouterConfig {
                    total: Some(Total {
                        sum: settings.required("routed_scaling_factor")?,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: None,
                }),
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
