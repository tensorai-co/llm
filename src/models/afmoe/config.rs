use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Gates, Rope, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// The first layer with experts
    pub first: usize,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        if settings.optional("mup_enabled")?.unwrap_or(false) {
            sizes.factors.embedding = (sizes.hidden as f32).sqrt();
        }
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("score_func", "sigmoid")?;
        settings.only("route_norm", true)?;
        // All experts are in one group.
        for name in [
            "n_group",
            "topk_group",
            "num_expert_groups",
            "num_limited_groups",
        ] {
            settings.only(name, 1)?;
        }
        // How the experts are run, and how they were trained
        settings.ignore(&["load_balance_coeff", "use_grouped_mm"]);

        // Only layers with a window know where each position is.
        let near = AttentionConfig {
            norm: Some(sizes.norm),
            gates: Some(Gates::Values),
            window: Some(settings.size("sliding_window")?),
            ..AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?)
        };
        let full = AttentionConfig {
            rope: None,
            window: None,
            ..near.clone()
        };
        // It says the same as the next one.
        settings.ignore(&["global_attn_every_n_layers"]);
        let types = settings.layer_types(sizes.layers)?;
        let types = types.ok_or_else(|| Error::Config("`layer_types` is missing".into()))?;
        let attention = types.iter().map(|kind| match kind.as_str() {
            "sliding_attention" => Ok(near.clone()),
            "full_attention" => Ok(full.clone()),
            other => Err(unknown_layer(other)),
        });
        let attention = attention.collect::<Result<_>>()?;

        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("num_shared_experts")?;
        let router = RouterConfig {
            total: Some(Total {
                sum: settings.required("route_scale")?,
                eps: 1e-20,
            }),
            together: false,
            prefers_early: false,
            groups: None,
        };
        let config = Self {
            attention,
            inner: settings.size("intermediate_size")?,
            first: settings.required("num_dense_layers")?,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("num_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(router),
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
