use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Rope, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
    /// For each layer, whether it has experts
    pub has_experts: Vec<bool>,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        // Each value turns together with the one next to it.
        settings.default("rope_interleave", true);
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("use_bias", false)?;
        // For training, and for layers that guess several tokens at once
        settings.ignore(&["num_nextn_predict_layers", "router_aux_loss_coef"]);
        settings.ignore(&["output_router_logits"]);

        let every = settings.size("moe_layer_interval")?;
        let first = settings.required("moe_layer_start_index")?;
        // -1 stands for the last layer.
        let last: i64 = settings.required("moe_layer_end_index")?;
        let last = usize::try_from(last).unwrap_or(sizes.layers);
        let has_experts =
            |index: usize| (index + 1).is_multiple_of(every) && (first..=last).contains(&index);
        let inner = settings.size("moe_intermediate_size")?;
        let shared: usize = settings.required("moe_num_shared_experts")?;
        let config = Self {
            attention: AttentionConfig::new(&sizes, rope),
            inner: settings.size("intermediate_size")?,
            has_experts: (0..sizes.layers).map(has_experts).collect(),
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("moe_num_experts")?,
                per_token: settings.size("moe_k")?,
                inner,
                shared: Some(shared * inner).filter(|&size| size > 0),
                shares: Shares::Router(RouterConfig {
                    together: true,
                    total: Some(Total {
                        sum: 1.0,
                        eps: settings.required("moe_norm_min")?,
                    }),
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
