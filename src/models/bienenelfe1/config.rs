use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Rope, RouterConfig, Shares},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("norm_topk_prob", false)?;
        // `layer_types` says the same.
        settings.ignore(&["use_sliding_window"]);
        // The scores have the type of the model, as in Transformers.
        settings.ignore(&["head_dtype"]);
        let window = settings.size("sliding_window")?;
        let types = settings.layer_types(sizes.layers)?.unwrap_or_else(|| {
            let kind = |number: usize| match number.is_multiple_of(5) {
                true => "full_attention",
                false => "sliding_attention",
            };
            (1..=sizes.layers).map(|n| kind(n).to_owned()).collect()
        });
        let attention = types.iter().map(|kind| {
            let near = match kind.as_str() {
                "full_attention" => false,
                "sliding_attention" => true,
                other => return Err(unknown_layer(other)),
            };
            // The layers that see all positions don't know where each one is.
            Ok(AttentionConfig {
                norm: Some(sizes.norm),
                window: near.then_some(window),
                ..AttentionConfig::new(&sizes, near.then(|| rope.clone()))
            })
        });
        let config = Self {
            attention: attention.collect::<Result<_>>()?,
            experts: ExpertsConfig {
                shares: Shares::Router(RouterConfig {
                    total: None,
                    together: false,
                    prefers_early: true,
                    groups: None,
                }),
                ..ExpertsConfig::read(&mut settings, &sizes)?
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
