use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Rope, Shares},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
    pub experts: ExpertsConfig,
    /// Values between the two layers of the feed-forward part, if it has no experts
    pub inner: usize,
    /// The layers without experts
    pub plain_layers: Vec<usize>,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        // What this type always does
        settings.only("softmax_type", "learnable")?;
        settings.only("router_score_function", "sigmoid")?;
        settings.only("norm_topk_prob", true)?;
        settings.only("decoder_sparse_step", 1)?;
        // `layer_types` says the same.
        settings.ignore(&["use_sliding_window", "no_rope_layer_indices"]);

        let window = settings.size("sliding_window")?;
        let types = settings.layer_types(sizes.layers)?.unwrap_or_else(|| {
            let is_full = |index| index < 2 || index % 4 == 1 || index + 1 == sizes.layers;
            let kind = |index| match is_full(index) {
                true => "full_attention",
                false => "sliding_attention",
            };
            (0..sizes.layers).map(|n| kind(n).to_owned()).collect()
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
                sinks: true,
                ..AttentionConfig::new(&sizes, near.then(|| rope.clone()))
            })
        });
        let plain: Option<_> = settings.optional("mlp_only_layers")?;
        let config = Self {
            attention: attention.collect::<Result<_>>()?,
            experts: ExpertsConfig {
                shares: Shares::Each {
                    is_normalized: true,
                },
                ..ExpertsConfig::read(&mut settings, &sizes)?
            },
            inner: settings.size("intermediate_size")?,
            plain_layers: plain.unwrap_or_else(|| vec![0, 1]),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
