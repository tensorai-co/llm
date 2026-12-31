use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Which layers have experts
    pub has_experts: Vec<bool>,
    pub experts: ExpertsConfig,
    /// Values between the two layers of the feed-forward part, without experts
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.ignore_parts("mtp_");
        settings.ignore(&["num_mtp_layers"]);

        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let change = |attention| AttentionConfig {
            bias,
            output_bias: bias,
            norm: Some(sizes.norm),
            ..attention
        };
        let attention = AttentionConfig::of_layers(&mut settings, &sizes, device, change)?;
        let types: Option<Vec<String>> = settings.optional("mlp_layer_types")?;
        let has_experts = match types {
            None => vec![true; sizes.layers],
            Some(types) => {
                let kinds = types.iter().map(|kind| match kind.as_str() {
                    "sparse" => Ok(true),
                    "dense" => Ok(false),
                    other => Err(unknown_layer(other)),
                });
                kinds.collect::<Result<_>>()?
            }
        };
        if has_experts.len() != sizes.layers {
            let message = "`mlp_layer_types` has another number of layers";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            attention,
            has_experts,
            experts: ExpertsConfig::read(&mut settings, &sizes)?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
