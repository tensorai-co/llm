use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, ExpertsConfig, Rope, Shares},
};

/// The settings of Mixtral, and of models that differ only a little from it.
pub(in crate::models) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(settings: &mut Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("scoring_func", "softmax")?;
        let inner = settings.size("intermediate_size")?;
        settings.default("moe_intermediate_size", inner);
        let rope = Rope::read(settings, &sizes, device)?;
        Ok(Self {
            attention: AttentionConfig {
                window: settings.optional("sliding_window")?,
                ..AttentionConfig::new(&sizes, rope)
            },
            experts: ExpertsConfig {
                shares: Shares::Chosen,
                ..ExpertsConfig::read(settings, &sizes)?
            },
            sizes,
        })
    }
}
