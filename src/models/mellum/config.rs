use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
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
        let has_experts = settings.expert_layers(sizes.layers)?;
        let has_experts = has_experts.unwrap_or_else(|| vec![true; sizes.layers]);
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
