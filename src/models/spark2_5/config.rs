use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Gates},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Of each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "gelu")?;
        settings.only("mlp_bias", false)?;
        settings.only("attention_bias", false)?;
        settings.only("gate_attn_act_mode", "sigmoid")?;
        let has_gates = settings.optional("headwise_attn_output_gate")?;
        let gates = has_gates.unwrap_or(false).then_some(Gates::Heads);
        let change = |attention| AttentionConfig { gates, ..attention };
        let config = Self {
            attention: AttentionConfig::of_layers(&mut settings, &sizes, device, change)?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
