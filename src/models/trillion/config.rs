use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Each layer with a number that this divides does not turn with the positions.
    pub every: usize,
    /// What those layers have instead
    pub sharper: Option<Rope>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        // Trillion Labs' own code makes masks with a window, but never gives one a size.
        settings.only("sliding_window", serde_json::Value::Null)?;
        // Splits the calculation, which gives the same result.
        settings.ignore(&["pretraining_tp"]);
        let step: f32 = settings.required("floor_scale")?;
        let scale: f32 = settings.required("attn_scale")?;
        let factor =
            |position: usize| (((position as f32 + 1.0) / step).floor() + 1.0).ln() * scale + 1.0;
        let is_sharper: bool = settings.required("attn_temperature_tuning")?;
        let sharper = is_sharper.then(|| Rope::only_sharper(sizes.context, factor, device));
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                ..AttentionConfig::new(&sizes, rope)
            },
            every: settings.size("global_attention_freq")?,
            sharper: sharper.transpose()?,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
