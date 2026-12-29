use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// How many of the last positions each layer sees, if not all of them
    pub windows: Vec<Option<usize>>,
    /// How many experts there are
    pub experts: usize,
    pub experts_per_token: usize,
    /// Values between the two layers of an expert
    pub inner: usize,
    /// Sharpens the gate of the experts
    pub alpha: f32,
    /// The largest value inside the experts
    pub limit: f32,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        // Other names for settings that are also there
        settings.ignore(&["experts_per_token", "initial_context_length"]);
        let missing = |name| move || Error::Config(format!("`{name}` is missing"));

        let window = settings.size("sliding_window")?;
        let types = settings.layer_types(sizes.layers)?;
        let windows = types.ok_or_else(missing("layer_types"))?.into_iter();
        let windows = windows.map(|kind| match kind.as_str() {
            "sliding_attention" => Ok(Some(window)),
            "full_attention" => Ok(None),
            other => Err(unknown_layer(other)),
        });

        let quantization = settings.group("quantization_config")?;
        let mut quantization = quantization.ok_or_else(missing("quantization_config"))?;
        quantization.only("quant_method", "mxfp4")?;
        quantization.ignore(&["modules_to_not_convert"]);
        quantization.finish()?;

        let bias = settings.optional("attention_bias")?.unwrap_or(true);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                sinks: true,
                ..AttentionConfig::new(&sizes, rope)
            },
            windows: windows.collect::<Result<_>>()?,
            experts: settings.size("num_local_experts")?,
            experts_per_token: settings.size("num_experts_per_tok")?,
            inner: settings.size("intermediate_size")?,
            alpha: settings.optional("swiglu_alpha")?.unwrap_or(1.702),
            limit: settings.optional("swiglu_limit")?.unwrap_or(7.0),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
