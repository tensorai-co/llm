use nn::Device;

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, Gates, Rope},
};

pub(super) struct Config {
    /// With the last norm
    pub sizes: Sizes,
    /// The norms before each part of a layer, and after it
    pub before: Norm,
    pub after: Norm,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.even_rows = true;
        sizes.factors.scores = settings.required("output_multiplier")?;
        sizes.factors.limit = Some(settings.required("final_logit_softcapping")?);
        settings.only("hidden_activation", "silu")?;
        settings.only("attention_bias", false)?;
        // The files have the difference to 1.
        let centered = |eps| Norm {
            offset: 1.0,
            ..Norm::rms(eps)
        };
        let scale: f32 = settings.required("qk_scale_factor")?;
        let near = AttentionConfig {
            norm: Some(Norm {
                is_plain: true,
                ..sizes.norm
            }),
            scale: Some(scale / (sizes.head_dim as f32).sqrt()),
            gates: Some(Gates::Values),
            window: Some(settings.size("sliding_window")?),
            ..AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?)
        };
        // These do not know where each position is.
        let full = AttentionConfig {
            rope: None,
            window: None,
            ..near.clone()
        };
        let types = settings.layer_types(sizes.layers)?;
        let types = types.ok_or_else(|| Error::Config("`layer_types` is missing".into()))?;
        // The same again: 0 for those that do not turn, and for the others the usual number
        let turns: Option<Vec<f64>> = settings.optional("layer_rope_theta")?;
        let agrees = |turns: &Vec<f64>| {
            let same = |(kind, &turn): (&String, &f64)| (kind == "full_attention") == (turn == 0.0);
            turns.len() == types.len() && types.iter().zip(turns).all(same)
        };
        if turns.is_some_and(|turns| !agrees(&turns)) {
            let message = "`layer_rope_theta` does not fit `layer_types`";
            return Err(Error::Config(message.into()));
        }
        let attention = types.iter().map(|kind| match kind.as_str() {
            "sliding_attention" => Ok(near.clone()),
            "full_attention" => Ok(full.clone()),
            other => Err(unknown_layer(other)),
        });
        let config = Self {
            attention: attention.collect::<Result<_>>()?,
            before: centered(sizes.norm.eps),
            after: centered(settings.required("post_norm_eps")?),
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
