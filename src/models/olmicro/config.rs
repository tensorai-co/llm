use serde_json::Value;

use crate::{
    Result,
    config::{Norm, Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, GatedDeltaConfig, Gates, Inputs},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub gated_delta: GatedDeltaConfig,
    /// Of each layer: whether it has attention
    pub has_attention: Vec<bool>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// For the norm after the embedding
    pub eps: f32,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.factors.embedding = settings.required("embed_scale")?;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("use_attention_gate", true)?;
        settings.only("use_head_qk_norm", true)?;
        // Most layers follow the order of the text, so attention does without.
        if let Some(mut rope) = settings.group("rope_parameters")? {
            rope.only("rope_theta", Value::Null)?;
            rope.only("rope_type", "default")?;
            rope.finish()?;
        }
        settings.ignore(&[
            // How the weights were chosen before training
            "linear_a_log_max",
            "linear_a_log_min",
            "linear_dt_init_floor",
            "linear_dt_max",
            "linear_dt_min",
        ]);
        let can_turn = settings.optional("linear_allow_neg_eigval")?;
        let types = settings.layer_types(sizes.layers)?.unwrap_or_default();
        let kinds = types.iter().map(|kind| match kind.as_str() {
            "full_attention" => Ok(true),
            "linear_attention" => Ok(false),
            other => Err(unknown_layer(other)),
        });
        let config = Self {
            attention: AttentionConfig {
                norm: Some(sizes.norm),
                gates: Some(Gates::Values),
                ..AttentionConfig::new(&sizes, None)
            },
            gated_delta: GatedDeltaConfig {
                norm: Norm {
                    eps: 1e-5, // not the one from the settings
                    ..sizes.norm
                },
                fastest: if can_turn.unwrap_or(false) { 2.0 } else { 1.0 },
                sigmoid: None,
                ..GatedDeltaConfig::read(&mut settings, &sizes, Inputs::Single)?
            },
            has_attention: kinds.collect::<Result<_>>()?,
            inner: settings.size("intermediate_size")?,
            eps: settings.required("embedding_norm_eps")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
