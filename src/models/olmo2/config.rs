use nn::Device;
use serde_json::Value;

use crate::{
    Result,
    config::{Norm, Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, GatedDeltaConfig, Inputs, Rope},
};

/// How a layer looks at other positions.
pub(super) enum Kind {
    Attention(Box<AttentionConfig>),
    GatedDelta(GatedDeltaConfig),
}

/// The settings of all models of Ai2.
pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub experts: Option<ExpertsConfig>,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "silu")?;
        settings.only("clip_qkv", Value::Null)?;

        let inner = settings.size("intermediate_size")?;
        let experts = if settings.has("num_experts") {
            settings.default("moe_intermediate_size", inner);
            Some(ExpertsConfig::read(&mut settings, &sizes)?)
        } else {
            None
        };
        let kinds = kinds(&mut settings, &sizes, device)?;
        settings.finish()?;
        Ok(Self {
            sizes,
            kinds,
            inner,
            experts,
        })
    }
}

fn kinds(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<Vec<Kind>> {
    let bias = settings.optional("attention_bias")?.unwrap_or(false);
    let attention = |rope: Option<Rope>, window| {
        Kind::Attention(Box::new(AttentionConfig {
            bias,
            output_bias: bias,
            norm: Some(sizes.norm),
            joint_norm: true,
            window,
            ..AttentionConfig::new(sizes, rope)
        }))
    };
    let Some(types) = settings.layer_types(sizes.layers)? else {
        let rope = Rope::read(settings, sizes, device)?;
        let layers = 0..sizes.layers;
        return Ok(layers
            .map(|_| attention(Some(rope.clone()), None))
            .collect());
    };

    if settings.has("linear_num_key_heads") {
        let can_turn = settings.optional("linear_allow_neg_eigval")?;
        let gated_delta = GatedDeltaConfig {
            norm: Norm {
                eps: 1e-5,
                ..sizes.norm
            },
            fastest: if can_turn.unwrap_or(false) { 2.0 } else { 1.0 },
            sigmoid: None,
            ..GatedDeltaConfig::read(settings, sizes, Inputs::Single)?
        };
        // Such layers follow the order of the text, so attention does without.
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
        let kinds = types.iter().map(|kind| match kind.as_str() {
            "linear_attention" => Ok(Kind::GatedDelta(gated_delta.clone())),
            "full_attention" => Ok(attention(None, None)),
            other => Err(unknown_layer(other)),
        });
        return kinds.collect();
    }

    let window = settings.size("sliding_window")?;
    let [full, near] = Rope::read_both(settings, sizes, device)?;
    let kinds = types.iter().map(|kind| match kind.as_str() {
        "sliding_attention" => Ok(attention(Some(near.clone()), Some(window))),
        "full_attention" => Ok(attention(Some(full.clone()), None)),
        other => Err(unknown_layer(other)),
    });
    kinds.collect()
}
