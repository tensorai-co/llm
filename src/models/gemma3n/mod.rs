//! Gemma 3n from Google. Between its layers, there are several streams, and most of a layer
//! only works on the first one.

mod config;
mod gated;
mod streams;

use nn::{Linear, RmsNorm, Tensor, add, affine};

use self::{
    config::Config,
    gated::SparseGated,
    streams::{Streams, Turns},
};
use super::{
    ModelKind,
    gemma4::{AddExtra, Attention, PerLayer},
};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Room, Step, Sum},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gemma3n",
    compared: &[
        "https://huggingface.co/unsloth/gemma-3n-E2B-it/tree/c4291af6285b4f90d88bdf6f9a634a8d2f262cc8",
        "https://huggingface.co/unsloth/gemma-3n-E4B-it/tree/45e9fb1dd0e34db5ff9db1f43a49ac5d8e8b8778",
    ],
    build,
    gguf: Some(Names {
        arch: &["gemma3n"],
        parts: &[
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("inp_gate", "per_layer_input_gate"),
            ("proj", "per_layer_projection"),
            ("post_norm", "post_per_layer_input_norm"),
            ("altup_correct_coef", "altup.correction_coefs"),
            ("altup_correct_scale.weight", "altup.correct_output_scale"),
            ("altup_predict_coef", "altup.prediction_coefs"),
            ("altup_router", "altup.modality_router"),
            ("altup_router_norm", "altup.router_norm"),
            ("laurel_l", "laurel.linear_left"),
            ("laurel_r", "laurel.linear_right"),
            ("laurel_post_norm", "laurel.post_laurel_norm"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// Two small layers next to attention
struct Side {
    first: Linear,
    second: Linear,
    norm: RmsNorm,
}

impl Side {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let y = self.second.forward(&self.first.forward(x)?)?;
        add(x, &self.norm.forward(&y)?)
    }
}

struct Gemma {
    /// Only in the first layer: makes the streams
    start: Option<Turns>,
    streams: Streams,
    attention: Attention,
    side: Side,
    /// Before and after attention
    attention_norms: [RmsNorm; 2],
    gated: Box<dyn FeedForward>,
    /// The same for the feed-forward part
    gated_norms: [RmsNorm; 2],
    extra: AddExtra,
    /// Only in the last layer: puts the streams together
    end: Option<Turns>,
}

impl Gemma {
    fn open(weights: &Weights, layer: &str, index: usize, config: &Config) -> Result<Self> {
        let (sizes, rank) = (&config.sizes, config.rank);
        let hidden = sizes.hidden;
        let name = |part: &str| format!("{layer}.{part}");
        let norm = |part| weights.rms_norm(&name(part), hidden, sizes.norm);
        let turns = |name| Turns::open(weights, name, config.streams, hidden);
        let (attention, source) = config.attention(index);
        let (inner, zeros) = (config.inner[index], config.zeros[index]);
        Ok(Self {
            start: (index == 0)
                .then(|| turns("model.altup_projections"))
                .transpose()?,
            streams: Streams::open(weights, &name("altup"), config.streams, sizes)?,
            attention: Attention::open(
                weights,
                &name("self_attn"),
                (attention, sizes),
                (index, source),
            )?,
            side: Side {
                first: weights.linear(&name("laurel.linear_left"), rank, hidden, false)?,
                second: weights.linear(&name("laurel.linear_right"), hidden, rank, false)?,
                norm: norm("laurel.post_laurel_norm")?,
            },
            attention_norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            gated: SparseGated::open(weights, &name("mlp"), [hidden, inner], zeros)?,
            gated_norms: [
                norm("pre_feedforward_layernorm")?,
                norm("post_feedforward_layernorm")?,
            ],
            extra: AddExtra::open(weights, layer, sizes, config.extra)?,
            end: (index + 1 == sizes.layers)
                .then(|| turns("model.altup_unembed_projections"))
                .transpose()?,
        })
    }
}

impl Layer for Gemma {
    /// Between the layers, there is a row for each stream of each token.
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut all = x.tensor()?;
        if let Some(start) = &self.start {
            all = start.split(&all)?;
        }
        let all = self.streams.mix(&all)?;
        let x = streams::first(&all)?;

        let [before, after] = &self.attention_norms;
        let y = before.forward(&x)?;
        let side = self.side.forward(&y)?;
        let y = after.forward(&self.attention.forward(&y, step)?)?;
        let x = affine(&add(&add(&x, &y)?, &side)?, 0.5_f32.sqrt(), 0.0)?;

        let [before, after] = &self.gated_norms;
        let y = self.gated.forward(&before.forward(&x)?)?;
        let x = add(&x, &after.forward(&y)?)?;

        let all = self.streams.correct(&all, &x, |first| match step.extra {
            Some(extra) => self.extra.of_layer(first, index, extra),
            None => Err(nn::Error::Shape(
                "the part for each layer is missing".into(),
            )),
        })?;
        match &self.end {
            Some(end) => Ok(end.join(&all)?.into()),
            None => Ok(all.into()),
        }
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        self.attention.cache(room)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // For pictures and sound
    for name in ["audio_tower", "vision_tower", "embed_audio", "embed_vision"] {
        weights.ignore_parts(&[&format!("model.{name}.")]);
    }
    let decoder = Decoder::build_layers(&config.sizes, weights, |index, name| {
        Ok(Box::new(Gemma::open(weights, name, index, &config)?))
    })?;
    Ok(decoder.with_extra(PerLayer::open(weights, &config.sizes, config.extra)?))
}
