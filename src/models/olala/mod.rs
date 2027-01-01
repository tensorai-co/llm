//! Olala from OVHai LLM. Most layers are state space models as in Mamba-3, and no layer changes
//! the length of a row.

mod attention;
mod config;
mod states;

use std::f32::consts::{FRAC_PI_4, TAU};

use nn::{DType, Linear, Tensor, add, affine, clamp, div, mul, rms_norm, sub, sum};

use self::{
    attention::Differential,
    config::{Config, ExpertsConfig, Kind},
    states::StateSpace,
};
use super::{ModelKind, nemotron_h::Experts};
use crate::{
    Decoder, Result,
    chat::{CallHeader, Headers, Part, messages},
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Room, Step, Sum},
    layers::{Between, Plain, Router, TwoLayers, cos_sin},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olala",
    compared: &[
        "https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/tree/8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7",
    ],
    build,
    gguf: None,
    pictures: None,
    format: |tokenizer| messages(tokenizer, &HEADERS),
};

/// It always writes its reasoning first, and calls last.
const HEADERS: Headers = Headers {
    start: "<|channel_start|>",
    opens: &["<|content|>"],
    end: "<|channel_end|>",
    reasoning: "<|channel_start|>analysis<|content|>",
    text: "<|channel_start|>final<|content|>",
    calls: CallHeader::Same("<|channel_start|>tools<|content|>"),
    part: |header| match header {
        _ if header.starts_with("analysis") => Part::Reasoning,
        _ => Part::Text,
    },
};

/// Turns a row towards what a part of a layer gives, and keeps its length.
struct Turn {
    /// From how far the part wants to go to the angle
    scale: f32,
    bias: f32,
}

/// Each row with a length of 1, and the length it had, as `[rows, 1]`
fn unit(x: &Tensor) -> nn::Result<(Tensor, Tensor)> {
    let (rows, size) = (x.shape()[0], x.shape()[1] as f32);
    let unit = affine(&rms_norm(x, None, 1e-20)?, size.sqrt().recip(), 0.0)?;
    let length = sum(&mul(x, &unit)?, 1)?.reshape([rows, 1])?;
    Ok((unit, length))
}

impl Turn {
    /// `number` counts the layers from 1. Later ones turn less.
    fn open(weights: &Weights, name: &str, number: usize) -> Result<Self> {
        weights.ignore(&format!("{name}.prosres_scalar"));
        let read = |part: &str| -> Result<f32> {
            let value = weights.tensor_as(&format!("{name}.{part}"), &[], DType::F32)?;
            Ok(value.to_vec::<f32>()?[0] / number as f32)
        };
        Ok(Self {
            scale: read("scale")?,
            bias: read("bias")?,
        })
    }

    /// Both are `F32`.
    fn forward(&self, x: &Tensor, y: &Tensor) -> nn::Result<Tensor> {
        let rows = x.shape()[0];
        let sums = |y: &Tensor| sum(&mul(x, y)?, 1)?.reshape([rows, 1]);
        // What `y` has in the direction of `x` would only change the length.
        let along = div(&sums(y)?, &sums(x)?)?;
        let (to, far) = unit(&sub(y, &mul(x, &along)?)?)?;
        let (from, length) = unit(x)?;
        let far = clamp(&div(&far, &length)?, 0.0, FRAC_PI_4)?;
        let angle = affine(&far, self.scale, self.bias)?;
        let angle = clamp(&angle, f32::NEG_INFINITY, FRAC_PI_4)?;
        let [cos, sin] = cos_sin(&affine(&angle, 1.0 / TAU, 0.0)?)?;
        mul(&add(&mul(&from, &cos)?, &mul(&to, &sin)?)?, &length)
    }
}

enum First {
    States(Box<StateSpace>),
    Attention(Box<Differential>),
}

struct Olala {
    first: First,
    output: Linear,
    experts: Experts,
    /// After each part
    turns: [Turn; 2],
    /// The layers between keep all digits.
    is_last: bool,
    dtype: DType,
}

impl Layer for Olala {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut x = x.tensor()?.cast(DType::F32)?;
        if index == 0 {
            x = unit(&x)?.0;
        }
        let rounded = x.cast(self.dtype)?;
        let caches = &step.caches[index];
        let y = match &self.first {
            First::States(states) => states.forward(&rounded, step, caches)?,
            First::Attention(attention) => attention.forward(&rounded, step, caches)?,
        };
        let y = self.output.forward(&y)?.cast(DType::F32)?;
        let x = self.turns[0].forward(&x, &y)?;
        let y = self.experts.forward(&x.cast(self.dtype)?)?;
        let x = self.turns[1].forward(&x, &y.cast(DType::F32)?)?;
        let x = if self.is_last { x.cast(self.dtype)? } else { x };
        Ok(x.into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        match &self.first {
            First::States(states) => states.cache(room),
            First::Attention(attention) => attention.cache(room),
        }
    }
}

fn experts(weights: &Weights, name: &str, config: &ExpertsConfig) -> Result<Experts> {
    let ExpertsConfig {
        hidden,
        count,
        per_token,
        narrow,
        inner,
        shared,
        router,
    } = *config;
    let name = |part: &str| format!("{name}.{part}");
    let layer = |part, out, r#in| weights.linear(&name(part), out, r#in, false);
    let stack = |part, shape| weights.whole_stack(&name(part), shape);
    Ok(Experts::new(
        Router::open(weights, &name("gate"), [count, hidden], per_token, router)?,
        TwoLayers {
            first: stack("experts.experts", [count, inner, narrow])?,
            second: stack("experts.output_experts", [count, narrow, inner])?,
            biases: None,
        },
        Some([
            layer("down_proj", narrow, hidden)?,
            layer("up_proj", hidden, narrow)?,
        ]),
        Plain::new(
            layer("shared_experts.fc_1", shared, hidden)?,
            layer("shared_experts.fc_2", hidden, shared)?,
            Between::Squares,
        ),
    ))
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    weights.rename(&[
        ("model.embed_tokens.", "model.embedding."),
        (".mlp.gate.weight", ".mlp.moe_gate.weight"),
        (".mlp.gate.e_score_correction_bias", ".mlp.expert_bias"),
    ]);
    Decoder::build_layers(&config.sizes, weights, |index, name| {
        let part = |part: &str| format!("{name}.{part}");
        let hidden = config.sizes.hidden;
        let (first, wide) = match config.kinds[index] {
            Kind::StateSpace => {
                let states = StateSpace::open(weights, &part("mixer"), config.states)?;
                let wide = config.states.heads * config.states.size;
                (First::States(states.into()), wide)
            }
            Kind::Attention => {
                let attention = config.attention;
                let wide = (attention.heads - attention.noise) * attention.size;
                let attention = Differential::open(weights, name, attention)?;
                (First::Attention(attention.into()), wide)
            }
        };
        let turn = |name| Turn::open(weights, &part(name), index + 1);
        Ok(Box::new(Olala {
            first,
            output: weights.linear(&part("mixer_proj"), hidden, wide, false)?,
            experts: experts(weights, &part("mlp"), &config.experts)?,
            turns: [turn("geodesic_mixer")?, turn("geodesic_mlp")?],
            is_last: index + 1 == config.sizes.layers,
            dtype: weights.dtype(),
        }))
    })
}
