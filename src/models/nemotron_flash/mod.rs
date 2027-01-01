//! Nemotron Flash from NVIDIA. It has three ways to look at other positions, and learned vectors
//! before each text.

mod config;
mod delta;

use nn::{DType, mul, sum};

use self::{
    config::{Config, Kind},
    delta::Delta,
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Gated, StateSpace},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "nemotron_flash",
    compared: &[
        "https://huggingface.co/nvidia/Nemotron-Flash-3B/tree/e623d13feba1ae694de3ac4ba6224800fb19a56f",
        "https://huggingface.co/nvidia/Nemotron-Flash-1B/tree/da87f707f678b5936e67fdcfe598f76ebcc5fdbc",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

enum Part {
    Mixer(Box<dyn Mixer>),
    FeedForward(Box<Gated>),
}

/// A layer with a single part
struct Flash {
    norm: AnyNorm,
    part: Part,
}

impl Layer for Flash {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = self.norm.sum(x)?;
        let y = match &self.part {
            Part::Mixer(mixer) => mixer.forward(&y, step.pages, &step.caches[index][0])?,
            Part::FeedForward(part) => part.forward(&y)?,
        };
        Ok(Sum::new(x, y))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        match &self.part {
            Part::Mixer(mixer) => Ok(vec![mixer.cache(room)?]),
            Part::FeedForward(_) => Ok(Vec::new()),
        }
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[("model.norm.", "model.final_layernorm.")]);
    let sizes = &config.sizes;
    let hidden = sizes.hidden;
    let decoder = Decoder::build_layers(sizes, weights, |index, name| {
        let kind = config.kinds[index];
        let part: Box<dyn Mixer> = match kind {
            Kind::Attention => {
                let attention = config.attention.clone();
                Box::new(Attention::open(
                    weights,
                    &format!("{name}.self_attn"),
                    attention,
                )?)
            }
            Kind::Delta => Box::new(Delta::open(
                weights,
                &format!("{name}.gla"),
                hidden,
                sizes.heads,
            )?),
            Kind::StateSpace => {
                let states = config.states.clone();
                Box::new(StateSpace::open(weights, &format!("{name}.mamba"), states)?)
            }
            Kind::FeedForward => {
                let gated = Gated::open(weights, &format!("{name}.ffn"), hidden, config.inner)?;
                let norm = format!("{name}.pre_ffn_layernorm");
                return Ok(Box::new(Flash {
                    norm: weights.norm(&norm, hidden, sizes.norm)?,
                    part: Part::FeedForward(gated.into()),
                }));
            }
        };
        Ok(Box::new(Flash {
            norm: weights.norm(&format!("{name}.input_layernorm"), hidden, sizes.norm)?,
            part: Part::Mixer(part),
        }))
    })?;
    // Scores do not depend on how long each row of the head is.
    let head = if sizes.tied {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let table = weights.tensor_as(head, &[sizes.vocabulary, hidden], DType::F32)?;
    let lengths = sum(&mul(&table, &table)?, 1)?.to_vec::<f32>()?;
    let factors: Vec<_> = lengths.iter().map(|length| length.sqrt().recip()).collect();
    let decoder = decoder.with_score_factors(&factors)?;
    if config.start == 0 {
        return Ok(decoder);
    }
    let start = weights.tensor("model.memory_tokens", &[config.start, hidden])?;
    decoder.with_start(&start, sizes.tied)
}
