//! Nemotron from NVIDIA, where most layers are state space models as in Mamba-2.

mod config;
mod experts;

use nn::{Linear, RmsNorm, Tensor, mul, relu};

use self::{
    config::{Config, Kind},
    experts::Experts,
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, StateSpace},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "nemotron_h",
    compared: &[
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/tree/9bee19446c0dfd01f356e10979d225b2a6621944",
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476",
    ],
    build,
    format: think,
};

/// Two layers, with the squares of what is above 0 between them.
struct Plain {
    up: Linear,
    down: Linear,
}

impl Plain {
    fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        Ok(Self {
            up: weights.linear(&format!("{name}.up_proj"), inner, hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
        })
    }
}

impl FeedForward for Plain {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        self.down.forward(&squares(&self.up.forward(x)?)?)
    }
}

fn squares(x: &Tensor) -> nn::Result<Tensor> {
    let x = relu(x)?;
    mul(&x, &x)
}

enum Part {
    Mixer(Box<dyn Mixer>),
    FeedForward(Box<dyn FeedForward>),
}

/// A layer that does only one thing. Other models have two in each.
struct Single {
    norm: RmsNorm,
    part: Part,
}

impl Layer for Single {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = x.normalized(&self.norm)?;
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
    let config = Config::read(settings)?;
    let sizes = &config.sizes;
    weights.rename(&[
        ("model.embed_tokens.", "model.embeddings."),
        ("model.norm.", "model.norm_f."),
    ]);
    // NVIDIA has another name for the whole model than Transformers.
    if weights.has("backbone.norm_f.weight") {
        weights.rename(&[("model.", "backbone.")]);
    }
    // Layers that guess several tokens at once
    weights.ignore_parts(&["mtp."]);
    Decoder::build_layers(sizes, weights, |index, layer| {
        let name = format!("{layer}.mixer");
        let part = match &config.kinds[index] {
            Kind::Attention => {
                let attention = config.attention.clone();
                Part::Mixer(Box::new(Attention::open(weights, &name, attention)?))
            }
            Kind::StateSpace => {
                let config = config.state_space.clone();
                Part::Mixer(Box::new(StateSpace::open(weights, &name, config)?))
            }
            Kind::Plain(inner) => {
                let plain = Plain::open(weights, &name, sizes.hidden, *inner)?;
                Part::FeedForward(Box::new(plain))
            }
            Kind::Experts(experts) => {
                let experts = Experts::open(weights, &name, sizes.hidden, experts)?;
                Part::FeedForward(Box::new(experts))
            }
        };
        Ok(Box::new(Single {
            norm: weights.rms_norm(&format!("{layer}.norm"), sizes.hidden, sizes.norm)?,
            part,
        }))
    })
}
