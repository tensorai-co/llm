//! Phi-4 mini flash from Microsoft. Its second half remembers nothing on its own, and reads what
//! the two layers in the middle have left.

mod attention;
mod config;

use nn::{Linear, swiglu};

use self::{attention::Differential, config::Config};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Gated, StateSpaceEach},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "phi4flash",
    compared: &[
        "https://huggingface.co/microsoft/Phi-4-mini-flash-reasoning/tree/1dff8163d28ec880ca2411c474ddc0a927792810",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

enum First {
    States(StateSpaceEach),
    /// The same, and what the states give is for later layers, too.
    Leaves(StateSpaceEach),
    /// Two layers with a gate for what the last one left
    Gate([Linear; 2]),
    Attention(Differential),
    /// With the number of the layer that has the keys and values
    Shared(Differential, usize),
}

struct Flash {
    first: First,
    second: Gated,
    norms: [AnyNorm; 2],
}

impl Layer for Flash {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = self.norms[0].sum(x)?;
        let cache = |index: usize| &step.caches[index][0];
        let y = match &self.first {
            First::States(states) => states.forward(&y, step.pages, cache(index))?,
            First::Leaves(states) => {
                let (gate, values) = states.values(&y, step.pages, cache(index))?;
                let y = states.finish(&gate, &values)?;
                step.left.replace(Some(values));
                y
            }
            First::Gate([input, output]) => {
                let gate = input.forward(&y)?;
                match &*step.left.borrow() {
                    Some(values) => output.forward(&swiglu(&gate, values)?)?,
                    None => unreachable!("a layer before this one has left its values"),
                }
            }
            First::Attention(attention) => attention.forward(&y, step.pages, cache(index))?,
            First::Shared(attention, from) => attention.forward(&y, step.pages, cache(*from))?,
        };
        let (x, y) = self.norms[1].sum(Sum::new(x, y))?;
        Ok(Sum::new(x, self.second.forward(&y)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        match &self.first {
            First::States(states) | First::Leaves(states) => Ok(vec![states.cache(room)?]),
            First::Attention(attention) => Ok(vec![attention.cache(room)?]),
            First::Gate(_) | First::Shared(..) => Ok(Vec::new()),
        }
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings)?;
    weights.rename(&[("model.norm.", "model.final_layernorm.")]);
    let middle = config.sizes.layers / 2;
    config.sizes.together = Some(middle + 1..config.sizes.layers);
    let sizes = &config.sizes;
    let hidden = sizes.hidden;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attn = format!("{name}.attn");
        let states = || StateSpaceEach::open(weights, &attn, config.states.clone());
        let attention =
            |window, has_keys| Differential::open(weights, &attn, sizes, index, window, has_keys);
        let first = match (index % 2 == 0, index) {
            (true, _) if index < middle => First::States(states()?),
            (true, _) if index == middle => First::Leaves(states()?),
            (true, _) => {
                let inner = config.states.heads;
                First::Gate([
                    weights.linear(&format!("{attn}.in_proj"), inner, hidden, false)?,
                    weights.linear(&format!("{attn}.out_proj"), hidden, inner, false)?,
                ])
            }
            (false, _) if index < middle => First::Attention(attention(config.window, true)?),
            (false, _) if index == middle + 1 => First::Attention(attention(None, true)?),
            (false, _) => First::Shared(attention(None, false)?, middle + 1),
        };
        let norm = |part| weights.norm(&format!("{name}.{part}"), hidden, sizes.norm);
        let mlp = ["fc1", "fc2"].map(|part| format!("{name}.mlp.{part}"));
        Ok(Box::new(Flash {
            first,
            second: Gated::open_joined(weights, [&mlp[0], &mlp[1]], hidden, config.inner)?,
            norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
        }))
    })
}
