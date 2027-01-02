//! Bienenelfe 1.1 from Aleph Alpha. Every fifth layer looks at the whole text, but each token sees
//! only the earlier ones that an index finds.

mod attention;
mod config;
mod index;

use self::{
    attention::Indexed,
    config::{Config, Look},
};
use super::{ModelKind, bienenelfe1};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Experts},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "kolibri1_1",
    compared: &[
        "https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1/tree/240734afff498ddbb37064bd4f37e98cde4dd2bf",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

enum Mixing {
    Near(Box<Attention>),
    Indexed(Box<Indexed>),
}

struct Bienenelfe {
    mixing: Mixing,
    feed_forward: Box<dyn FeedForward>,
    /// Before and after each of the two
    norms: [[AnyNorm; 2]; 2],
}

impl Layer for Bienenelfe {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let [mixing, feed_forward] = &self.norms;
        let (x, y) = mixing[0].sum(x)?;
        let y = match &self.mixing {
            Mixing::Near(layer) => layer.forward(&y, step.pages, &step.caches[index][0])?,
            Mixing::Indexed(layer) => layer.forward(&y, step)?,
        };
        let (x, y) = feed_forward[0].sum(Sum::new(x, mixing[1].forward(&y)?))?;
        let y = self.feed_forward.forward(&y)?;
        Ok(Sum::new(x, feed_forward[1].forward(&y)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        match &self.mixing {
            Mixing::Near(layer) => Ok(vec![layer.cache(room)?]),
            Mixing::Indexed(layer) => layer.cache(room),
        }
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(bienenelfe1::NAMES);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let mixing = match config.looks[index] {
            Look::Near => {
                let layer = Attention::open(weights, &attention, config.near.clone())?;
                Mixing::Near(Box::new(layer))
            }
            look @ Look::Indexed { .. } => {
                let layer = Indexed::open(weights, &attention, sizes, (index, look), config.index)?;
                Mixing::Indexed(Box::new(layer))
            }
        };
        let (plain_layers, inner) = &config.plain;
        let mlp = format!("{name}.mlp");
        let has_experts = !plain_layers.contains(&index);
        let norms = bienenelfe1::NORMS.map(|names| {
            let norm = |part: Option<&str>| {
                let part = part.expect("all parts have both norms");
                weights.norm(&format!("{name}.{part}"), sizes.hidden, sizes.norm)
            };
            Ok([norm(names.before)?, norm(names.after)?])
        });
        let [first, second]: [Result<_>; 2] = norms;
        Ok(Box::new(Bienenelfe {
            mixing,
            feed_forward: Experts::open_some(weights, &mlp, has_experts, *inner, &config.experts)?,
            norms: [first?, second?],
        }))
    })
}
