//! Command A and Tiny Aya from Cohere. Most layers see only a part of the earlier positions.

mod config;

use nn::add;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "cohere2",
    compared: &[
        "https://huggingface.co/1-800-LLMs/tiny-aya-global/tree/6ca951521be5148dec4e679f7cab4aca5362c523",
    ],
    build,
    gguf: Some(Names {
        arch: &["cohere2"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// Both parts of this layer get the same.
struct Cohere {
    norm: AnyNorm,
    attention: Attention,
    gated: Gated,
}

impl Layer for Cohere {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = self.norm.sum(x)?;
        let cache = &step.caches[index][0];
        let seen = self.attention.forward(&y, step.pages, cache)?;
        Ok(Sum::new(x, add(&seen, &self.gated.forward(&y)?)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.attention.cache(room)?])
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let mlp = format!("{name}.mlp");
        Ok(Box::new(Cohere {
            norm: weights.norm(&format!("{name}.input_layernorm"), sizes.hidden, sizes.norm)?,
            attention: Attention::open(weights, &format!("{name}.self_attn"), attention)?,
            gated: Gated::open(weights, &mlp, sizes.hidden, config.inner)?,
        }))
    })
}
