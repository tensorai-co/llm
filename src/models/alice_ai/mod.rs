//! AliceAI from Yandex: mostly linear attention, where each part of a layer reads a mix of what
//! all earlier blocks of layers have found, and not their sum.

mod config;
mod mix;

use nn::{add, cat};

use self::{config::Config, mix::Mix};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, DeltaAttention, Experts},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "alice_ai",
    compared: &[
        "https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/tree/6feae06f7971c4e3c739c9630f3d22a058030643",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

/// What goes from layer to layer is the embedding and the result of each block, next to each
/// other in one row. The last one still grows.
struct Alice {
    /// The first layer has only the embedding to read.
    before: Option<Mix>,
    mixer: Box<dyn Mixer>,
    between: Mix,
    experts: Experts,
    norms: [AnyNorm; 2],
    /// Whether the result of a block starts here
    starts: bool,
    /// The last layer puts them together.
    end: Option<Mix>,
}

impl Layer for Alice {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let all = x.tensor()?;
        let x = match &self.before {
            Some(mix) => mix.forward(&all)?,
            None => all.clone(),
        };
        let x = self.norms[0].forward(&x)?;
        let y = self.mixer.forward(&x, step.pages, &step.caches[index][0])?;
        let hidden = y.shape()[1];
        let (done, y) = if self.starts {
            (all, y)
        } else {
            let end = all.shape()[1];
            let last = all.slice(1, end - hidden..end)?;
            (all.slice(1, 0..end - hidden)?, add(&last, &y)?)
        };
        let x = self.between.forward(&cat(&[&done, &y], 1)?)?;
        let more = self.experts.forward(&self.norms[1].forward(&x)?)?;
        let all = cat(&[&done, &add(&y, &more)?], 1)?;
        Ok(match &self.end {
            Some(mix) => mix.forward(&all)?,
            None => all,
        }
        .into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.mixer.cache(room)?])
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // A layer that guesses one more token
    weights.ignore_parts(&["mtp."]);
    let sizes = &config.sizes;
    let mix = |name: String| Mix::open(weights, &name, sizes.hidden, sizes.norm.eps);
    Decoder::build_layers(sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = if config.is_linear[index] {
            let name = format!("{name}.linear_attn");
            Box::new(DeltaAttention::open(weights, &name, config.linear)?)
        } else {
            let name = format!("{name}.self_attn");
            Box::new(Attention::open(weights, &name, config.attention.clone())?)
        };
        let norm = |part| weights.norm(&format!("{name}.{part}"), sizes.hidden, sizes.norm);
        let before = (index > 0).then(|| mix(format!("{name}.attn_res")));
        let end = (index + 1 == sizes.layers).then(|| mix("model.attnres_final.res".into()));
        Ok(Box::new(Alice {
            before: before.transpose()?,
            mixer,
            between: mix(format!("{name}.mlp_res"))?,
            experts: Experts::open(weights, &format!("{name}.mlp"), &config.experts)?,
            norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            starts: index.is_multiple_of(config.block),
            end: end.transpose()?,
        }))
    })
}
