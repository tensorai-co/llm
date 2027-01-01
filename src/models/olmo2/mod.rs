//! OLMo 2 from Ai2, and what all of its models have in common.

mod config;

use self::config::{Config, Kind};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AFTER, BEFORE, Common, FeedForward, Mixer},
    layers::{Attention, Experts, Gated, GatedDelta},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
pub(super) const PARTS: &[(&str, &str)] = &[
    ("post_attention_norm", "post_attention_layernorm"),
    ("post_ffw_norm", "post_feedforward_layernorm"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olmo2",
    compared: &[
        "https://huggingface.co/allenai/OLMo-2-0325-32B-Instruct/tree/6be039a1d9a088cf7f1b835cf1f570d0eac956f8",
        "https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e",
    ],
    build,
    gguf: Some(Names {
        arch: &["olmo2"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// Builds any model of Ai2.
pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    weights.rename(&[
        (".linear_attn.out_proj.", ".linear_attn.o_proj."),
        (".linear_attn.norm.", ".linear_attn.o_norm."),
    ]);
    Decoder::build_layers(sizes, weights, |index, layer| {
        let mixer: Box<dyn Mixer> = match &config.kinds[index] {
            Kind::Attention(attention) => {
                let name = format!("{layer}.self_attn");
                Box::new(Attention::open(weights, &name, *attention.clone())?)
            }
            Kind::GatedDelta(gated_delta) => {
                let name = format!("{layer}.linear_attn");
                Box::new(GatedDelta::open(weights, &name, gated_delta.clone())?)
            }
        };
        let name = format!("{layer}.mlp");
        let feed_forward: Box<dyn FeedForward> = match &config.experts {
            Some(experts) => Box::new(Experts::open(weights, &name, experts)?),
            None => Box::new(Gated::open(weights, &name, sizes.hidden, config.inner)?),
        };
        // Only layers that normalize what their parts give have this weight.
        let is_after = weights.has(&format!("{layer}.post_feedforward_layernorm.weight"));
        let norms = if is_after { &AFTER } else { &BEFORE };
        let parts = (mixer, feed_forward);
        Ok(Box::new(Common::open(weights, layer, sizes, norms, parts)?))
    })
}
