//! GigaChat 4 from Sber. Most layers use linear attention, and the others compress their keys and
//! values, as in DeepSeek V3.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Common, FeedForward, Mixer, NormNames},
    layers::{Experts, Gated, GatedDelta, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gigachat4",
    compared: &[
        "https://huggingface.co/ai-sage/GigaChat4-37B-A4B/tree/1b4ca599016ae8171b67e288811146219c93eea7",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_self_attn_layernorm"),
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: Some("post_feedforward_layernorm"),
    },
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let (all, sizes) = (&config.all, &config.all.sizes);
    all.ignore_guessing(weights);
    weights.rename(&[(".self_attn.g_proj.", ".self_attn.gate_proj.")]);
    Decoder::build_layers(sizes, weights, |index, layer| {
        let name = format!("{layer}.self_attn");
        let mixer: Box<dyn Mixer> = if config.is_linear[index] {
            Box::new(GatedDelta::open(weights, &name, config.linear.clone())?)
        } else {
            // Only needed for more positions than the model can read here
            weights.ignore_parts(&[&format!("{name}.indexer.")]);
            Box::new(LatentAttention::open(
                weights,
                &name,
                all.attention.clone(),
            )?)
        };
        let name = format!("{layer}.mlp");
        let feed_forward: Box<dyn FeedForward> = if index >= all.first {
            let experts = Experts::open(weights, &name, &all.experts)?;
            Box::new(experts.activation(config.activation))
        } else {
            let gated = Gated::open(weights, &name, sizes.hidden, all.inner)?;
            Box::new(gated.activation(config.activation))
        };
        let parts = (mixer, feed_forward);
        Ok(Box::new(Common::open(
            weights, layer, sizes, &NORMS, parts,
        )?))
    })
}
