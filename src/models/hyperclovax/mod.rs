//! HyperCLOVA X Think from NAVER.

mod chat;
mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    config::Settings,
    decoder::{BEFORE, Common, NormNames},
    layers::{Attention, Gated},
    weights::Weights,
};

/// The names of the norms, if there is one before and one after each part
const BOTH: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_norm1"),
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: Some("post_norm2"),
    },
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "hyperclovax",
    compared: &[
        "https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B/tree/9b74e35d4c7e4ffec489f4171273caca8948a2b9",
    ],
    build,
    gguf: None,
    pictures: None,
    format: chat::open,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    let norms = if config.norm_after { &BOTH } else { &BEFORE };
    Decoder::build_layers(sizes, weights, |_, name| {
        // It follows from the settings.
        weights.ignore(&format!("{name}.self_attn.rotary_emb.inv_freq"));
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let parts = (Box::new(attention) as _, Box::new(gated) as _);
        Ok(Box::new(Common::open(weights, name, sizes, norms, parts)?))
    })
}
