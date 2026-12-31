//! Phi-4 and Phi-4 mini from Microsoft.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "phi3",
    compared: &[
        "https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083",
        "https://huggingface.co/microsoft/Phi-4-reasoning/tree/1de18ec97600877ce63dbf60c73b998da99f0195",
    ],
    build,
    gguf: Some(Names {
        arch: &["phi3"],
        parts: &[
            ("attn_qkv", "self_attn.qkv_proj"),
            ("ffn_up", "mlp.gate_up_proj"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let part = |part| format!("{name}.mlp.{part}_proj");
        let (gate_up, down) = (part("gate_up"), part("down"));
        let gated = [&*gate_up, &*down];
        let gated = Gated::open_joined(weights, gated, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
