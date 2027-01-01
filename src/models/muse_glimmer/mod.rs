//! Muse Glimmer from Meta, which can also read pictures.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::{CallHeader, Headers, Part, messages},
    config::Settings,
    decoder::{Common, NormNames},
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

/// Each part of a layer has a norm before and one after it.
const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_attention_layernorm"),
    },
    NormNames {
        before: Some("pre_feedforward_layernorm"),
        after: Some("post_feedforward_layernorm"),
    },
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "muse_glimmer",
    compared: &[
        "https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1b461a261934254dc8f8a1cdce71687c72498b50",
        "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    ],
    build,
    gguf: Some(Names {
        arch: &["muse-glimmer"],
        parts: &[
            ("attn_gate", "self_attn.g_proj"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"),
        ],
        is_turned: true,
    }),
    pictures: None,
    format: |tokenizer| messages(tokenizer, &HEADERS),
};

/// Each message says who it is for. Those for the model itself are its reasoning.
const HEADERS: Headers = Headers {
    start: "<|start|>",
    opens: &["<|message|>"],
    end: "<|eom|>",
    reasoning: "<|start|>assistant to=self<|message|>",
    text: "<|start|>assistant to=user<|message|>",
    calls: CallHeader::Own(|name| {
        let header = format!("<|start|>assistant to={name}<|message|>");
        let call = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
        [
            header + &call,
            "</atem:invoke>\n</atem:function_calls>".into(),
        ]
    }),
    part: |header| match header {
        _ if header.contains("to=self") => Part::Reasoning,
        _ => Part::Text,
    },
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // For pictures
    weights.ignore_parts(&["model.vision_"]);
    if weights.is_gguf() {
        // These have a fixed number in place of a weight.
        for index in 0..config.sizes.layers {
            weights.ignore(&format!("model.layers.{index}.self_attn.q_norm.weight"));
            weights.ignore(&format!("model.layers.{index}.self_attn.k_norm.weight"));
        }
    }
    weights.rename(&[(".self_attn.g_proj.", ".self_attn.gate_proj.")]);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let parts = (Box::new(attention) as _, Box::new(gated) as _);
        let norms = [config.before, config.after, config.after];
        let layer = Common::open_with(weights, name, sizes, &NORMS, norms, parts)?;
        Ok(Box::new(layer))
    })
}
