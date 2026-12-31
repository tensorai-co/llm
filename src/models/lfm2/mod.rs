//! LFM2 and LFM2.5 from Liquid AI. Most layers mix a position only with the few before it.

mod config;
mod convolution;

use self::{
    config::{Config, Kind},
    convolution::Convolution,
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{BEFORE, Common, FeedForward, Mixer, NormNames},
    layers::{Attention, Experts, Gated},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
pub(super) const PARTS: &[(&str, &str)] = &[
    ("shortconv.in_proj", "conv.in_proj"),
    ("shortconv.conv", "conv.conv"),
    ("shortconv.out_proj", "conv.out_proj"),
    ("post_attention_norm", "post_operator_norm"),
    ("post_ffw_norm", "post_ffn_norm"),
    ("attn_gate", "self_attn.g_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "lfm2",
    compared: &[
        "https://huggingface.co/LiquidAI/LFM2.5-2.6B/tree/3048f2902ed66200b45e63a9610e026785fc3607",
        "https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45",
        "https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3",
        "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/tree/b9d816ab510f9a28dca37cb182e9da8b0226e13c",
        "https://huggingface.co/LiquidAI/LFM2-2.6B/tree/36ed799f7024ef169ba92ffe184821835e15cc66",
        "https://huggingface.co/LiquidAI/LFM2-700M/tree/86f49fc9a3800c3a325b7320bde179c318062583",
        "https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e",
        "https://huggingface.co/LiquidAI/LFM2-1.2B/tree/40f3da0d0164913923aee9462c23077868b816a3",
    ],
    build,
    gguf: Some(Names {
        arch: &["lfm2"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// LFM3 normalizes what a part of a layer gets, and what it gives.
const BOTH: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_operator_norm"),
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: Some("post_ffn_norm"),
    },
];

/// Builds the models with experts and LFM3, too.
pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[
        ("model.norm.", "model.embedding_norm."),
        (".input_layernorm.", ".operator_norm."),
        (".post_attention_layernorm.", ".ffn_norm."),
        (".q_norm.", ".q_layernorm."),
        (".k_norm.", ".k_layernorm."),
        (".o_proj.", ".out_proj."),
        (".mlp.", ".feed_forward."),
        (".gate_proj.", ".w1."),
        (".down_proj.", ".w2."),
        (".up_proj.", ".w3."),
        (".gate.e_score_correction_bias", ".expert_bias"),
        // Last, because the other `gate_proj` has another name by now
        (".g_proj.", ".gate_proj."),
    ]);
    let hidden = config.sizes.hidden;
    let norms = if config.norm_both { &BOTH } else { &BEFORE };
    Decoder::build_layers(&config.sizes, weights, |index, layer| {
        let mixer: Box<dyn Mixer> = match &config.kinds[index] {
            Kind::Attention(attention) => {
                let name = format!("{layer}.self_attn");
                Box::new(Attention::open(weights, &name, *attention.clone())?)
            }
            Kind::Convolution => {
                let name = format!("{layer}.conv");
                Box::new(Convolution::open(weights, &name, hidden, config.window)?)
            }
        };
        let name = format!("{layer}.mlp");
        let feed_forward: Box<dyn FeedForward> = match &config.experts {
            Some((first, experts)) if index >= *first => {
                Box::new(Experts::open(weights, &name, experts)?)
            }
            _ => Box::new(Gated::open(weights, &name, hidden, config.inner)?),
        };
        let parts = (mixer, feed_forward);
        let layer = Common::open(weights, layer, &config.sizes, norms, parts)?;
        Ok(Box::new(layer))
    })
}
