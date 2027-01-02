//! openPangu R from Huawei, with experts. Each layer has learned keys and values that come before
//! every text.

mod attention;
mod config;

use nn::Tensor;

use self::{attention::Attention, config::Config};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between,
    config::Settings,
    decoder::{Common, NormNames},
    layers::Experts,
    weights::Weights,
};

/// Weights here, and in the files
const NAMES: &[(&str, &str)] = &[(".gate.e_score_correction_bias", ".e_score_correction_bias")];

const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_attention_layernorm"),
    },
    NormNames {
        before: Some("pre_mlp_layernorm"),
        after: Some("post_mlp_layernorm"),
    },
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "PanguProMoE",
    compared: &[
        "https://huggingface.co/openpangu/openPangu-R-72B-2512/tree/852816e897213c9f55c5715cd9bf75d0d0791560",
    ],
    build,
    gguf: None,
    pictures: None,
    format: |tokenizer| between(tokenizer, ["[unused16]", "[unused17]"], false),
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(NAMES);
    let sizes = &config.sizes;
    // For guessing several tokens at once
    weights.ignore_parts(&[&format!("model.layers.{}.", sizes.layers)]);
    let decoder = Decoder::build_layers(sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let has_experts = !config.plain_layers.contains(&index);
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &mlp, has_experts, config.inner, experts)?;
        let parts = (Box::new(attention) as _, feed_forward);
        Ok(Box::new(Common::open(weights, name, sizes, &NORMS, parts)?))
    })?;
    // The layers never use what these rows turn into.
    let start = [config.attention.start, sizes.hidden];
    let start = Tensor::zeros(start, weights.dtype(), weights.device())?;
    decoder.with_start(&start, sizes.tied)
}
