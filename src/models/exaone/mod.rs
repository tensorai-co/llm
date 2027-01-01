//! EXAONE Deep from LG. It is a Llama with other names.

use super::{ModelKind, llama};
use crate::{
    Decoder, Result,
    chat::between,
    config::Settings,
    weights::{Names, Weights},
};

/// Settings in the files, and here
const SETTINGS: &[(&str, &str)] = &[
    ("activation_function", "hidden_act"),
    ("layer_norm_epsilon", "rms_norm_eps"),
    ("num_layers", "num_hidden_layers"),
];

/// Weights here, and in the files
const NAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "transformer.wte."),
    ("model.layers.", "transformer.h."),
    ("model.norm.", "transformer.ln_f."),
    (".input_layernorm.", ".ln_1."),
    (".self_attn.o_proj.", ".attn.attention.out_proj."),
    (".self_attn.", ".attn.attention."),
    (".post_attention_layernorm.", ".ln_2."),
    (".mlp.gate_proj.", ".mlp.c_fc_0."),
    (".mlp.up_proj.", ".mlp.c_fc_1."),
    (".mlp.down_proj.", ".mlp.c_proj."),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "exaone",
    compared: &[
        "https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-32B/tree/4e9a4c20b6c3f9093777bfe6a98b2be508abb919",
        "https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B/tree/8a120673fc7309b55be2175a2e61f9a0839e4f61",
        "https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B/tree/69d80cdf4784e2c182854d83e9b2d02494626a3e",
    ],
    build,
    gguf: Some(Names {
        arch: &["exaone"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format: |tokenizer| between(tokenizer, ["<thought>", "</thought>"], false),
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    for (theirs, ours) in SETTINGS {
        settings.rename(theirs, ours);
    }
    // Whether the norms have no weights
    settings.only("ln_no_scale", false)?;
    weights.rename(NAMES);
    llama::build(settings, weights)
}
