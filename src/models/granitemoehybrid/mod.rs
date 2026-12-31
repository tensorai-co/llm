//! Granite 4.0 from IBM. In the models with an H, most layers are state space models as in
//! Mamba-2.

use super::{ModelKind, granite};
use crate::chat::think;

use crate::weights::Names;
/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("ffn_gate", "shared_mlp.gate_proj"),
    ("ffn_up", "shared_mlp.up_proj"),
    ("ffn_down", "shared_mlp.down_proj"),
    ("ffn_gate_shexp", "shared_mlp.gate_proj"),
    ("ffn_up_shexp", "shared_mlp.up_proj"),
    ("ffn_down_shexp", "shared_mlp.down_proj"),
    ("ffn_gate_exps", "block_sparse_moe.experts.{}.gate_proj"),
    ("ffn_up_exps", "block_sparse_moe.experts.{}.up_proj"),
    ("ffn_down_exps", "block_sparse_moe.experts.{}.down_proj"),
    ("ffn_gate_inp", "block_sparse_moe.router"),
    ("ssm_in", "mamba.in_proj"),
    ("ssm_conv1d", "mamba.conv1d"),
    ("ssm_dt.bias", "mamba.dt_bias"),
    ("ssm_a", "mamba.A_log"),
    ("ssm_d", "mamba.D"),
    ("ssm_norm", "mamba.norm"),
    ("ssm_out", "mamba.out_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "granitemoehybrid",
    compared: &[
        "https://huggingface.co/ibm-granite/granite-4.0-h-350m/tree/3b17b717b8f2f5d305b0a92c1491e239aeda19c8",
        "https://huggingface.co/ibm-granite/granite-4.0-h-1b/tree/d18cca4c121edb87d022116d281ce212c9136f57",
        "https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2",
        "https://huggingface.co/ibm-granite/granite-4.0-1b/tree/6a7381ba1f54d684ff508d991aeb7dc580157103",
        "https://huggingface.co/ibm-granite/granite-4.0-micro/tree/56111ae135df9c53a78c99028e7bc24035a9e979",
        "https://huggingface.co/ibm-granite/granite-4.0-h-tiny/tree/791e0d3d28c86e106c9b6e0b4cecdee0375b6124",
        "https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/tree/9e3273d970f0dfb1425b755c12378d937762a3c2",
        "https://huggingface.co/ibm-granite/granite-4.0-h-micro/tree/d5f01a3ea75f088947be3aae039f4ad52837dfde",
    ],
    build: |settings, weights| granite::build(settings, weights, false),
    gguf: Some(Names {
        arch: &["granite", "granitehybrid"],
        parts: PARTS,
        is_turned: true,
    }),
    pictures: None,
    format: think,
};
