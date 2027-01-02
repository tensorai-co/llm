//! Nemotron from NVIDIA, where most layers are state space models as in Mamba-2.

mod config;
mod experts;

use nn::RmsNorm;

use self::config::{Config, Kind};
pub(super) use self::experts::Experts;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Between, Plain, StateSpace},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_norm", "norm"),
    ("attn_q", "mixer.q_proj"),
    ("attn_k", "mixer.k_proj"),
    ("attn_v", "mixer.v_proj"),
    ("attn_output", "mixer.o_proj"),
    ("ffn_up", "mixer.up_proj"),
    ("ffn_down", "mixer.down_proj"),
    ("ffn_up_exps", "mixer.experts.{}.up_proj"),
    ("ffn_down_exps", "mixer.experts.{}.down_proj"),
    ("ffn_up_shexp", "mixer.shared_experts.up_proj"),
    ("ffn_down_shexp", "mixer.shared_experts.down_proj"),
    ("ffn_gate_inp", "mixer.gate"),
    ("exp_probs_b.bias", "mixer.gate.e_score_correction_bias"),
    ("ssm_in", "mixer.in_proj"),
    ("ssm_conv1d", "mixer.conv1d"),
    ("ssm_dt.bias", "mixer.dt_bias"),
    ("ssm_a", "mixer.A_log"),
    ("ssm_d", "mixer.D"),
    ("ssm_norm", "mixer.norm"),
    ("ssm_out", "mixer.out_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "nemotron_h",
    compared: &[
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/tree/9bee19446c0dfd01f356e10979d225b2a6621944",
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476",
    ],
    build,
    gguf: Some(Names {
        arch: &["nemotron_h", "nemotron_h_moe"],
        parts: PARTS,
        is_turned: true,
    }),
    pictures: None,
    format: think,
};

pub(super) enum Part {
    Mixer(Box<dyn Mixer>),
    FeedForward(Box<dyn FeedForward>),
}

/// A layer that does only one thing. Other models have two in each.
pub(super) struct Single {
    pub norm: RmsNorm,
    pub part: Part,
}

impl Layer for Single {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = x.normalized(&self.norm)?;
        let y = match &self.part {
            Part::Mixer(mixer) => mixer.forward(&y, step.pages, &step.caches[index][0])?,
            Part::FeedForward(part) => part.forward(&y)?,
        };
        Ok(Sum::new(x, y))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        match &self.part {
            Part::Mixer(mixer) => Ok(vec![mixer.cache(room)?]),
            Part::FeedForward(_) => Ok(Vec::new()),
        }
    }
}

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    let sizes = &config.sizes;
    weights.rename(&[
        ("model.embed_tokens.", "model.embeddings."),
        ("model.norm.", "model.norm_f."),
    ]);
    // NVIDIA has another name for the whole model than Transformers.
    if weights.has("backbone.norm_f.weight") {
        weights.rename(&[("model.", "backbone.")]);
    }
    // Layers that guess several tokens at once
    weights.ignore_parts(&["mtp."]);
    Decoder::build_layers(sizes, weights, |index, layer| {
        let name = format!("{layer}.mixer");
        let part = match &config.kinds[index] {
            Kind::Attention => {
                let attention = config.attention.clone();
                Part::Mixer(Box::new(Attention::open(weights, &name, attention)?))
            }
            Kind::StateSpace => {
                let config = config.state_space.clone();
                Part::Mixer(Box::new(StateSpace::open(weights, &name, config)?))
            }
            Kind::Plain(inner) => {
                let plain = Plain::open(weights, &name, [sizes.hidden, *inner], Between::Squares)?;
                Part::FeedForward(Box::new(plain))
            }
            Kind::Experts(experts) => {
                let experts = Experts::open(weights, &name, sizes.hidden, experts)?;
                Part::FeedForward(Box::new(experts))
            }
        };
        Ok(Box::new(Single {
            norm: weights.rms_norm(&format!("{layer}.norm"), sizes.hidden, sizes.norm)?,
            part,
        }))
    })
}
