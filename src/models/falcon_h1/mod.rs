//! Falcon H1 from TII. Each layer has attention and, next to it, a state space model as in
//! Mamba-2.

mod config;

use nn::{Linear, RmsNorm, Tensor, add, affine, swiglu};

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Layer, LayerCache, Mixer, Room, Step, Sum, times},
    layers::{Attention, StateSpace},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("ffn_norm", "pre_ff_layernorm.weight"),
    ("ffn_gate", "feed_forward.gate_proj"),
    ("ffn_up", "feed_forward.up_proj"),
    ("ffn_down", "feed_forward.down_proj"),
    ("ssm_in", "mamba.in_proj"),
    ("ssm_conv1d", "mamba.conv1d"),
    ("ssm_dt.bias", "mamba.dt_bias"),
    ("ssm_a", "mamba.A_log"),
    ("ssm_d", "mamba.D"),
    ("ssm_norm", "mamba.norm"),
    ("ssm_out", "mamba.out_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "falcon_h1",
    compared: &[
        "https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct/tree/6e6890e26cba1f58b1e6ee70d654ddf054f9fce8",
        "https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/tree/e6389502a0b12cd8da894b395ba5bf7436873b16",
        "https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/tree/41e72f27effbab80cd45b6e884688452253a3686",
        "https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct/tree/01087ec4c132d7f186908716b3530ea187f062a1",
        "https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct/tree/80ebc50d7799a440b96c93bb6686a3924a09b0cb",
        "https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct/tree/b6648636ddc906688974282de6e7a243395f5423",
        "https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/tree/8f2587ca06bff78d8fa1adfccbe8c24d5f86b368",
    ],
    build,
    gguf: Some(Names {
        arch: &["falcon-h1"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// Fixed numbers that the parts of a layer multiply with, so that training works the
/// same in every size.
#[derive(Debug, Clone, Copy)]
struct Factors {
    attention_in: f32,
    attention: f32,
    state_space: f32,
    gate: f32,
    feed_forward: f32,
}

struct Falcon {
    /// Before both of the next two
    mixer_norm: RmsNorm,
    attention: Attention,
    state_space: StateSpace,
    feed_forward_norm: RmsNorm,
    gate_up: Linear,
    down: Linear,
    factors: Factors,
}

impl Falcon {
    fn open(weights: &Weights, layer: &str, config: &Config) -> Result<Self> {
        let (hidden, inner) = (config.sizes.hidden, config.inner);
        let name = |part: &str| format!("{layer}.{part}");
        let norm = |part| weights.rms_norm(&name(part), hidden, config.sizes.norm);
        let attention = config.attention.clone();
        let gate_up = ["gate_proj", "up_proj"];
        let gate_up = gate_up.map(|part| (name(&format!("feed_forward.{part}")), inner));
        Ok(Self {
            mixer_norm: norm("input_layernorm")?,
            attention: Attention::open(weights, &name("self_attn"), attention)?,
            state_space: StateSpace::open(weights, &name("mamba"), config.state_space.clone())?,
            feed_forward_norm: norm("pre_ff_layernorm")?,
            gate_up: weights.joined(&gate_up, hidden, false)?,
            down: weights.linear(&name("feed_forward.down_proj"), hidden, inner, false)?,
            factors: config.factors,
        })
    }

    fn feed_forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        let inner = both.shape()[1] / 2;
        let gate = affine(&both.slice(1, 0..inner)?, self.factors.gate, 0.0)?;
        let y = swiglu(&gate, &both.slice(1, inner..2 * inner)?)?;
        times(self.down.forward(&y)?, self.factors.feed_forward)
    }
}

impl Layer for Falcon {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let [positions, states] = step.caches[index].as_slice() else {
            unreachable!("`cache` makes two");
        };
        let (x, y) = x.normalized(&self.mixer_norm)?;
        let states = self.state_space.forward(&y, step.pages, states)?;
        let y = times(y, self.factors.attention_in)?;
        let attention = self.attention.forward(&y, step.pages, positions)?;
        let y = add(
            &times(states, self.factors.state_space)?,
            &times(attention, self.factors.attention)?,
        )?;
        let (x, y) = Sum::new(x, y).normalized(&self.feed_forward_norm)?;
        Ok(Sum::new(x, self.feed_forward(&y)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![
            self.attention.cache(room)?,
            self.state_space.cache(room)?,
        ])
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings, weights.device())?;
    if weights.is_gguf() {
        config = config.without_factors();
    }
    weights.rename(&[("model.norm.", "model.final_layernorm.")]);
    Decoder::build_layers(&config.sizes, weights, |_, name| {
        Ok(Box::new(Falcon::open(weights, name, &config)?))
    })
}
