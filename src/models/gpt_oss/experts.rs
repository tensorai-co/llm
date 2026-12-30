use nn::{Linear, SwigluOptions, Tensor, swiglu_with};

use super::{config::Config, weights::mxfp4};
use crate::{
    Result,
    decoder::FeedForward,
    layers::{TwoLayers, mixture},
    weights::Weights,
};

/// Many small gated layers with biases and limited values, of which each
/// position uses a few.
pub(super) struct Experts {
    router: Linear,
    per_token: usize,
    /// The first one gives the gates, and below them the values they apply to.
    layers: TwoLayers,
    activation: SwigluOptions,
}

impl Experts {
    pub fn open(weights: &Weights, name: &str, config: &Config) -> Result<Self> {
        let (hidden, inner, count) = (config.sizes.hidden, config.inner, config.experts);
        let name = |part: &str| format!("{name}.{part}");
        let bias = |part, out| weights.tensor(&name(part), &[count, out]);
        // In the file, each gate is next to the value it applies to.
        let gate_up_bias = bias("experts.gate_up_proj_bias", 2 * inner)?;
        let gate_up_bias = gate_up_bias.reshape([count, inner, 2])?.transpose(1, 2)?;
        let (gate_up, down) = (name("experts.gate_up_proj"), name("experts.down_proj"));
        Ok(Self {
            router: weights.linear(&name("router"), count, hidden, true)?,
            per_token: config.experts_per_token,
            layers: TwoLayers {
                first: mxfp4(weights, &gate_up, [count, 2 * inner, hidden], 2)?.into(),
                second: mxfp4(weights, &down, [count, hidden, inner], 1)?.into(),
                biases: Some([
                    gate_up_bias.reshape([count, 2 * inner])?,
                    bias("experts.down_proj_bias", hidden)?,
                ]),
            },
            activation: SwigluOptions {
                alpha: config.alpha,
                beta: 1.0,
                limit: config.limit,
            },
        })
    }

    fn activation(&self, gate_up: &Tensor) -> nn::Result<Tensor> {
        let inner = gate_up.shape()[1] / 2;
        let gate = gate_up.slice(1, 0..inner)?;
        let up = gate_up.slice(1, inner..2 * inner)?;
        swiglu_with(&gate, &up, self.activation)
    }
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let scores = self.router.forward(x)?;
        mixture(x, &scores, self.per_token, None, |x, experts| {
            self.layers.forward(x, experts, |y| self.activation(y))
        })
    }
}
