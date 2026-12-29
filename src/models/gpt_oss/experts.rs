use nn::{Linear, Quantized, Tensor, add, affine, clamp, embedding, grouped_linear, swiglu};

use super::{config::Config, weights::mxfp4};
use crate::{Result, decoder::FeedForward, layers::mixture, weights::Weights};

/// Many small gated layers with biases and limited values, of which each
/// position uses a few.
pub(super) struct Experts {
    router: Linear,
    per_token: usize,
    /// The gate and the value it applies to, taking turns
    gate_up: Quantized,
    gate_up_bias: Tensor,
    down: Quantized,
    down_bias: Tensor,
    alpha: f32,
    limit: f32,
}

impl Experts {
    pub fn open(weights: &Weights, name: &str, config: &Config) -> Result<Self> {
        let (hidden, inner, count) = (config.sizes.hidden, config.inner, config.experts);
        let name = |part: &str| format!("{name}.{part}");
        let matrices = |part, out, r#in| mxfp4(weights, &name(part), [count, out, r#in]);
        let bias = |part, out| weights.tensor(&name(part), &[count, out]);
        Ok(Self {
            router: weights.linear(&name("router"), count, hidden, true)?,
            per_token: config.experts_per_token,
            gate_up: matrices("experts.gate_up_proj", 2 * inner, hidden)?,
            gate_up_bias: bias("experts.gate_up_proj_bias", 2 * inner)?,
            down: matrices("experts.down_proj", hidden, inner)?,
            down_bias: bias("experts.down_proj_bias", hidden)?,
            alpha: config.alpha,
            limit: config.limit,
        })
    }

    /// `(up + 1) * gate * sigmoid(alpha * gate)`
    fn activation(&self, gate_up: &Tensor) -> nn::Result<Tensor> {
        let (rows, inner) = (gate_up.shape()[0], gate_up.shape()[1] / 2);
        let pairs = gate_up.reshape([rows, inner, 2])?;
        let part = |index| pairs.slice(2, index..index + 1)?.reshape([rows, inner]);
        let gate = clamp(&part(0)?, f32::NEG_INFINITY, self.limit)?;
        let up = clamp(&part(1)?, -self.limit, self.limit)?;
        // `swiglu` multiplies by `alpha` once too often, so `up` is divided by it.
        let (alpha, inverse) = (self.alpha, 1.0 / self.alpha);
        swiglu(&affine(&gate, alpha, 0.0)?, &affine(&up, inverse, inverse)?)
    }
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let scores = self.router.forward(x)?;
        mixture(x, &scores, self.per_token, None, |x, experts| {
            let y = grouped_linear(x, &self.gate_up, experts)?;
            let y = add(&y, &embedding(experts, &self.gate_up_bias)?)?;
            let y = grouped_linear(&self.activation(&y)?, &self.down, experts)?;
            add(&y, &embedding(experts, &self.down_bias)?)
        })
    }
}
