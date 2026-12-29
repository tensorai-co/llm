use nn::{Linear, Tensor, swiglu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// Two layers side by side, where one decides how much of the other to keep.
pub(crate) struct Gated {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Gated {
    pub fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        let linear = |part, out, r#in| weights.linear(&format!("{name}.{part}"), out, r#in, false);
        Ok(Self {
            gate: linear("gate_proj", inner, hidden)?,
            up: linear("up_proj", inner, hidden)?,
            down: linear("down_proj", hidden, inner)?,
        })
    }
}

impl FeedForward for Gated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let (gate, up) = (self.gate.forward(x)?, self.up.forward(x)?);
        self.down.forward(&swiglu(&gate, &up)?)
    }
}
