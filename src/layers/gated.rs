use nn::{Linear, Tensor, swiglu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// Two layers side by side, where one decides how much of the other to keep.
pub(crate) struct Gated {
    gate_up: Linear,
    down: Linear,
    inner: usize,
}

impl Gated {
    pub fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        let part = |part| (format!("{name}.{part}"), inner);
        Ok(Self {
            gate_up: weights.joined(&[part("gate_proj"), part("up_proj")], hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
            inner,
        })
    }
}

impl FeedForward for Gated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        let gate = both.slice(1, 0..self.inner)?;
        let up = both.slice(1, self.inner..2 * self.inner)?;
        self.down.forward(&swiglu(&gate, &up)?)
    }
}
