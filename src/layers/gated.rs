use nn::{Linear, Tensor, gelu_tanh, mul, swiglu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens to the layer that decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    Silu,
    GeluTanh,
}

impl Activation {
    /// Splits the gates from the values they apply to, and multiplies them.
    pub fn forward(self, gate_up: &Tensor) -> nn::Result<Tensor> {
        let inner = gate_up.shape()[1] / 2;
        let gate = gate_up.slice(1, 0..inner)?;
        let up = gate_up.slice(1, inner..2 * inner)?;
        match self {
            Self::Silu => swiglu(&gate, &up),
            Self::GeluTanh => mul(&gelu_tanh(&gate)?, &up),
        }
    }
}

/// Two layers side by side, where one decides how much of the other to keep.
pub(crate) struct Gated {
    gate_up: Linear,
    down: Linear,
    activation: Activation,
}

impl Gated {
    pub fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        let part = |part| (format!("{name}.{part}"), inner);
        Ok(Self {
            gate_up: weights.joined(&[part("gate_proj"), part("up_proj")], hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
            activation: Activation::Silu,
        })
    }

    pub fn activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// The same as [`open`](Self::open), for files that already have the first two matrices as
    /// one. `names` are those of both layers.
    pub fn open_joined(
        weights: &Weights,
        names: [&str; 2],
        hidden: usize,
        inner: usize,
    ) -> Result<Self> {
        let [gate_up, down] = names;
        Ok(Self {
            gate_up: weights.linear(gate_up, 2 * inner, hidden, false)?,
            down: weights.linear(down, hidden, inner, false)?,
            activation: Activation::Silu,
        })
    }
}

impl FeedForward for Gated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        self.down.forward(&self.activation.forward(&both)?)
    }
}
