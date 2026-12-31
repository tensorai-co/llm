use nn::{Linear, RmsNorm, Tensor, gelu, gelu_tanh, mul, swiglu};

use super::squares;
use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens to the layer that decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    Silu,
    Gelu,
    GeluTanh,
    /// See [`squares`]
    Squares,
}

impl Activation {
    /// Splits the gates from the values they apply to, and multiplies them.
    pub fn forward(self, gate_up: &Tensor) -> nn::Result<Tensor> {
        let inner = gate_up.shape()[1] / 2;
        let gate = gate_up.slice(1, 0..inner)?;
        let up = gate_up.slice(1, inner..2 * inner)?;
        match self {
            Self::Silu => swiglu(&gate, &up),
            Self::Gelu => mul(&gelu(&gate)?, &up),
            Self::GeluTanh => mul(&gelu_tanh(&gate)?, &up),
            Self::Squares => mul(&squares(&gate)?, &up),
        }
    }
}

/// Two layers side by side, where one decides how much of the other to keep.
pub(crate) struct Gated {
    gate_up: Linear,
    down: Linear,
    activation: Activation,
    /// For what goes into the last layer
    norm: Option<RmsNorm>,
}

impl Gated {
    pub fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        let part = |part| (format!("{name}.{part}"), inner);
        Ok(Self {
            gate_up: weights.joined(&[part("gate_proj"), part("up_proj")], hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
            activation: Activation::Silu,
            norm: None,
        })
    }

    pub fn activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    pub fn norm(mut self, norm: RmsNorm) -> Self {
        self.norm = Some(norm);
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
            norm: None,
        })
    }
}

impl FeedForward for Gated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        let mut x = self.activation.forward(&both)?;
        if let Some(norm) = &self.norm {
            x = norm.forward(&x)?;
        }
        self.down.forward(&x)
    }
}
