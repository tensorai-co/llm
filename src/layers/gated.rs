use nn::{
    DType, Linear, RmsNorm, Tensor, affine, clamp, gelu, gelu_tanh, mul, sigmoid, silu, swiglu,
    tanh,
};

use super::squares;
use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens to the layer that decides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Activation {
    Silu,
    Gelu,
    GeluTanh,
    /// See [`squares`]
    Squares,
    /// Like `Silu`, but what goes in is cut off at this size
    Cut(f32),
    /// Like `Silu`, but neither the gates nor the values can get larger than this
    Limited {
        gate: f32,
        value: f32,
    },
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
            Self::Cut(most) => {
                let gate = silu(&clamp(&gate, f32::NEG_INFINITY, most)?)?;
                mul(&gate, &clamp(&up, -most, most)?)
            }
            Self::Limited { gate: most, value } => {
                let exact = gate.cast(DType::F32)?;
                let limited = |x: &Tensor, most: f32| {
                    affine(&tanh(&affine(x, most.recip(), 0.0)?)?, most, 0.0)
                };
                let gate = mul(&limited(&exact, most)?, &sigmoid(&exact)?)?;
                let y = mul(&gate, &limited(&up.cast(DType::F32)?, value)?)?;
                y.cast(up.dtype())
            }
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
        Self::open_with(weights, name, [hidden, inner], false)
    }

    /// `bias` says whether all three layers have one.
    pub fn open_with(
        weights: &Weights,
        name: &str,
        [hidden, inner]: [usize; 2],
        bias: bool,
    ) -> Result<Self> {
        let part = |part| (format!("{name}.{part}"), inner);
        Ok(Self {
            gate_up: weights.joined(&[part("gate_proj"), part("up_proj")], hidden, bias)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, bias)?,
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
