use nn::{Linear, Tensor, mul, relu, xielu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens between the two layers of [`Plain`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum Between {
    /// See [`squares`]
    Squares,
    /// [`nn::xielu`] with its two numbers
    Xielu(f32, f32),
}

/// Two layers with an activation between them, and without a gate.
pub(crate) struct Plain {
    up: Linear,
    down: Linear,
    between: Between,
}

impl Plain {
    pub fn open(
        weights: &Weights,
        name: &str,
        [hidden, inner]: [usize; 2],
        between: Between,
    ) -> Result<Self> {
        Ok(Self {
            up: weights.linear(&format!("{name}.up_proj"), inner, hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
            between,
        })
    }
}

impl FeedForward for Plain {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let x = self.up.forward(x)?;
        self.down.forward(&match self.between {
            Between::Squares => squares(&x)?,
            Between::Xielu(positive, negative) => xielu(&x, positive, negative)?,
        })
    }
}

/// The squares of what is above 0, and 0 for the rest.
pub(crate) fn squares(x: &Tensor) -> nn::Result<Tensor> {
    let x = relu(x)?;
    mul(&x, &x)
}
