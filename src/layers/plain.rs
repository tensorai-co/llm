use nn::{Linear, Tensor, gelu_tanh, mul, relu, xielu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens between the two layers of [`Plain`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum Between {
    /// See [`squares`]
    Squares,
    /// [`nn::gelu_tanh`]
    GeluTanh,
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
        let layer = |part, out, r#in| weights.linear(&format!("{name}.{part}"), out, r#in, false);
        let up = layer("up_proj", inner, hidden)?;
        Ok(Self::new(up, layer("down_proj", hidden, inner)?, between))
    }

    pub fn new(up: Linear, down: Linear, between: Between) -> Self {
        Self { up, down, between }
    }
}

impl FeedForward for Plain {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let x = self.up.forward(x)?;
        self.down.forward(&match self.between {
            Between::Squares => squares(&x)?,
            Between::GeluTanh => gelu_tanh(&x)?,
            Between::Xielu(positive, negative) => xielu(&x, positive, negative)?,
        })
    }
}

/// The squares of what is above 0, and 0 for the rest.
pub(crate) fn squares(x: &Tensor) -> nn::Result<Tensor> {
    let x = relu(x)?;
    mul(&x, &x)
}
