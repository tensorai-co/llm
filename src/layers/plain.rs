use nn::{DType, Linear, Tensor, affine, gelu_tanh, mul, relu, tanh, xielu};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// What happens between the two layers of [`Plain`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum Between {
    /// See [`squares`]
    Squares,
    /// See [`limited_squares`], with the limit before they are squared
    LimitedSquares(f32),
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
            Between::LimitedSquares(limit) => limited_squares(&x, limit)?,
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

/// The same as [`squares`], for values that come close to a limit, but do not go beyond.
pub(crate) fn limited_squares(x: &Tensor, limit: f32) -> nn::Result<Tensor> {
    // `BF16` has too few digits for the steps between.
    let y = affine(&x.cast(DType::F32)?, 1.0 / limit, 0.0)?;
    squares(&affine(&tanh(&y)?, limit, 0.0)?)?.cast(x.dtype())
}
