use nn::{DType, Tensor, add, affine, mul, rms_norm, sigmoid, sum};

use super::config::StreamsConfig;
use crate::{Result, config::Norm, weights::Weights};

/// What a part of a layer reads from the streams, which go from layer to layer next to each
/// other in one row: a mix of all of them, after a norm.
pub(super) struct Reader {
    /// How much of each stream, as `[streams, 1]`
    shares: Tensor,
    norm: Tensor,
    eps: f32,
}

/// A number for each stream, as `[streams, 1]`
fn logits(weights: &Weights, name: &str, count: usize) -> Result<Tensor> {
    Ok(weights
        .tensor_as(name, &[count], DType::F32)?
        .reshape([count, 1])?)
}

impl Reader {
    pub fn open(
        weights: &Weights,
        [logit, norm]: [&str; 2],
        config: StreamsConfig,
        (hidden, kind): (usize, Norm),
    ) -> Result<Self> {
        Ok(Self {
            shares: sigmoid(&logits(weights, logit, config.count)?)?,
            norm: weights.tensor_as(&format!("{norm}.weight"), &[hidden], DType::F32)?,
            eps: kind.eps,
        })
    }

    /// `all` is `[tokens, streams * hidden]`, and the result `[tokens, hidden]`.
    pub fn forward(&self, all: &Tensor) -> nn::Result<Tensor> {
        let (rows, count) = (all.shape()[0], self.shares.shape()[0]);
        let streams = all.reshape([rows, count, self.norm.len()])?;
        let x = sum(&mul(&streams.cast(DType::F32)?, &self.shares)?, 1)?;
        mul(&rms_norm(&x, None, self.eps)?, &self.norm)?.cast(all.dtype())
    }
}

/// Adds the result of a part to the streams. Each one takes its own share, and forgets a little.
pub(super) struct Writer {
    /// Both are `[streams, 1]`.
    keep: Tensor,
    take: Tensor,
}

impl Writer {
    pub fn open(weights: &Weights, name: &str, config: StreamsConfig) -> Result<Self> {
        let logits = |part: &str| logits(weights, &format!("{name}.{part}"), config.count);
        let forget = sigmoid(&affine(&logits("discount.retention_logit")?, -1.0, 0.0)?)?;
        Ok(Self {
            keep: affine(&forget, -config.forget, 1.0)?,
            take: affine(&sigmoid(&logits("write_logit")?)?, 2.0, 0.0)?,
        })
    }

    /// `y` is `[tokens, hidden]`.
    pub fn forward(&self, all: &Tensor, y: &Tensor) -> nn::Result<Tensor> {
        let (&[rows, hidden], count) = (y.shape(), self.keep.shape()[0]) else {
            unreachable!("there is a row for each token");
        };
        let streams = all.reshape([rows, count, hidden])?.cast(DType::F32)?;
        let y = y.reshape([rows, 1, hidden])?.cast(DType::F32)?;
        let new = add(&mul(&streams, &self.keep)?, &mul(&y, &self.take)?)?;
        new.reshape(all.shape())?.cast(all.dtype())
    }
}
