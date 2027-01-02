use nn::{DType, RmsNorm, Tensor, linear, mul, softmax, sum};

use crate::{Result, weights::Weights};

/// Attention from one learned query to what each block of layers has found for a token.
pub(super) struct Mix {
    /// `[1, hidden]`
    query: Tensor,
    /// For the keys. The values stay as they are.
    norm: RmsNorm,
}

impl Mix {
    pub fn open(weights: &Weights, name: &str, hidden: usize, eps: f32) -> Result<Self> {
        let exact = |part: &str, shape: &[usize]| {
            weights.tensor_as(&format!("{name}_{part}"), shape, DType::F32)
        };
        let norm = exact("norm_weight", &[hidden])?;
        Ok(Self {
            query: exact("proj.weight", &[1, hidden])?,
            norm: RmsNorm::new(norm, eps),
        })
    }

    /// `all` is `[tokens, blocks * hidden]`, and the result `[tokens, hidden]`.
    pub fn forward(&self, all: &Tensor) -> nn::Result<Tensor> {
        let (rows, hidden) = (all.shape()[0], self.query.shape()[1]);
        let blocks = all.shape()[1] / hidden;
        let all_exact = all.cast(DType::F32)?.reshape([rows, blocks, hidden])?;
        let scores = linear(&self.norm.forward(&all_exact)?, &self.query, None)?;
        let shares = softmax(&scores.reshape([rows, blocks])?)?;
        let shares = shares.reshape([rows, blocks, 1])?;
        sum(&mul(&all_exact, &shares)?, 1)?.cast(all.dtype())
    }
}
