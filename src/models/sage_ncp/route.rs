use nn::{DType, Linear, RmsNorm, Tensor, affine, cat, gelu, matmul, mul, rms_norm, softmax, tanh};

use crate::{Result, config::Norm, weights::Weights};

/// What a layer gets: rows for the queries, for the keys and for the values, and one that the
/// results are added to
pub(super) const ROLES: usize = 4;

/// Each token chooses how much it takes from the results of some layers.
pub(super) struct Route {
    norm: RmsNorm,
    first: Linear,
    second: Linear,
    /// Multiplies all results
    source: Tensor,
    /// Multiplies each of the new rows, as `[roles, hidden]`
    after: Tensor,
    eps: f32,
}

/// What [`Route`] reads, as `[tokens, sources, hidden]`
pub(super) fn sources(rows: &[Tensor], eps: f32) -> nn::Result<Tensor> {
    let one = |x: &Tensor| rms_norm(x, None, eps)?.reshape([x.shape()[0], 1, x.shape()[1]]);
    let rows: Vec<_> = rows.iter().map(one).collect::<nn::Result<_>>()?;
    cat(&rows.iter().collect::<Vec<_>>(), 1)
}

impl Route {
    /// From earlier layers of the same stack
    pub fn open(
        weights: &Weights,
        name: &str,
        hidden: usize,
        [roles, count]: [usize; 2],
        norm: Norm,
    ) -> Result<Self> {
        let parts = ["router_norm.weight", "source_norm.weight", "post_norm"];
        let after = weights.tensor_as(
            &format!("{name}.{}", parts[2]),
            &[roles, hidden],
            DType::F32,
        )?;
        let after = affine(&after, 1.0, norm.offset)?;
        let shape = [hidden, roles, count];
        Self::with(
            weights,
            name,
            shape,
            [parts[0], parts[1], "static_weight"],
            after,
            norm,
        )
    }

    /// From layers of another stack
    pub fn open_cross(
        weights: &Weights,
        name: &str,
        hidden: usize,
        count: usize,
        norm: Norm,
    ) -> Result<Self> {
        let exact = |part: &str, shape: &[usize]| {
            weights.tensor_as(&format!("{name}.{part}"), shape, DType::F32)
        };
        let gates = tanh(&exact("gate_param", &[ROLES])?)?.reshape([ROLES, 1])?;
        let after = affine(
            &exact("post_norm_weight", &[ROLES, hidden])?,
            1.0,
            norm.offset,
        )?;
        let after = mul(&after, &gates)?;
        let parts = ["router_norm_weight", "source_norm_weight", "static_logits"];
        Self::with(weights, name, [hidden, ROLES, count], parts, after, norm)
    }

    fn with(
        weights: &Weights,
        name: &str,
        [hidden, roles, count]: [usize; 3],
        [router, source, fixed]: [&str; 3],
        after: Tensor,
        norm: Norm,
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let scale = |part| -> Result<_> {
            let weight = weights.tensor_as(&name(part), &[hidden], DType::F32)?;
            Ok(affine(&weight, 1.0, norm.offset)?)
        };
        let all = roles * count;
        let fixed = weights.tensor(&name(fixed), &[roles, count])?;
        let second = weights.tensor(&name("router_w2.weight"), &[all, all])?;
        Ok(Self {
            norm: RmsNorm::new(scale(router)?, norm.eps),
            first: weights.linear(&name("router_w1"), all, hidden, false)?,
            second: Linear::new(second, Some(fixed.reshape([all])?)),
            source: scale(source)?.cast(weights.dtype())?,
            after: after.cast(weights.dtype())?,
            eps: norm.eps,
        })
    }

    /// What each row gets, as `[tokens, roles, hidden]`. `x` is what the last layer gave.
    pub fn forward(&self, x: &Tensor, sources: &Tensor) -> nn::Result<Tensor> {
        let (tokens, count) = (x.shape()[0], sources.shape()[1]);
        let y = gelu(&self.first.forward(&self.norm.forward(x)?)?)?;
        let y = self.second.forward(&y)?;
        let roles = self.after.shape()[0];
        let shares = softmax(&y.reshape([tokens, roles, count])?)?;
        let y = mul(&matmul(&shares, sources)?, &self.source)?;
        mul(&rms_norm(&y, None, self.eps)?, &self.after)
    }
}
