use nn::{
    DType, Linear, Tensor, add, affine, clamp, div, exp, matmul, max, mul, rms_norm, sigmoid, sub,
    sum,
};

use crate::{
    Result,
    config::{Settings, Sizes},
    weights::Weights,
};

#[derive(Clone, Copy)]
pub(super) struct StreamsConfig {
    pub count: usize,
    /// How often rows and columns of the table for mixing are changed to add up to 1
    times: usize,
    /// For the sums of this table
    eps: f32,
    /// The limits of the numbers that it comes from
    limits: [f32; 2],
}

impl StreamsConfig {
    pub fn read(settings: &mut Settings) -> Result<Self> {
        Ok(Self {
            count: settings.size("hc_mult")?,
            times: settings.size("hc_sinkhorn_iters")?,
            eps: settings.required("hc_eps")?,
            limits: [
                settings.required("mhc_h_res_clamp_min")?,
                settings.required("mhc_h_res_clamp_max")?,
            ],
        })
    }
}

/// Several streams go from layer to layer, and each part of a layer has one of these: it
/// decides for each token what the part gets from the streams, how much of the result each
/// stream takes, and how the streams mix.
pub(super) struct Streams {
    config: StreamsConfig,
    /// For the norm of all streams
    norm_eps: f32,
    hidden: usize,
    /// Gives all numbers for a token: what the part gets, what each stream takes, and how the
    /// streams mix
    choose: Linear,
    factors: Tensor,
    bias: Tensor,
}

impl Streams {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: StreamsConfig,
        sizes: &Sizes,
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let (count, hidden) = (config.count, sizes.hidden);
        let norm_eps = sizes.norm.eps;
        let sizes = [count, count, count * count];
        let all = sizes.iter().sum();
        let factors = weights.tensor_as(&name("hc_scale"), &[3], DType::F32)?;
        let factors = factors.to_vec::<f32>()?.into_iter().zip(sizes);
        let factors: Vec<_> = factors
            .flat_map(|(factor, size)| vec![factor; size])
            .collect();
        Ok(Self {
            config,
            norm_eps,
            hidden,
            choose: weights.linear(&name("hc_fn"), all, count * hidden, false)?,
            factors: Tensor::from_slice(&factors, [all], weights.device())?,
            bias: weights.tensor_as(&name("hc_base"), &[all], DType::F32)?,
        })
    }

    /// Runs one part of a layer. `all` is `[tokens, streams, hidden]`, and so is the result.
    pub fn run(
        &self,
        all: &Tensor,
        part: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let StreamsConfig {
            count,
            times,
            eps,
            limits: [least, most],
        } = self.config;
        let (rows, hidden) = (all.shape()[0], self.hidden);
        let flat = rms_norm(&all.reshape([rows, count * hidden])?, None, self.norm_eps)?;
        let chosen = self.choose.forward(&flat)?.cast(DType::F32)?;
        let chosen = add(&mul(&chosen, &self.factors)?, &self.bias)?;
        let get = sigmoid(&chosen.slice(1, 0..count)?)?;
        let take = affine(&sigmoid(&chosen.slice(1, count..2 * count)?)?, 2.0, 0.0)?;

        // Rows and columns in turn, until both add up to 1
        let mix = clamp(&chosen.slice(1, 2 * count..chosen.shape()[1])?, least, most)?;
        let mix = mix.reshape([rows, count, count])?;
        let mut mix = exp(&sub(&mix, &max(&mix, 2)?.reshape([rows, count, 1])?)?)?;
        for _ in 0..times {
            for (axis, shape) in [(2, [rows, count, 1]), (1, [rows, 1, count])] {
                let sums = affine(&sum(&mix, axis)?, 1.0, eps)?;
                mix = div(&mix, &sums.reshape(shape)?)?;
            }
        }

        let dtype = all.dtype();
        let all = all.cast(DType::F32)?;
        let x = matmul(&get.reshape([rows, 1, count])?, &all)?;
        let y = part(&x.reshape([rows, hidden])?.cast(dtype)?)?;
        let y = y.cast(DType::F32)?.reshape([rows, 1, hidden])?;
        let taken = mul(&take.reshape([rows, count, 1])?, &y)?;
        add(&matmul(&mix, &all)?, &taken)?.cast(dtype)
    }
}
