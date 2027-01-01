use nn::{
    DType, Linear, Tensor, add, affine, clamp, div, linear, matmul, max, mul, rms_norm, sigmoid,
};

use super::config::StreamsConfig;
use crate::{Result, weights::Weights};

/// Several streams go from layer to layer, and each part of a layer has one of these: it
/// decides for each token what the part gets from the streams, how much of the result each
/// stream takes, and how the streams mix.
pub(super) struct Streams {
    config: StreamsConfig,
    hidden: usize,
    /// Gives all numbers for a token: what the part gets, what each stream takes, and how the
    /// streams mix
    choose: Linear,
    factors: Tensor,
    bias: Tensor,
    /// Turns the numbers for mixing into a table whose rows and columns add up to 0,
    /// as `[streams * streams, (streams - 1) * (streams - 1)]`
    spread: Tensor,
    /// How the streams mix without these numbers, and how much of that can go to other streams.
    /// As `[streams * streams]`
    middle: Tensor,
    /// -1 divided by the smallest value that each place of the middle can lose
    limits: Tensor,
    /// How much of the numbers for mixing counts
    share: f32,
}

/// Columns of length 1 that are at right angles to each other, and each adds up to 0. As
/// `[row][column]`
fn directions(count: usize) -> Vec<Vec<f32>> {
    let value = |row: usize, column: usize| {
        let n = (column + 1) as f32;
        let length = (n * (n + 1.0)).sqrt();
        match row {
            _ if row <= column => 1.0 / length,
            _ if row == column + 1 => -n / length,
            _ => 0.0,
        }
    };
    let row = |row| (0..count - 1).map(|column| value(row, column)).collect();
    (0..count).map(row).collect()
}

impl Streams {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: StreamsConfig,
        hidden: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let count = config.count;
        let mixing = (count - 1) * (count - 1);
        let parts = [
            (name("phi_pre"), count),
            (name("phi_post"), count),
            (name("res.phi_z"), mixing),
        ];
        let number = |part: &str| -> Result<f32> {
            let value = weights.tensor_as(&name(part), &[], DType::F32)?;
            Ok(value.to_vec::<f32>()?[0])
        };
        let (mut factors, mut bias) = (Vec::new(), Vec::new());
        for (factor, of_part, size) in [
            ("alpha_pre", "b_pre", count),
            ("alpha_post", "b_post", count),
            ("res.alpha_z", "res.b_z", mixing),
        ] {
            factors.extend(vec![number(factor)?; size]);
            let of_part = weights.tensor_as(&name(of_part), &[size], DType::F32)?;
            bias.extend(of_part.to_vec::<f32>()?);
        }
        let device = weights.device();
        let table = |values: &[f32]| Tensor::from_slice(values, [values.len()], device);

        let axes = directions(count);
        let all = |value: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            let rows = (0..count).flat_map(|i| (0..count).map(move |j| (i, j)));
            rows.map(|(i, j)| value(i, j)).collect()
        };
        let mut spread = Vec::new();
        for (row, column) in (0..count).flat_map(|i| (0..count).map(move |j| (i, j))) {
            for a in &axes[row] {
                spread.extend(axes[column].iter().map(|b| a * b));
            }
        }
        let same = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
        let center = |i: usize, j: usize| 0.5 * (same(i, j) + 1.0 / count as f32);
        let share = 1.0 / (1.0 + (-number("res.eta")?).exp());
        let middle = all(&|i, j| (1.0 - share) * same(i, j) + share * center(i, j));
        let limits = all(&|i, j| -1.0 / center(i, j));
        Ok(Self {
            config,
            hidden,
            choose: weights.joined(&parts, count * hidden, false)?,
            factors: table(&factors)?,
            bias: table(&bias)?,
            spread: Tensor::from_slice(&spread, [count * count, mixing], device)?,
            middle: table(&middle)?,
            limits: table(&limits)?,
            share,
        })
    }

    /// Runs one part of a layer. `all` is `[tokens, streams, hidden]`, and so is the result.
    pub fn run(
        &self,
        all: &Tensor,
        part: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let (rows, count, hidden) = (all.shape()[0], self.config.count, self.hidden);
        let flat = all.reshape([rows, count * hidden])?;
        let chosen = self
            .choose
            .forward(&rms_norm(&flat, None, self.config.eps)?)?;
        let chosen = mul(&chosen.cast(DType::F32)?, &self.factors)?;
        let chosen = add(&chosen, &self.bias)?;
        let get = sigmoid(&chosen.slice(1, 0..count)?)?;
        let take = sigmoid(&chosen.slice(1, count..2 * count)?)?;
        let take = affine(&take, self.config.most, 0.0)?;

        // The numbers for mixing get smaller, if the streams would lose too much.
        let mixing = chosen.slice(1, 2 * count..chosen.shape()[1])?;
        let change = linear(&mixing, &self.spread, None)?;
        let too_much = max(&mul(&change, &self.limits)?, 1)?;
        let too_much = affine(&clamp(&too_much, 0.0, f32::INFINITY)?, 1.0, 1.0)?;
        let change = div(&change, &too_much.reshape([rows, 1])?)?;
        let mix = add(&affine(&change, self.share, 0.0)?, &self.middle)?;

        let dtype = all.dtype();
        let all = all.cast(DType::F32)?;
        let x = matmul(&get.reshape([rows, 1, count])?, &all)?;
        let y = part(&x.reshape([rows, hidden])?.cast(dtype)?)?;
        let y = y.cast(DType::F32)?.reshape([rows, 1, hidden])?;
        let mixed = matmul(&mix.reshape([rows, count, count])?, &all)?;
        let taken = mul(&take.reshape([rows, count, 1])?, &y)?;
        add(&mixed, &taken)?.cast(dtype)
    }
}
