use nn::{DType, Format, Quantized, Tensor, Weight, mul};

use super::config::Config;
use crate::{Error, Result, layers::TwoLayers, weights::Weights};

/// The two layers of all experts. Most are in NVFP4, and some in MXFP8.
pub(super) fn experts(weights: &Weights, name: &str, config: &Config) -> Result<TwoLayers> {
    let experts = &config.experts;
    let (count, hidden, inner) = (experts.count, experts.hidden, experts.inner);
    Ok(TwoLayers {
        // The gates and the values take turns with their rows.
        first: stack(
            weights,
            &format!("{name}.w13_weight"),
            [count, 2 * inner, hidden],
            2,
        )?,
        second: stack(
            weights,
            &format!("{name}.w2_weight"),
            [count, hidden, inner],
            1,
        )?,
        biases: None,
    })
}

/// One matrix for each expert, as `[experts, out, in]`. If several matrices take turns with
/// their rows in the file, `turns` is how many. Here they are below each other.
fn stack(
    weights: &Weights,
    name: &str,
    [experts, out, r#in]: [usize; 3],
    turns: usize,
) -> Result<Weight> {
    let sort = |x: Tensor| -> nn::Result<Tensor> {
        let width = x.shape()[2];
        let turns = x.reshape([experts, out / turns, turns, width])?;
        turns.transpose(1, 2)?.reshape([experts, out, width])
    };
    let scale = format!("{name}_scale");
    if !weights.has(&scale) {
        return Ok(sort(weights.tensor(name, &[experts, out, r#in])?)?.into());
    }
    let most = format!("{name}_amax");
    let is_small = weights.has(&most);
    let block = if is_small { 16 } else { 32 };
    if !r#in.is_multiple_of(block) {
        let message = format!("`{name}` cannot be split into blocks of {block} values");
        return Err(Error::Weight(message));
    }
    let blocks = [experts, out, r#in / block];
    let device = weights.device();
    let (format, codes, scales) = if is_small {
        let shape = [experts, out, r#in / 2];
        let codes = weights.bytes(name, &shape)?;
        let codes = Tensor::from_bytes(&codes, DType::U8, shape, device)?;
        let scales = weights.codes(&scale, &blocks)?.cast(DType::F32)?;
        // Each expert has one more factor.
        let most = weights.tensor_as(&most, &[experts], DType::F32)?;
        let steps = weights.number(&format!("{name}_outer_scale_denominator"))?;
        let factors = nn::affine(&most, steps.recip(), 0.0)?.reshape([experts, 1, 1])?;
        (Format::F4E2M1, codes, mul(&scales, &factors)?)
    } else {
        let codes = weights.codes(name, &[experts, out, r#in])?;
        // The file has only the exponent, in the same form as in an `F32`.
        let scales = weights.bytes(&scale, &blocks)?.into_iter();
        let scales = scales.map(|scale| f32::from_bits(u32::from(scale) << 23));
        let scales = Tensor::from_slice(&scales.collect::<Vec<_>>(), blocks, device)?;
        (Format::F8E4M3, codes, scales)
    };
    let scales = sort(scales)?.cast(weights.dtype())?;
    Ok(Quantized::new(format, sort(codes)?, scales, [1, block])?
        .prepare()?
        .into())
}
