use nn::{DType, Format, Quantized, Tensor};

use crate::{Error, Result, weights::Weights};

/// How many values share a scale
const BLOCK: usize = 32;

/// One matrix for each expert, as `[experts, out, in]`, in MXFP4: 4-bit floats
/// in blocks, each with a power of two as its scale.
///
/// If several matrices take turns with their rows in the file, `turns` is how many. Here
/// they are below each other.
pub(super) fn mxfp4(
    weights: &Weights,
    name: &str,
    [experts, out, r#in]: [usize; 3],
    turns: usize,
) -> Result<Quantized> {
    if !r#in.is_multiple_of(BLOCK) {
        let message = format!("`{name}` cannot be split into blocks of {BLOCK} values");
        return Err(Error::Weight(message));
    }
    let blocks = r#in / BLOCK;
    let sort = |x: Tensor| -> nn::Result<Tensor> {
        let width = x.shape()[2];
        let turns = x.reshape([experts, out / turns, turns, width])?;
        turns.transpose(1, 2)?.reshape([experts, out, width])
    };
    let codes = weights.bytes(
        &format!("{name}_blocks"),
        &[experts, out, blocks, BLOCK / 2],
    )?;
    let shape = [experts, out, r#in / 2];
    let codes = Tensor::from_bytes(&codes, DType::U8, shape, weights.device())?;

    let shape = [experts, out, blocks];
    let scales = weights.bytes(&format!("{name}_scales"), &shape)?;
    // The file has only the exponent, in the same form as in an `F32`.
    let scales = scales
        .into_iter()
        .map(|scale| f32::from_bits(u32::from(scale) << 23));
    let scales: Vec<_> = scales.collect();
    // Powers of two are exact in `BF16`, too.
    let scales = Tensor::from_slice(&scales, shape, weights.device())?.cast(DType::BF16)?;
    let block = [1, BLOCK];
    Ok(Quantized::new(Format::F4E2M1, sort(codes)?, sort(scales)?, block)?.prepare()?)
}
