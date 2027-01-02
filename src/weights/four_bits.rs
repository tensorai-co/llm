use nn::{DType, Device, Format, Quantized, Tensor};

use crate::Result;

/// How many values share a scale in [`four_bits`]
pub(crate) const BLOCK: usize = 32;

/// One matrix for each expert, as `[experts, out, in]`, in MXFP4: 4-bit floats in blocks, each
/// with a power of two as its scale. Each byte of the first list has two values, and the lower
/// half comes first. `sort` can change the order of the rows.
pub(crate) fn four_bits(
    [codes, scales]: [&[u8]; 2],
    [experts, out, r#in]: [usize; 3],
    device: &Device,
    sort: impl Fn(Tensor) -> nn::Result<Tensor>,
) -> Result<Quantized> {
    let codes = Tensor::from_bytes(codes, DType::U8, [experts, out, r#in / 2], device)?;
    // Files have only the exponent, in the same form as in an `F32`.
    let scales = scales
        .iter()
        .map(|&scale| f32::from_bits(u32::from(scale) << 23));
    let scales: Vec<_> = scales.collect();
    // Powers of two are exact in `BF16`, too.
    let scales = Tensor::from_slice(&scales, [experts, out, r#in / BLOCK], device)?;
    let (codes, scales) = (sort(codes)?, sort(scales.cast(DType::BF16)?)?);
    Ok(Quantized::new(Format::F4E2M1, codes, scales, [1, BLOCK])?.prepare()?)
}
