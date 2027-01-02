use nn::{Quantized, Tensor};

use crate::{
    Error, Result,
    weights::{BLOCK, Weights, four_bits},
};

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
    let scales = weights.bytes(&format!("{name}_scales"), &[experts, out, blocks])?;
    four_bits(
        [&codes, &scales],
        [experts, out, r#in],
        weights.device(),
        sort,
    )
}
