use std::f32::consts::TAU;

use nn::{DType, Tensor, add, affine, rope, sub};

/// As many steps as `F32` can count
const STEPS: f32 = (1 << 24) as f32;

/// The cosine and the sine of some `F32` angles, which are numbers of full turns.
///
/// `nn` has only [`rope`], which turns pairs of values by a whole number of steps. With very
/// small steps, it turns the pair 1 and 0 into the cosine and the sine of any angle.
pub(crate) fn cos_sin(turns: &Tensor) -> nn::Result<[Tensor; 2]> {
    let (shape, count, device) = (turns.shape().to_vec(), turns.len(), turns.device());
    // Whole turns change nothing.
    let whole = turns.cast(DType::I32)?.cast(DType::F32)?;
    let steps = affine(&sub(turns, &whole)?, STEPS, 0.0)?;
    let steps = steps.cast(DType::I32)?.reshape([count])?;
    let pair = Tensor::from_slice(&[1.0_f32, 0.0], [1, 1, 1, 2], device)?;
    let pairs = add(&Tensor::zeros([1, 1, count, 2], DType::F32, device)?, &pair)?;
    let found = rope(
        &pairs,
        &steps,
        &Tensor::from_slice(&[TAU / STEPS], [1], device)?,
    )?;
    let one = |which: usize| found.slice(3, which..which + 1)?.reshape(shape.clone());
    Ok([one(0)?, one(1)?])
}

#[cfg(test)]
mod tests {
    use nn::{Device, Tensor};

    use super::cos_sin;

    #[test]
    fn finds_cosines_and_sines() -> nn::Result<()> {
        let turns = [0.0_f32, 0.001, 0.25, -0.1, 3.4, -7.75];
        let found = cos_sin(&Tensor::from_slice(&turns, [2, 3], &Device::cpu())?)?;
        let right: [fn(f64) -> f64; 2] = [f64::cos, f64::sin];
        for (found, right) in found.iter().zip(right) {
            assert_eq!(found.shape(), [2, 3]);
            for (found, turns) in found.to_vec::<f32>()?.iter().zip(turns) {
                let right = right(f64::from(turns) * std::f64::consts::TAU);
                assert!((f64::from(*found) - right).abs() < 2e-6, "{found} {right}");
            }
        }
        Ok(())
    }
}
