use nn::{DType, Linear, Tensor, add, mul, softmax, sum, top_k};

/// Sends each row of `x` to the experts that `router` likes best, and adds up
/// what they give.
///
/// `run` gets one row for each pair of a position and an expert, and the number
/// of the expert as `I32`.
pub(crate) fn mixture(
    x: &Tensor,
    router: &Linear,
    experts_per_token: usize,
    run: impl Fn(&Tensor, &Tensor) -> nn::Result<Tensor>,
) -> nn::Result<Tensor> {
    let (length, hidden, count) = (x.shape()[0], x.shape()[1], experts_per_token);
    let (best, experts) = top_k(&router.forward(x)?, count)?;
    // The shares of the chosen experts add up to 1.
    let shares = softmax(&best.cast(DType::F32)?)?.cast(x.dtype())?;

    // Repeats each row once for each expert.
    let zeros = Tensor::zeros([1, count, 1], x.dtype(), x.device())?;
    let rows = add(&x.reshape([length, 1, hidden])?, &zeros)?;
    let y = run(
        &rows.reshape([length * count, hidden])?,
        &experts.reshape([length * count])?,
    )?;
    let y = y.reshape([length, count, hidden])?;
    sum(&mul(&y, &shares.reshape([length, count, 1])?)?, 1)
}
