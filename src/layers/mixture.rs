use nn::{DType, Tensor, add, embedding, mul, softmax, sum, top_k};

/// Sends each row of `x` to the experts with the best `scores`, and adds up what they
/// give. `factors` has one more factor for each expert, as `[experts, 1]`.
///
/// `run` gets one row for each pair of a position and an expert, and the number
/// of the expert as `I32`.
pub(crate) fn mixture(
    x: &Tensor,
    scores: &Tensor,
    experts_per_token: usize,
    factors: Option<&Tensor>,
    run: impl Fn(&Tensor, &Tensor) -> nn::Result<Tensor>,
) -> nn::Result<Tensor> {
    let (length, count) = (x.shape()[0], experts_per_token);
    let (best, experts) = top_k(scores, count)?;
    // The shares of the chosen experts add up to 1.
    let mut shares = softmax(&best.cast(DType::F32)?)?;
    if let Some(factors) = factors {
        let factors = embedding(&experts, &factors.cast(DType::F32)?)?;
        shares = mul(&shares, &factors.reshape([length, count])?)?;
    }
    share_out(x, &experts, &shares, run)
}

/// Sends each row of `x` to its `experts`, and adds up what they give, multiplied with
/// their `shares`. Both are `[rows, experts for each]`.
pub(crate) fn share_out(
    x: &Tensor,
    experts: &Tensor,
    shares: &Tensor,
    run: impl Fn(&Tensor, &Tensor) -> nn::Result<Tensor>,
) -> nn::Result<Tensor> {
    let (length, hidden, count) = (x.shape()[0], x.shape()[1], experts.shape()[1]);
    let shares = shares.cast(x.dtype())?;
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
