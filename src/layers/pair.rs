use nn::{
    DType, Device, Tensor, add, affine, embedding, gather, masked_fill, mul, relu, softmax, sub,
    top_k,
};

use crate::Result;

/// Chooses two experts, one after the other, as Microsoft's Phi does it. Each one gets its
/// share among the experts that come close to it. The shares do not add up to 1.
pub(crate) struct Pair {
    /// How far a score can be below the best one, as a part of the larger of the two
    limit: f32,
    /// A row for each expert, which takes it out of the choice
    without: Tensor,
}

impl Pair {
    pub fn new(count: usize, limit: f32, device: &Device) -> Result<Self> {
        let mut without = vec![0.0_f32; count * count];
        for expert in 0..count {
            without[expert * count + expert] = f32::NEG_INFINITY;
        }
        Ok(Self {
            limit,
            without: Tensor::from_slice(&without, [count, count], device)?,
        })
    }

    /// The experts for each row of `scores`, and their shares.
    pub fn forward(&self, scores: &Tensor) -> nn::Result<(Tensor, Tensor)> {
        let (best, experts) = top_k(scores, 2)?;
        let first = self.share(scores, scores, &best, &experts, 0)?;
        let rows = scores.shape()[0];
        let chosen = experts.slice(1, 0..1)?.reshape([rows])?;
        let rest = add(scores, &embedding(&chosen, &self.without)?)?;
        let second = self.share(scores, &rest, &best, &experts, 1)?;
        Ok((experts, nn::cat(&[&first, &second], 1)?))
    }

    /// The share of one of the two among the experts in `rest`.
    fn share(
        &self,
        scores: &Tensor,
        rest: &Tensor,
        best: &Tensor,
        experts: &Tensor,
        index: usize,
    ) -> nn::Result<Tensor> {
        let best = best.slice(1, index..index + 1)?;
        let below = sub(&best, scores)?;
        let size = add(&relu(scores)?, &relu(&affine(scores, -1.0, 0.0)?)?)?;
        // Too far for both of them is too far for the larger one.
        let is_far = |size: &Tensor| {
            let more = sub(&below, &affine(size, self.limit, 0.0)?)?;
            relu(&more)?.cast(DType::Bool)?.cast(DType::F32)
        };
        let is_far = mul(&is_far(&size)?, &is_far(&best)?)?.cast(DType::Bool)?;
        let shares = softmax(&masked_fill(rest, &is_far, f32::NEG_INFINITY)?)?;
        gather(&shares, &experts.slice(1, index..index + 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formula from Microsoft's code, with plain numbers.
    fn expected(scores: &[f32], limit: f32) -> [(usize, f32); 2] {
        let mut taken = None;
        [0, 1].map(|_| {
            let rest = |&expert: &usize| Some(expert) != taken;
            let experts = || (0..scores.len()).filter(rest);
            let best = experts().max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            let best = best.unwrap();
            let is_near = |&expert: &usize| {
                let size = scores[expert].abs().max(scores[best]);
                (scores[best] - scores[expert]) / size <= limit
            };
            let all: f32 = experts().filter(is_near).map(|i| scores[i].exp()).sum();
            taken = Some(best);
            (best, scores[best].exp() / all)
        })
    }

    #[test]
    fn a_pair_is_chosen_one_after_the_other() {
        let rows = [
            [1.0, 0.99, 3.0, 2.98, 2.97, -4.0],
            [-1.0, -1.01, -1.5, -1.005, -9.0, -1.02],
            [0.5, 0.001, 0.499, -0.5, 0.495, 0.494],
        ];
        let device = Device::cpu();
        let limit = 0.02;
        let scores = Tensor::from_slice(&rows.concat(), [3, 6], &device).unwrap();
        let pair = Pair::new(6, limit, &device).unwrap();
        let (experts, shares) = pair.forward(&scores).unwrap();
        let (experts, shares) = (experts.to_vec::<i32>(), shares.to_vec::<f32>());
        let found = experts.unwrap().into_iter().zip(shares.unwrap());
        let expected = rows.iter().flat_map(|row| expected(row, limit));
        for (found, expected) in found.zip(expected) {
            assert_eq!(found.0 as usize, expected.0);
            assert!(
                (found.1 - expected.1).abs() < 1e-5,
                "{found:?} {expected:?}"
            );
        }
    }
}
