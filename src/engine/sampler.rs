//! Chooses tokens, on the device. So the next step can use them before the
//! engine knows what they are.

use nn::{
    DType, Tensor, add, affine, argmax, cat, clamp, embedding, gather, matmul, mul, softmax, sub,
    top_k,
};

use super::request::Sampling;

/// One token to choose.
#[derive(Debug, Clone, Copy)]
pub struct Draw {
    pub sampling: Sampling,
    /// Which token of the request this is, from 0
    pub number: usize,
}

impl Draw {
    /// A number from 0 up to 1, always the same for the same seed and token.
    fn chance(&self) -> f32 {
        // SplitMix64
        let step = (self.number as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut x = self.sampling.seed.wrapping_add(step);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 41) as f32 / (1 << 23) as f32
    }
}

/// More candidates than this are not worth a table of their own.
const FEW: usize = 1024;

/// Makes the tokens `seen` less likely in `scores`, which is one row. A token that is there
/// several times counts once.
pub fn penalize(scores: &Tensor, seen: &Tensor, penalty: f32) -> nn::Result<()> {
    let count = seen.len();
    let values = gather(scores, &seen.reshape([1, count])?)?;
    // Both make a score smaller: dividing what is above 0, and multiplying the rest.
    let above = affine(&clamp(&values, 0.0, f32::INFINITY)?, 1.0 / penalty, 0.0)?;
    let below = affine(&clamp(&values, f32::NEG_INFINITY, 0.0)?, penalty, 0.0)?;
    scores.index_copy(1, seen, &add(&above, &below)?)
}

/// The chosen token for each row of `scores`, as `I32`.
pub fn sample(scores: &Tensor, draws: &[Draw]) -> nn::Result<Tensor> {
    let vocabulary = scores.shape()[1];
    let best = || argmax(scores);
    if draws.iter().all(|draw| draw.sampling.is_greedy()) {
        return best();
    }
    // How many candidates each row needs. The best tokens are found faster if there
    // are few.
    let candidates = |draw: &Draw| match draw.sampling {
        sampling if sampling.is_greedy() => 0,
        Sampling { top_k: k, .. } if 0 < k && k <= FEW => FEW.min(vocabulary),
        Sampling {
            top_k: 0, top_p, ..
        } if top_p >= 1.0 => usize::MAX,
        _ => vocabulary,
    };
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (row, draw) in draws.iter().enumerate() {
        let count = candidates(draw);
        match groups.iter_mut().find(|(known, _)| *known == count) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((count, vec![row])),
        }
    }
    if let [(count, _)] = groups[..] {
        return choose(scores, draws, count);
    }
    let chosen = best()?;
    for (count, rows) in groups.into_iter().filter(|(count, _)| *count > 0) {
        let draws: Vec<_> = rows.iter().map(|&row| draws[row]).collect();
        let rows: Vec<_> = rows.into_iter().map(|row| row as i32).collect();
        let rows = Tensor::from_slice(&rows, [rows.len()], scores.device())?;
        let tokens = choose(&embedding(&rows, scores)?, &draws, count)?;
        chosen.index_copy(0, &rows, &tokens)?;
    }
    Ok(chosen)
}

/// Chooses among the `count` most likely tokens. More than there are means that the
/// order does not matter.
fn choose(scores: &Tensor, draws: &[Draw], count: usize) -> nn::Result<Tensor> {
    let (device, rows) = (scores.device(), draws.len());
    let column = |value: &dyn Fn(&Draw) -> f32| {
        let values: Vec<_> = draws.iter().map(value).collect();
        Tensor::from_slice(&values, [rows, 1], device)
    };
    let scale = column(&|draw| 1.0 / draw.sampling.temperature)?;
    let scores = mul(&scores.cast(DType::F32)?, &scale)?;
    let chance = column(&Draw::chance)?;

    let vocabulary = scores.shape()[1];
    // Leaves out what is too unlikely next to the best token.
    let likely = |shares: &Tensor| -> nn::Result<Tensor> {
        if draws.iter().all(|draw| draw.sampling.min_p == 0.0) {
            return Ok(shares.clone());
        }
        let (best, _) = top_k(shares, 1)?;
        // Shares are not exact.
        let least = mul(&best, &column(&|draw| draw.sampling.min_p * (1.0 - 1e-6))?)?;
        mul(shares, &is_above(shares, &least)?)
    };
    if count > vocabulary {
        let sums = running_sum(&likely(&softmax(&scores)?)?)?;
        let total = sums.slice(1, vocabulary - 1..vocabulary)?;
        return first_above(&sums, &mul(&total, &chance)?);
    }

    // Too few candidates in `top_k` don't have to be cut off here. The sum up to
    // the last one that counts is what matters.
    let largest = draws.iter().map(|draw| match draw.sampling.top_k {
        0 => count,
        k => k.min(count),
    });
    let largest: Vec<_> = largest.collect();
    let count = largest.iter().copied().max().unwrap_or(count);
    let (scores, tokens) = top_k(&scores, count)?;
    let shares = softmax(&scores)?;
    let sums = running_sum(&shares)?;
    let ends: Vec<_> = largest.iter().map(|&k| k as i32 - 1).collect();
    let ends = Tensor::from_slice(&ends, [rows, 1], device)?;
    let limit = mul(
        &gather(&sums, &ends)?,
        &column(&|draw| draw.sampling.top_p)?,
    )?;
    // The token that reaches the limit still counts. Sums are not exact.
    let last = first_above(&sums, &affine(&limit, 1.0, -1e-6)?)?.reshape([rows, 1])?;
    let sums = running_sum(&likely(&shares)?)?;
    let total = gather(&sums, &last)?;
    let place = first_above(&sums, &mul(&total, &chance)?)?;
    // `gather` takes floats, which can hold every token exactly.
    let tokens = gather(&tokens.cast(DType::F32)?, &place.reshape([rows, 1])?)?;
    tokens.reshape([rows])?.cast(DType::I32)
}

/// 1 for each value above the `limit` of its row, and 0 for the others.
fn is_above(x: &Tensor, limit: &Tensor) -> nn::Result<Tensor> {
    clamp(&affine(&sub(x, limit)?, 1e30, 0.0)?, 0.0, 1.0)
}

/// The first column of each row with a value above `limit`.
fn first_above(x: &Tensor, limit: &Tensor) -> nn::Result<Tensor> {
    // The first of the largest values wins.
    argmax(&is_above(x, limit)?)
}

/// The sum of each value and all before it in its row.
fn running_sum(x: &Tensor) -> nn::Result<Tensor> {
    let [rows, columns] = [x.shape()[0], x.shape()[1]];
    // In two levels: inside of blocks, and over the sums of the blocks. This is
    // fast and more exact than adding one value after the other.
    let size = columns.isqrt().max(1);
    let size = if size * size < columns {
        size + 1
    } else {
        size
    };
    let mut triangle = vec![0.0f32; size * size];
    for (at, value) in triangle.iter_mut().enumerate() {
        *value = f32::from(at / size <= at % size);
    }
    let triangle = Tensor::from_slice(&triangle, [size, size], x.device())?;
    let padded = if size * size > columns {
        let zeros = [rows, size * size - columns];
        &cat(&[x, &Tensor::zeros(zeros, x.dtype(), x.device())?], 1)?
    } else {
        x
    };
    let inside = matmul(&padded.reshape([rows * size, size])?, &triangle)?;
    let inside = inside.reshape([rows, size, size])?;
    let blocks = inside.slice(2, size - 1..size)?.reshape([rows, size])?;
    let before = sub(&matmul(&blocks, &triangle)?, &blocks)?;
    let sums = add(&inside, &before.reshape([rows, size, 1])?)?;
    sums.reshape([rows, size * size])?.slice(1, 0..columns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nn::Device;

    fn draw(temperature: f32, top_k: usize, [top_p, min_p]: [f32; 2], number: usize) -> Draw {
        let seed = 7;
        let sampling = Sampling {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty: 1.0,
            seed,
        };
        Draw { sampling, number }
    }

    /// The straightforward way, one row at a time.
    fn slow(scores: &[f32], draw: &Draw) -> i32 {
        let Sampling {
            temperature,
            top_k,
            top_p,
            min_p,
            ..
        } = draw.sampling;
        let mut order: Vec<_> = (0..scores.len()).collect();
        let is_sorted = top_k > 0 || top_p < 1.0;
        if is_sorted || temperature == 0.0 {
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        }
        if temperature == 0.0 {
            return order[0] as i32;
        }
        if top_k > 0 {
            order.truncate(top_k);
        }
        let largest = scores.iter().copied().fold(f32::MIN, f32::max);
        let weight = |&token: &usize| f64::from((scores[token] - largest) / temperature).exp();
        let total: f64 = order.iter().map(weight).sum();
        let mut sum = 0.0;
        let kept = order.iter().position(|token| {
            sum += weight(token);
            sum >= total * (f64::from(top_p) - 1e-6)
        });
        order.truncate(kept.map_or(order.len(), |last| last + 1));
        order.retain(|token| weight(token) >= f64::from(min_p) * (1.0 - 1e-6));
        let limit = order.iter().map(weight).sum::<f64>() * f64::from(draw.chance());
        let mut sum = 0.0;
        let chosen = order.iter().find(|token| {
            sum += weight(token);
            sum > limit
        });
        *chosen.unwrap_or(&order[0]) as i32
    }

    fn devices() -> Vec<Device> {
        let best = Device::best();
        if best == Device::cpu() {
            vec![best]
        } else {
            vec![best, Device::cpu()]
        }
    }

    #[test]
    fn chooses_like_the_slow_way() {
        for vocabulary in [1, 7, 100, 1500] {
            let settings = [
                (0.0, 0, 1.0, 0.0),
                (1.0, 0, 1.0, 0.0),
                (0.7, 5, 1.0, 0.0),
                (1.3, 0, 0.9, 0.0),
                (0.9, 20, 0.5, 0.0),
                (0.5, 1200, 0.95, 0.0),
                (1.0, 1, 1.0, 0.0),
                (1.0, 0, 1e-9, 0.0),
                (1.0, 0, 1.0, 0.1),
                (0.8, 50, 0.9, 0.3),
                (1.2, 0, 0.8, 0.02),
            ];
            let draws: Vec<_> = (0..200)
                .map(|number| {
                    let (temperature, top_k, top_p, min_p) = settings[number % settings.len()];
                    draw(temperature, top_k, [top_p, min_p], number)
                })
                .collect();
            // Every score is different, so the order is clear.
            let count = draws.len() * vocabulary;
            let scores = (0..count).map(|i| (i * 7919 % 104_729) as f32 / 104_729.0 * 9.0);
            let scores: Vec<_> = scores.collect();
            let rows = scores.chunks(vocabulary);
            let expected: Vec<_> = rows
                .zip(&draws)
                .map(|(row, draw)| slow(row, draw))
                .collect();
            for device in devices() {
                let shape = [draws.len(), vocabulary];
                let scores = Tensor::from_slice(&scores, shape, &device).unwrap();
                let all = sample(&scores, &draws).unwrap().to_vec::<i32>().unwrap();
                assert_eq!(all, expected, "{vocabulary} on {device}");
                // Each row alone gives the same.
                for (row, draw) in draws.iter().enumerate().take(16) {
                    let scores = scores.slice(0, row..row + 1).unwrap();
                    let one = sample(&scores, &[*draw]).unwrap().to_vec::<i32>().unwrap();
                    assert_eq!(one, expected[row..=row], "{vocabulary} on {device}");
                }
            }
        }
    }

    #[test]
    fn repeats_less() {
        for device in devices() {
            let scores = [2.0f32, -2.0, 1.0, 0.0, 4.0, -1.0, 3.0, 5.0];
            let scores = Tensor::from_slice(&scores, [2, 4], &device).unwrap();
            let seen = Tensor::from_slice(&[1, 0, 3, 0], [4], &device).unwrap();
            penalize(&scores.slice(0, 0..1).unwrap(), &seen, 2.0).unwrap();
            let expected = [1.0, -4.0, 1.0, 0.0, 4.0, -1.0, 3.0, 5.0];
            assert_eq!(scores.to_vec::<f32>().unwrap(), expected, "{device}");
        }
    }

    #[test]
    fn follows_the_probabilities() {
        // 10%, 20%, 30% and 40%
        let scores = [0.1f32, 0.2, 0.3, 0.4].map(f32::ln).repeat(10_000);
        let scores = Tensor::from_slice(&scores, [10_000, 4], &Device::cpu()).unwrap();
        let count = |top_k, top_p, min_p| {
            let draws: Vec<_> = (0..10_000)
                .map(|i| draw(1.0, top_k, [top_p, min_p], i))
                .collect();
            let mut counts = [0i32; 4];
            for token in sample(&scores, &draws).unwrap().to_vec::<i32>().unwrap() {
                counts[token as usize] += 1;
            }
            counts
        };
        let close = |counts: [i32; 4], expected: [i32; 4]| {
            let differences = counts.iter().zip(expected).map(|(a, b)| (a - b).abs());
            assert!(
                differences.max() < Some(150),
                "{counts:?}, not {expected:?}"
            );
        };
        close(count(0, 1.0, 0.0), [1000, 2000, 3000, 4000]);
        close(count(2, 1.0, 0.0), [0, 0, 4286, 5714]);
        // The third token is needed to reach 75%.
        close(count(0, 0.75, 0.0), [0, 2222, 3333, 4444]);
        // 20% is half of 40%.
        close(count(0, 1.0, 0.45), [0, 2222, 3333, 4444]);
        close(count(0, 0.95, 0.6), [0, 0, 4286, 5714]);
    }
}
