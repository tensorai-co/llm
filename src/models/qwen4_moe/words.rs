use nn::{
    DType, Device, Linear, Pages, Tensor, add, affine, causal_conv1d_silu, clamp, div, glu, mul,
    sqrt, sum,
};

use super::config::WordsConfig;
use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, Extra, LayerCache, Per, Room},
    weights::{Table, Weights},
};

/// Gives the layers the tokens themselves.
pub(super) struct Tokens;

impl Extra for Tokens {
    fn forward(&self, tokens: &Tensor, _: &Tensor) -> nn::Result<Tensor> {
        Ok(tokens.clone())
    }

    fn sees_pictures(&self) -> bool {
        true
    }
}

/// A large table has something to say about each group of two or three tokens in a row. The
/// numbers of the tokens decide which rows belong to a group, so many groups share a row.
pub(super) struct Words {
    config: WordsConfig,
    hidden: usize,
    /// One for each token of a group, the last one first
    multipliers: Vec<i64>,
    /// How many rows each part of a result can come from, and where these start
    places: Vec<(i64, i64)>,
    table: Table,
    key: Linear,
    value: Linear,
    /// For the keys, the streams, and what goes into `mixing`
    norms: [AnyNorm; 3],
    /// `[window, streams * hidden]`
    mixing: Tensor,
    device: Device,
    dtype: DType,
}

/// Which rows of the table belong to the token after `before`, which starts with the nearest
/// one
fn places(
    token: i32,
    before: &[i32],
    multipliers: &[i64],
    places: &[(i64, i64)],
) -> impl Iterator<Item = usize> {
    let times = |token: i32, by: i64| i64::from(token).wrapping_mul(by);
    let each = places.len() / before.len();
    let mut mixed = times(token, multipliers[0]);
    let mut rows = Vec::with_capacity(places.len());
    for ((&token, &by), places) in before
        .iter()
        .zip(&multipliers[1..])
        .zip(places.chunks(each))
    {
        mixed ^= times(token, by);
        let row = |&(size, start): &(i64, i64)| (mixed.rem_euclid(size) + start) as usize;
        rows.extend(places.iter().map(row));
    }
    rows.into_iter()
}

impl Words {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: WordsConfig,
        streams: usize,
        (hidden, norm): (usize, Norm),
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let all = streams * hidden;
        let numbers = |part: &str, count| {
            let name = name(&format!("ple_embedding.{part}"));
            weights.whole_numbers(&name, count)
        };
        let count = (config.longest - 1) * config.each;
        let sizes = numbers("ngram_heads_vocab_sizes", count)?;
        let starts = numbers("ngram_heads_offsets", count)?;
        let places: Vec<_> = sizes.into_iter().zip(starts).collect();
        let end = places
            .iter()
            .map(|(size, start)| size.saturating_add(*start));
        let rows = (end.max().unwrap_or(0) as usize).next_multiple_of(config.multiple);
        if places.iter().any(|&(size, start)| size < 1 || start < 0) {
            let message = "the table of word groups has parts without rows";
            return Err(Error::Weight(message.into()));
        }
        let norm = Norm {
            groups: streams,
            ..norm
        };
        let norm = |part| weights.norm(&name(part), all, norm);
        // The layer skips tokens, which is the same as weights of 0 between the others.
        let plain = weights.convolution(&[(name("conv1d"), all)], config.window)?;
        let window = (config.window - 1) * config.longest + 1;
        let mixing = Tensor::zeros([window, all], weights.dtype(), weights.device())?;
        for row in 0..config.window {
            let to = row * config.longest;
            let to = mixing.slice(0, to..to + 1)?;
            to.copy_from(&plain.slice(0, row..row + 1)?)?;
        }
        let table = name("ple_embedding.ngram_embedding");
        let size = [rows, config.size / count];
        Ok(Self {
            hidden,
            multipliers: numbers("layer_multipliers", config.longest)?,
            places,
            table: weights.table(&table, size, config.parts)?,
            key: weights.linear(&name("key_proj"), all, config.size, false)?,
            value: weights.linear(&name("value_proj"), hidden, config.size, false)?,
            norms: [norm("norm_key")?, norm("norm_query")?, norm("norm_conv")?],
            mixing,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    /// What the table has for each new token. `last` has the last tokens of each sequence, and
    /// gets the new ones.
    fn look_up(&self, tokens: &Tensor, pages: &Pages, last: &Tensor) -> nn::Result<Tensor> {
        let tokens = tokens.to_vec::<i32>()?;
        let end = self.config.end;
        let kept = self.config.longest - 1;
        let mut rows = Vec::with_capacity(tokens.len() * self.places.len());
        let mut start = 0;
        for sequence in pages.sequences().iter().filter(|sequence| sequence.new > 0) {
            let state = last.slice(0, sequence.state..sequence.state + 1)?;
            // The nearest one is the last.
            let mut before = match sequence.cached {
                0 => vec![end; kept],
                _ => state.to_vec::<i32>()?,
            };
            before.extend(&tokens[start..start + sequence.new]);
            start += sequence.new;
            for at in kept..before.len() {
                // A group does not go beyond the end of an earlier text.
                let (mut near, mut is_over) = (Vec::with_capacity(kept), false);
                for &token in before[at - kept..at].iter().rev() {
                    is_over |= token == end;
                    near.push(if is_over { end } else { token });
                }
                rows.extend(places(before[at], &near, &self.multipliers, &self.places));
            }
            let new = &before[before.len() - kept..];
            state.copy_from(&Tensor::from_slice(new, [1, kept], &Device::cpu())?)?;
        }
        let values = self.table.rows(&rows);
        let values = values.map_err(|error| nn::Error::Driver(error.to_string()))?;
        let shape = [tokens.len(), self.config.size];
        Tensor::from_slice(&values, shape, &self.device)?.cast(self.dtype)
    }

    /// Adds something to all streams, which are `[tokens, streams * hidden]`.
    pub fn forward(
        &self,
        all: &Tensor,
        tokens: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
    ) -> nn::Result<Tensor> {
        let (rows, hidden) = (all.shape()[0], self.hidden);
        let streams = all.shape()[1] / hidden;
        let [recent, last] = &cache.parts;
        let found = self.look_up(tokens, pages, last)?;
        let [of_keys, of_streams, before_mixing] = &self.norms;
        let keys = of_keys.forward(&self.key.forward(&found)?)?;
        let match_ = mul(
            &keys.cast(DType::F32)?,
            &of_streams.forward(all)?.cast(DType::F32)?,
        )?;
        let score = sum(&match_.reshape([rows, streams, hidden])?, 2)?;
        let score = affine(&score, (hidden as f32).sqrt().recip(), 0.0)?;
        // The root of its size, with the same sign
        let size = clamp(&sqrt(&mul(&score, &score)?)?, 1e-6, f32::INFINITY)?;
        let gate = div(&score, &sqrt(&size)?)?.reshape([rows, streams, 1])?;
        let value = self.value.forward(&found)?.cast(DType::F32)?;
        let y = glu(&value.reshape([rows, 1, hidden])?, &gate)?;
        let y = y.reshape(all.shape())?.cast(self.dtype)?;
        let near = before_mixing.forward(&y)?;
        let near = causal_conv1d_silu(&near, &self.mixing, recent, pages)?;
        add(all, &add(&y, &near)?)
    }

    /// The last rows before the convolution, and the last tokens. The processor looks at the
    /// tokens.
    pub fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let [window, all] = [0, 1].map(|dim| self.mixing.shape()[dim]);
        let recent = [room.sequences, window - 1, all];
        let last = [room.sequences, self.config.longest - 1];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(last, DType::I32, &Device::cpu())?,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::places;

    #[test]
    fn rows_of_a_group() {
        // 5 * 3 = 15, 15 ^ (2 * 7) = 1, and 1 ^ (4 * 9) = 37
        let found = places(
            5,
            &[2, 4],
            &[3, 7, 9],
            &[(11, 0), (13, 11), (17, 24), (19, 41)],
        );
        assert_eq!(found.collect::<Vec<_>>(), [1, 12, 27, 59]);
    }
}
