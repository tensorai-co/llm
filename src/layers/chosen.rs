use std::ops::Range;

use nn::{
    DType, Device, Pages, Sequence, Tensor, affine, argsort, cat, embedding, masked_fill, relu,
};

/// Chooses which groups of earlier tokens each new token sees, so that attention does not have to
/// read all of a long text.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Chooser {
    /// How many tokens are in a group
    pub size: usize,
    /// How many groups a token can see, besides the one it is in if that is not complete
    pub most: usize,
}

/// A list of numbers for the device
pub(crate) fn list(values: impl Iterator<Item = usize>, device: &Device) -> nn::Result<Tensor> {
    let values: Vec<_> = values.map(|value| value as i32).collect();
    Tensor::from_slice(&values, [values.len()], device)
}

fn all_true(rows: usize, columns: usize, device: &Device) -> nn::Result<Tensor> {
    let zeros = Tensor::zeros([rows, columns], DType::F32, device)?;
    affine(&zeros, 0.0, 1.0)?.cast(DType::Bool)
}

fn used(pages: &Pages) -> impl Iterator<Item = &Sequence> {
    pages.sequences().iter().filter(|sequence| sequence.new > 0)
}

impl Chooser {
    /// Where a token of a sequence is in the cache
    pub fn slot(sequence: &Sequence, page_length: usize, position: usize) -> usize {
        sequence.pages[position / page_length] * page_length + position % page_length
    }

    /// How many groups of a sequence are complete after this step
    fn complete(self, sequence: &Sequence) -> usize {
        (sequence.cached + sequence.new) / self.size
    }

    /// Whether a sequence has more groups than its tokens can see.
    pub fn is_needed(self, pages: &Pages) -> bool {
        used(pages).any(|sequence| self.complete(sequence) > self.most)
    }

    /// For [`nn::AttentionOptions::chosen`], if it [`is_needed`](Self::is_needed).
    ///
    /// `keys` has a row for each group in the cache. `score` gets the numbers of some new tokens
    /// and the keys of one sequence in `F32`, and returns `[tokens, keys]`.
    pub fn choose(
        self,
        pages: &Pages,
        keys: &Tensor,
        score: impl Fn(Range<usize>, &Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Option<(Tensor, usize)>> {
        if !self.is_needed(pages) {
            return Ok(None);
        }
        let device = keys.device();
        let groups = used(pages).map(|sequence| self.complete(sequence));
        let groups = groups.max().unwrap_or(0);
        let mut rows = Vec::new();
        let mut start = 0;
        for sequence in used(pages) {
            let count = self.complete(sequence);
            if count <= self.most {
                rows.push(all_true(sequence.new, groups, device)?);
            } else {
                let score = |rows: Range<usize>, keys: &Tensor| {
                    score(start + rows.start..start + rows.end, keys)
                };
                let chosen = self.best(sequence, pages.page_length(), keys, score)?;
                rows.push(match groups - count {
                    0 => chosen,
                    more => cat(&[&chosen, &all_true(sequence.new, more, device)?], 1)?,
                });
            }
            start += sequence.new;
        }
        let chosen = cat(&rows.iter().collect::<Vec<_>>(), 0)?;
        Ok(Some((chosen, self.size)))
    }

    /// The groups with the best scores for each new token of one sequence, as `[new, groups]`.
    fn best(
        self,
        sequence: &Sequence,
        page_length: usize,
        keys: &Tensor,
        score: impl Fn(Range<usize>, &Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        /// Scores at a time. Sorting needs a lot of memory for each.
        const MOST: usize = 1 << 24;
        let Self { size, most } = self;
        let device = keys.device();
        let Sequence { cached, new, .. } = *sequence;
        let groups = self.complete(sequence);
        let slots = (0..groups).map(|group| Self::slot(sequence, page_length, group * size) / size);
        let keys = embedding(&list(slots, device)?, keys)?.cast(DType::F32)?;
        let mut all = Vec::new();
        let step = (MOST / groups).max(1);
        for start in (0..new).step_by(step) {
            let rows = start..new.min(start + step);
            let count = rows.len();
            let scores = score(rows.clone(), &keys)?;
            // Groups that are not complete at a token. It sees all of the one that it is in, and
            // none of the later ones. All groups of earlier steps are complete.
            let first = cached / size;
            let is_open: Vec<_> = rows
                .flat_map(|row| {
                    let complete = (cached + row + 1) / size;
                    (first..groups).map(move |group| group >= complete)
                })
                .collect();
            let has_open = is_open.contains(&true);
            let is_open = Tensor::from_slice(&is_open, [count, groups - first], device)?;
            let fill_open = |x: &Tensor, value| -> nn::Result<()> {
                if !has_open {
                    return Ok(());
                }
                let new = x.slice(1, first..groups)?;
                new.copy_from(&masked_fill(&new, &is_open, value)?)
            };
            fill_open(&scores, f32::MIN)?;
            let ranks = argsort(&argsort(&scores, true)?, false)?.cast(DType::F32)?;
            let chosen = relu(&affine(&ranks, -1.0, most as f32 - 0.5)?)?;
            fill_open(&chosen, 1.0)?;
            all.push(chosen.cast(DType::Bool)?);
        }
        cat(&all.iter().collect::<Vec<_>>(), 0)
    }
}
