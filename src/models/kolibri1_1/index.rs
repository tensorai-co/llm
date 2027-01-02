use std::{cell::RefCell, ops::Range};

use nn::{
    DType, Pages, Sequence, Tensor, affine, argsort, cat, embedding, linear, masked_fill, relu,
    round_nvfp4, sum,
};

use crate::layers::{Chooser, list};

/// See [`Index`].
#[derive(Debug, Clone, Copy)]
pub(super) struct IndexConfig {
    /// How many heads of a query look for keys. They only look at those of the first head.
    pub heads: usize,
    /// How many tokens at the beginning everyone sees
    pub first: usize,
    /// The same for the last ones before a token, with itself
    pub last: usize,
    /// How many others it sees
    pub most: usize,
    /// How many tokens are in the best groups
    pub pool: usize,
    /// How many tokens are in a group
    pub size: usize,
}

impl IndexConfig {
    /// How many tokens one can see in all
    pub fn seen(self) -> usize {
        self.first + self.last + self.most
    }
}

/// Finds the earlier tokens that a token should look at, so that attention does not have to see
/// all of a long text. In very long ones, some layers first choose the best groups, and the next
/// layers look only at tokens in these.
pub(super) struct Index {
    config: IndexConfig,
    chooses_groups: bool,
}

/// The new tokens of one sequence
struct New<'a> {
    sequence: &'a Sequence,
    page_length: usize,
    /// `[heads, tokens, size]`
    queries: Tensor,
}

impl New<'_> {
    /// Tokens of the sequence after this step
    fn length(&self) -> usize {
        self.sequence.cached + self.sequence.new
    }

    /// How well `keys` fit the tokens in `rows`, as `[rows, keys]`
    fn scores(&self, rows: Range<usize>, keys: &Tensor) -> nn::Result<Tensor> {
        let &[heads, _, dim] = self.queries.shape() else {
            unreachable!("the queries have three dimensions");
        };
        let (count, all) = (rows.len(), keys.shape()[0]);
        let queries = self.queries.slice(1, rows)?;
        let scores = linear(&queries.reshape([heads * count, dim])?, keys, None)?;
        // The reference also multiplies with a fixed number, which does not change the order.
        sum(&relu(&scores)?.reshape([heads, count, all])?, 0)
    }

    /// Runs `part` for some tokens at a time, because sorting needs a lot of memory for each.
    fn by_part(
        &self,
        columns: usize,
        part: impl Fn(Range<usize>) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        const MOST: usize = 1 << 22;
        let new = self.sequence.new;
        let step = (MOST / columns).max(1);
        let parts = (0..new).step_by(step);
        let parts = parts.map(|start| part(start..new.min(start + step)));
        let parts: Vec<_> = parts.collect::<nn::Result<_>>()?;
        cat(&parts.iter().collect::<Vec<_>>(), 0)
    }
}

/// Puts `value` into the columns from `first` on, where `is_there` says so.
fn fill(
    scores: &Tensor,
    first: usize,
    value: f32,
    rows: Range<usize>,
    is_there: impl Fn(usize, usize) -> bool,
) -> nn::Result<()> {
    let &[count, columns] = scores.shape() else {
        unreachable!("the scores have two dimensions");
    };
    let all = rows.flat_map(|row| (first..columns).map(move |column| (row, column)));
    let mask: Vec<_> = all.map(|(row, column)| is_there(row, column)).collect();
    if !mask.contains(&true) {
        return Ok(());
    }
    let mask = Tensor::from_slice(&mask, [count, columns - first], scores.device())?;
    let part = scores.slice(1, first..columns)?;
    part.copy_from(&masked_fill(&part, &mask, value)?)
}

/// Where a score is one of the best `most` in its row. Of equal ones, the first ones count.
fn best(scores: &Tensor, most: usize) -> nn::Result<Tensor> {
    let ranks = argsort(&argsort(scores, true)?, false)?.cast(DType::F32)?;
    relu(&affine(&ranks, -1.0, most as f32 - 0.5)?)?.cast(DType::Bool)
}

/// Where a score is none of them
fn rest(scores: &Tensor, most: usize) -> nn::Result<Tensor> {
    let ranks = argsort(&argsort(scores, true)?, false)?.cast(DType::F32)?;
    relu(&affine(&ranks, 1.0, 0.5 - most as f32)?)?.cast(DType::Bool)
}

/// The same value everywhere
fn all_of(value: bool, shape: [usize; 2], like: &Tensor) -> nn::Result<Tensor> {
    let zeros = Tensor::zeros(shape, DType::F32, like.device())?;
    affine(&zeros, 0.0, f32::from(u8::from(value)))?.cast(DType::Bool)
}

impl Index {
    pub fn new(config: IndexConfig, chooses_groups: bool) -> Self {
        Self {
            config,
            chooses_groups,
        }
    }

    /// Which tokens each new one sees, as `[new tokens, tokens]`, or nothing if it can see all of
    /// them.
    ///
    /// `queries` is `[1, heads, new tokens, size]`. The keys are those of all tokens, and those of
    /// groups. `left_out` has the groups that earlier layers did not choose, if there are any.
    pub fn choose(
        &self,
        queries: &Tensor,
        pages: &Pages,
        (keys, of_groups): (&Tensor, Option<&Tensor>),
        left_out: &RefCell<Option<Tensor>>,
    ) -> nn::Result<Option<Tensor>> {
        let config = self.config;
        if self.chooses_groups {
            left_out.take();
        }
        let sequences = || pages.sequences().iter().filter(|sequence| sequence.new > 0);
        let longest = sequences().map(|sequence| sequence.cached + sequence.new);
        let longest = longest.max().unwrap_or(0);
        if longest <= config.seen() {
            return Ok(None);
        }
        let &[_, _, length, dim] = queries.shape() else {
            unreachable!("the queries have four dimensions");
        };
        let of_index = queries.slice(1, 0..config.heads)?;
        let of_index = round_nvfp4(&of_index.cast(DType::F32)?)?;
        let of_index = of_index.reshape([config.heads, length, dim])?;
        let mut start = 0;
        let new = sequences().map(|sequence| {
            let rows = start..start + sequence.new;
            start = rows.end;
            let new = New {
                sequence,
                page_length: pages.page_length(),
                queries: of_index.slice(1, rows.clone())?,
            };
            Ok((rows, new))
        });
        let new: Vec<_> = new.collect::<nn::Result<_>>()?;
        let groups = longest.div_ceil(config.size);

        if self.chooses_groups && longest > config.pool {
            let keys = of_groups.expect("these layers have keys of groups");
            let mut all = Vec::new();
            for (rows, new) in &new {
                let own = new.length().div_ceil(config.size);
                let mut parts = Vec::new();
                if new.length() > config.pool {
                    parts.push(self.groups_left_out(new, own, keys)?);
                } else {
                    parts.push(all_of(false, [rows.len(), own], queries)?);
                }
                if own < groups {
                    parts.push(all_of(false, [rows.len(), groups - own], queries)?);
                }
                all.push(cat(&parts.iter().collect::<Vec<_>>(), 1)?);
            }
            let all = cat(&all.iter().collect::<Vec<_>>(), 0)?;
            left_out.replace(Some(all));
        }

        let first_head = [keys.shape()[2], dim];
        let keys = keys.slice(1, 0..1)?.reshape(first_head)?;
        let left_out = left_out.borrow();
        let mut all = Vec::new();
        for (rows, new) in &new {
            let own = new.length().div_ceil(config.size);
            let mut parts = Vec::new();
            if new.length() > config.seen() {
                let left_out = left_out.as_ref().filter(|_| new.length() > config.pool);
                let left_out = left_out.map(|all| all.slice(0, rows.clone())?.slice(1, 0..own));
                parts.push(self.tokens(new, own, &keys, left_out.transpose()?)?);
            } else {
                parts.push(all_of(true, [rows.len(), own * config.size], queries)?);
            }
            if own < groups {
                let more = [rows.len(), (groups - own) * config.size];
                parts.push(all_of(true, more, queries)?);
            }
            all.push(cat(&parts.iter().collect::<Vec<_>>(), 1)?);
        }
        Ok(Some(cat(&all.iter().collect::<Vec<_>>(), 0)?))
    }

    /// The groups of one sequence that are not among the best for each new token, as
    /// `[new, groups]`.
    fn groups_left_out(&self, new: &New, groups: usize, keys: &Tensor) -> nn::Result<Tensor> {
        let size = self.config.size;
        let cached = new.sequence.cached;
        let complete = new.length() / size;
        let slots = (0..groups).map(|group| match group < complete {
            true => Chooser::slot(new.sequence, new.page_length, group * size) / size,
            false => 0, // Its score is replaced.
        });
        let keys = embedding(&list(slots, keys.device())?, keys)?.cast(DType::F32)?;
        new.by_part(groups, |rows| {
            let scores = new.scores(rows.clone(), &keys)?;
            // The group of a token counts as 0 until it is complete, and later ones are not there.
            let first = cached / size;
            let length = |row: usize| cached + row + 1;
            let is_open = |row, group| group >= length(row) / size;
            fill(&scores, first, 0.0, rows.clone(), is_open)?;
            let is_later = |row: usize, group| group >= length(row).div_ceil(size);
            fill(&scores, first, f32::MIN, rows, is_later)?;
            rest(&scores, self.config.pool / size)
        })
    }

    /// The tokens of one sequence that each new token sees, as `[new, groups * size]`.
    fn tokens(
        &self,
        new: &New,
        groups: usize,
        keys: &Tensor,
        left_out: Option<Tensor>,
    ) -> nn::Result<Tensor> {
        let IndexConfig {
            first, last, size, ..
        } = self.config;
        let (length, all, cached) = (new.length(), groups * size, new.sequence.cached);
        let slots = (0..all).map(|position| match position < length {
            true => Chooser::slot(new.sequence, new.page_length, position),
            false => 0, // Its score is replaced.
        });
        let keys = embedding(&list(slots, keys.device())?, keys)?.cast(DType::F32)?;
        new.by_part(all, |rows| {
            let mut scores = new.scores(rows.clone(), &keys)?;
            if let Some(left_out) = &left_out {
                let count = rows.len();
                let left_out = left_out.slice(0, rows.clone())?;
                let left_out = left_out.reshape([count, groups, 1])?;
                let by_group = scores.reshape([count, groups, size])?;
                scores = masked_fill(&by_group, &left_out, f32::MIN)?.reshape([count, all])?;
            }
            let start = scores.slice(1, 0..first)?;
            start.copy_from(&affine(&start, 0.0, f32::MAX)?)?;
            // Where the last ones of the first new token begin
            let near = (cached + 1).saturating_sub(last);
            let is_near = |row, position| position + last > cached + row;
            fill(&scores, near, f32::MAX, rows.clone(), is_near)?;
            let is_later = |row, position| position > cached + row;
            fill(&scores, near, f32::MIN, rows, is_later)?;
            best(&scores, self.config.seen())
        })
    }
}
