//! Decides which request does what in each step, and hands out cache pages. It
//! only counts, and never touches the device.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use nn::Sequence;

use super::{Finish, request::Request, sampler::Draw};
use crate::image::{Patches, Placed, position};

/// How much fits.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub page_length: usize,
    pub pages: usize,
    /// Tokens in one step, for all requests together
    pub step_tokens: usize,
    /// Requests that run at the same time
    pub sequences: usize,
    /// Whether each prompt has to be in one step. Then everything after it comes one token at
    /// a time.
    pub whole_prompts: bool,
}

/// A request on its way.
struct Active {
    request: Request,
    /// The tokens after the prompt are in `request.tokens` too.
    prompt: usize,
    /// How many tokens there can be, with the prompt
    end: usize,
    /// How many tokens are in the cache
    cached: usize,
    /// How many tokens were chosen that are not known yet. There is one between two
    /// steps, and two after planning the next one.
    pending: usize,
    pages: Vec<usize>,
    /// The slot of its state
    state: usize,
}

impl Active {
    /// With the tokens that are not known yet.
    fn length(&self) -> usize {
        self.request.tokens.len() + self.pending
    }

    /// How many tokens the model still has to read before it can go on.
    fn unread(&self) -> usize {
        // Nothing comes after the last token, so nobody has to read it.
        if self.length() >= self.end {
            return 0;
        }
        self.length() - self.cached
    }

    /// How many of the next `new` tokens it can read in one step. If the parts of a picture see
    /// each other, they have to be in the same one.
    fn whole_pictures(&self, new: usize) -> usize {
        let end = self.cached + new;
        let is_cut =
            |picture: &&Placed| picture.sees_ahead && picture.start < end && end < picture.end();
        let cut = self.request.pictures.iter().find(is_cut);
        cut.map_or(new, |picture| picture.start.saturating_sub(self.cached))
    }
}

/// One step of the model, for some of the requests.
#[derive(Debug, Default)]
pub struct Step {
    /// The new tokens of all sequences, one sequence after the other
    pub tokens: Vec<u32>,
    pub sequences: Vec<Sequence>,
    /// Places in `tokens` that get a result of the step before, and which one
    pub follow: Vec<(usize, usize)>,
    /// Which sequences get a new token
    pub choices: Vec<Choice>,
    /// Which of `choices` have a repetition penalty, and all tokens before them that
    /// are known. The last one in `tokens` may be missing.
    pub penalties: Vec<(usize, Vec<u32>)>,
    /// Which tokens get a part of a picture instead
    pub looks: Vec<Look>,
    /// Places in `tokens` with another position than usual: the time, row and column
    pub moved: Vec<(usize, [usize; 3])>,
}

/// The part of a picture that a request reads in one step.
#[derive(Debug, Clone)]
pub struct Look {
    pub id: u64,
    /// Which of its pictures
    pub picture: usize,
    pub patches: Arc<Patches>,
    /// The groups of patches that belong to this step
    pub groups: Range<usize>,
    /// Their places in `tokens`
    pub rows: Vec<usize>,
}

impl Look {
    /// Whether the request has read the whole picture after this step.
    pub fn is_last(&self) -> bool {
        self.groups.end == self.patches.groups()
    }
}

/// A token that has to be chosen.
#[derive(Debug, Clone, Copy)]
pub struct Choice {
    pub id: u64,
    /// The place of its scores in `tokens`
    pub row: usize,
    pub draw: Draw,
}

pub struct Scheduler {
    limits: Limits,
    /// Both in the order in which they came
    running: BTreeMap<u64, Active>,
    waiting: BTreeMap<u64, Active>,
    free: Vec<usize>,
    /// Slots for states that nobody has. There is one for each running request.
    free_states: Vec<usize>,
    next: u64,
}

impl Scheduler {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            running: BTreeMap::new(),
            waiting: BTreeMap::new(),
            free: (0..limits.pages).rev().collect(),
            free_states: (0..limits.sequences).rev().collect(),
            next: 0,
        }
    }

    /// Adds a request, which can have `end` tokens at most. All of them have to
    /// fit into the cache.
    pub fn add(&mut self, request: Request, end: usize) -> u64 {
        let id = self.next;
        self.next += 1;
        let active = Active {
            prompt: request.tokens.len(),
            request,
            end,
            cached: 0,
            pending: 0,
            pages: Vec::new(),
            state: 0,
        };
        self.waiting.insert(id, active);
        id
    }

    /// Whether a request still runs or waits.
    pub fn has(&self, id: u64) -> bool {
        self.running.contains_key(&id) || self.waiting.contains_key(&id)
    }

    pub fn is_empty(&self) -> bool {
        self.running.is_empty() && self.waiting.is_empty()
    }

    /// Forgets a request.
    ///
    /// Its pages and its state can be used again at once. A step that is still
    /// running may write to them, but the next user comes after it.
    pub fn remove(&mut self, id: u64) {
        self.waiting.remove(&id);
        if let Some(active) = self.running.remove(&id) {
            self.free.extend(active.pages);
            self.free_states.push(active.state);
        }
    }

    /// Takes a token that was chosen. The request is gone if this was the last.
    /// Does nothing if it was removed in the meantime.
    pub fn accept(&mut self, id: u64, token: u32) -> Option<Finish> {
        let active = match self.running.get_mut(&id) {
            Some(active) => active,
            None => self.waiting.get_mut(&id)?,
        };
        active.request.tokens.push(token);
        active.pending = active.pending.saturating_sub(1);
        let finish = if active.request.stop.contains(&token) {
            Finish::Stop
        } else if active.request.tokens.len() >= active.end {
            Finish::Length
        } else {
            return None;
        };
        self.remove(id);
        Some(finish)
    }

    /// Plans the next step. `previous` has the choices of the step before, if its
    /// results are not known yet.
    pub fn plan(&mut self, previous: &[Choice]) -> Option<Step> {
        // Requests that write need one token each. They come first, so that long
        // prompts don't slow them down. Prompts share the rest.
        let writing = self.running.values().filter(|a| a.unread() == 1).count();
        let mut left = self.limits.step_tokens.saturating_sub(writing);
        let mut step = Step::default();
        let mut full = false;

        let ids: Vec<u64> = self.running.keys().copied().collect();
        for id in ids {
            // An earlier one may have taken its pages.
            let Some(active) = self.running.get(&id) else {
                break;
            };
            let new = match active.unread() {
                0 => 0,
                1 => 1,
                _ if self.limits.whole_prompts => left.min(1),
                unread => active.whole_pictures(unread.min(left)),
            };
            if new == 0 {
                continue;
            }
            if !self.reserve(id, new) {
                full = true;
                break;
            }
            if let Some(active) = self.running.get_mut(&id) {
                if active.unread() > 1 {
                    left -= new;
                }
                step.add(id, active, new, previous);
            }
        }

        while !full && left > 0 && self.running.len() < self.limits.sequences {
            // The whole prompt has to fit, so that it does not stop halfway.
            let Some(first) = self.waiting.first_entry() else {
                break;
            };
            let pages = first.get().length().div_ceil(self.limits.page_length);
            // It may only wait for its last token, which was chosen before it lost
            // its pages.
            if pages > self.free.len() || first.get().unread() == 0 {
                break;
            }
            let prompt = first.get().prompt;
            if self.limits.whole_prompts && prompt > left {
                break;
            }
            // It can have more tokens than its prompt, if it ran before.
            let new = match self.limits.whole_prompts {
                true => prompt,
                false => first.get().whole_pictures(first.get().unread().min(left)),
            };
            if new == 0 {
                break;
            }
            let Some(state) = self.free_states.pop() else {
                break;
            };
            let (id, mut active) = first.remove_entry();
            active.state = state;
            active.pages = self.free.split_off(self.free.len() - pages);
            left -= new;
            step.add(id, &mut active, new, previous);
            self.running.insert(id, active);
        }
        (!step.tokens.is_empty()).then_some(step)
    }

    /// Makes room for `new` more tokens. If there are no free pages, the newest
    /// requests stop and start again later. Returns whether this one can go on.
    fn reserve(&mut self, id: u64, new: usize) -> bool {
        let Some(active) = self.running.get(&id) else {
            return false;
        };
        let pages = (active.cached + new).div_ceil(self.limits.page_length);
        let missing = pages.saturating_sub(active.pages.len());
        while self.free.len() < missing {
            let Some((newest, mut active)) = self.running.pop_last() else {
                return false;
            };
            self.free.append(&mut active.pages);
            self.free_states.push(active.state);
            active.cached = 0;
            self.waiting.insert(newest, active);
            if newest == id {
                return false;
            }
        }
        let pages = self.free.split_off(self.free.len() - missing);
        if let Some(active) = self.running.get_mut(&id) {
            active.pages.extend(pages);
        }
        true
    }
}

impl Step {
    fn add(&mut self, id: u64, active: &mut Active, new: usize, previous: &[Choice]) {
        let end = active.cached + new;
        let known = active.request.tokens.len();
        self.look(id, active, active.cached..end);
        self.tokens
            .extend_from_slice(&active.request.tokens[active.cached..end.min(known)]);
        if end > known {
            // The last step has chosen this token.
            let row = previous.iter().position(|choice| choice.id == id);
            self.follow
                .push((self.tokens.len(), row.unwrap_or_default()));
            self.tokens.push(0);
        }
        let mut add = |places: Range<usize>, sees_ahead| {
            if !places.is_empty() {
                self.sequences.push(Sequence {
                    pages: active.pages.clone(),
                    cached: places.start,
                    new: places.len(),
                    state: active.state,
                    sees_ahead,
                });
            }
        };
        let mut start = active.cached;
        // If they see ahead, pictures are sequences of their own.
        let is_new = |it: &&Placed| it.sees_ahead && it.start >= active.cached && it.end() <= end;
        for picture in active.request.pictures.iter().filter(is_new) {
            add(start..picture.start, false);
            add(picture.start..picture.end(), true);
            start = picture.end();
        }
        add(start..end, false);
        active.cached = end;
        if end == active.length() {
            let draw = Draw {
                sampling: active.request.sampling,
                number: end - active.prompt,
            };
            let row = self.tokens.len() - 1;
            if draw.sampling.repetition_penalty != 1.0 {
                let known = active.request.tokens.clone();
                self.penalties.push((self.choices.len(), known));
            }
            self.choices.push(Choice { id, row, draw });
            active.pending += 1;
        }
    }

    /// Adds what is special about pictures, for the next tokens of a request.
    fn look(&mut self, id: u64, active: &Active, places: Range<usize>) {
        let pictures = &active.request.pictures;
        let row = |place: usize| self.tokens.len() + place - places.start;
        for (index, picture) in pictures.iter().enumerate() {
            let both = places.start.max(picture.start)..places.end.min(picture.end());
            let groups = both.filter_map(|place| {
                let [down, right] = picture.group(place)?;
                Some((row(place), down * picture.columns + right))
            });
            let (rows, groups): (Vec<_>, Vec<_>) = groups.unzip();
            if let (Some(first), Some(last)) = (groups.first(), groups.last()) {
                self.looks.push(Look {
                    id,
                    picture: index,
                    patches: picture.patches.clone(),
                    groups: *first..last + 1,
                    rows,
                });
            }
        }
        if pictures.iter().any(|picture| picture.is_spatial) {
            let moved = places.clone().map(|at| (row(at), position(pictures, at)));
            self.moved.extend(moved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next token of a made-up model. It depends on everything before it.
    fn next(tokens: &[u32]) -> u32 {
        let hash = tokens
            .iter()
            .fold(17u32, |hash, &token| hash.wrapping_mul(31) ^ token);
        hash.wrapping_mul(0x9e37_79b9) >> 20
    }

    /// What the device has: a cache that holds the tokens themselves, and a state
    /// that holds how many there were.
    struct Model {
        cache: Vec<u32>,
        states: Vec<usize>,
        page_length: usize,
    }

    impl Model {
        /// Runs a step like a decoder would. It only sees the pages.
        fn run(&mut self, step: &Step, previous: &[u32]) -> Vec<u32> {
            let mut tokens = step.tokens.clone();
            for &(place, row) in &step.follow {
                tokens[place] = previous[row];
            }
            let mut start = 0;
            let mut results = vec![0; tokens.len()];
            for Sequence {
                pages,
                cached,
                new,
                state,
                ..
            } in &step.sequences
            {
                if *cached > 0 {
                    assert_eq!(self.states[*state], *cached, "somebody else used the state");
                }
                self.states[*state] = cached + new;
                let slot = |at: usize| {
                    pages[at / self.page_length] * self.page_length + at % self.page_length
                };
                for i in 0..*new {
                    self.cache[slot(cached + i)] = tokens[start + i];
                }
                let all: Vec<_> = (0..cached + new).map(|at| self.cache[slot(at)]).collect();
                start += new;
                results[start - 1] = next(&all);
            }
            step.choices
                .iter()
                .map(|choice| results[choice.row])
                .collect()
        }
    }

    /// Runs all requests, one step ahead as the engine does. Returns what they
    /// write and how many steps it took.
    fn run(limits: Limits, requests: &[(Vec<u32>, usize)]) -> (Vec<Vec<u32>>, usize) {
        let mut scheduler = Scheduler::new(limits);
        let mut model = Model {
            cache: vec![u32::MAX; limits.pages * limits.page_length],
            states: vec![0; limits.sequences],
            page_length: limits.page_length,
        };
        let mut written = vec![Vec::new(); requests.len()];
        let mut last: Option<(Vec<Choice>, Vec<u32>)> = None;
        let (mut arrived, mut steps) = (0, 0);
        loop {
            // They come one after the other.
            if let Some((prompt, count)) = requests.get(arrived) {
                let id = scheduler.add(Request::new(prompt.clone()), prompt.len() + count);
                assert_eq!(id, arrived as u64);
                arrived += 1;
            }
            let (choices, tokens) = last.as_ref().map_or((&[][..], &[][..]), |(c, t)| (c, t));
            let step = scheduler.plan(choices);
            if let Some(step) = &step {
                steps += 1;
                check(&scheduler, step, limits);
            }
            let next = step.map(|step| {
                let tokens = model.run(&step, tokens);
                (step.choices, tokens)
            });
            let is_last = next.is_none();
            if let Some((choices, tokens)) = std::mem::replace(&mut last, next) {
                for (choice, token) in choices.iter().zip(tokens) {
                    written[choice.id as usize].push(token);
                    scheduler.accept(choice.id, token);
                }
            } else if is_last && arrived == requests.len() {
                assert!(scheduler.is_empty(), "it stopped too early");
                assert_eq!(scheduler.free.len(), limits.pages);
                assert_eq!(scheduler.free_states.len(), limits.sequences);
                return (written, steps);
            }
            assert!(steps < 100_000, "it never ends");
        }
    }

    fn check(scheduler: &Scheduler, step: &Step, limits: Limits) {
        assert!(step.tokens.len() <= limits.step_tokens);
        // Pictures can be sequences of their own.
        let states = step.sequences.iter().map(|s| s.state);
        let states: std::collections::BTreeSet<_> = states.collect();
        assert!(states.len() <= limits.sequences);
        assert_eq!(
            step.sequences.iter().map(|s| s.new).sum::<usize>(),
            step.tokens.len()
        );
        assert!(step.sequences.iter().all(|s| s.new > 0));
        if limits.whole_prompts {
            let prompt = |s: &&Sequence| s.cached == 0;
            let whole = step.sequences.iter().filter(prompt).all(|s| {
                let of_it = |a: &&Active| a.state == s.state;
                let active = scheduler.running.values().find(of_it);
                active.is_some_and(|active| active.prompt == s.new)
            });
            assert!(whole, "a prompt was split");
            assert!(step.sequences.iter().all(|s| s.cached == 0 || s.new == 1));
        }
        // Every page has one owner.
        let running = scheduler.running.values().flat_map(|a| &a.pages);
        let mut pages: Vec<_> = running.chain(&scheduler.free).copied().collect();
        pages.sort_unstable();
        assert_eq!(pages, (0..limits.pages).collect::<Vec<_>>());
        let running = scheduler.running.values().map(|a| a.state);
        let states = running.chain(scheduler.free_states.iter().copied());
        let mut states: Vec<_> = states.collect();
        states.sort_unstable();
        assert_eq!(states, (0..limits.sequences).collect::<Vec<_>>());
    }

    fn expected(requests: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
        let alone = |(prompt, count): &(Vec<u32>, usize)| {
            let mut tokens = prompt.clone();
            for _ in 0..*count {
                tokens.push(next(&tokens));
            }
            tokens.split_off(prompt.len())
        };
        requests.iter().map(alone).collect()
    }

    #[test]
    fn sharing_does_not_change_the_result() {
        let mut seed = 1u32;
        let mut random = |limit: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % limit
        };
        for round in 0..300 {
            let (page_length, sequences) = (1 + random(8), 1 + random(6));
            let limits = Limits {
                page_length,
                sequences,
                pages: 40 / page_length + 1 + random(20),
                step_tokens: sequences + random(20),
                whole_prompts: false,
            };
            let requests: Vec<_> = (0..random(12) + 1)
                .map(|_| {
                    let prompt = (0..1 + random(25)).map(|_| random(4096) as u32).collect();
                    (prompt, 1 + random(15))
                })
                .collect();
            let (written, _) = run(limits, &requests);
            assert_eq!(written, expected(&requests), "round {round}: {limits:?}");
        }
    }

    #[test]
    fn long_prompts_do_not_block_others() {
        let limits = Limits {
            page_length: 16,
            pages: 100,
            step_tokens: 10,
            sequences: 4,
            whole_prompts: false,
        };
        // The first writes 20 tokens while the second reads 200.
        let requests = [(vec![1], 20), (vec![2; 200], 1)];
        let (written, steps) = run(limits, &requests);
        assert_eq!(written, expected(&requests));
        // 9 tokens of the prompt fit next to the first request, then 10.
        assert!(steps <= 23, "{steps}");
    }

    #[test]
    fn whole_prompts_are_never_split() {
        // There are too few pages, so some requests have to start again.
        let limits = Limits {
            page_length: 4,
            pages: 12,
            step_tokens: 30,
            sequences: 4,
            whole_prompts: true,
        };
        let prompt = |i: usize| vec![i as u32; 1 + i * 7 % 20];
        let requests: Vec<_> = (0..20).map(|i| (prompt(i), 1 + i * 5 % 15)).collect();
        let (written, _) = run(limits, &requests);
        assert_eq!(written, expected(&requests));
    }

    /// If the parts of a picture see each other, they are in the same step.
    #[test]
    fn pictures_that_see_ahead_are_never_split() {
        for step_tokens in 9..40 {
            let limits = Limits {
                page_length: 4,
                pages: 30,
                step_tokens,
                sequences: 2,
                whole_prompts: false,
            };
            let mut scheduler = Scheduler::new(limits);
            let pictures = vec![Placed::sees_ahead(3, 7), Placed::sees_ahead(10, 5)];
            for _ in 0..2 {
                let request = Request::new(vec![1; 30]).pictures(pictures.clone());
                scheduler.add(request, 32);
            }
            let mut seen = Vec::new();
            for _ in 0..20 {
                let Some(step) = scheduler.plan(&[]) else {
                    break;
                };
                check(&scheduler, &step, limits);
                for sequence in &step.sequences {
                    let places = sequence.cached..sequence.cached + sequence.new;
                    let touches = |it: &&Placed| it.start < places.end && places.start < it.end();
                    let first = pictures.iter().find(touches);
                    assert_eq!(first.is_some(), sequence.sees_ahead);
                    if let Some(picture) = first {
                        assert_eq!(places, picture.start..picture.end());
                        seen.push(picture.start);
                    }
                }
                for choice in step.choices {
                    scheduler.accept(choice.id, 1);
                }
            }
            seen.sort_unstable();
            assert_eq!(seen, [3, 3, 10, 10], "{step_tokens}");
        }
    }

    #[test]
    fn stops_at_a_token() {
        let limits = Limits {
            page_length: 4,
            pages: 10,
            step_tokens: 10,
            sequences: 4,
            whole_prompts: false,
        };
        let mut scheduler = Scheduler::new(limits);
        let id = scheduler.add(Request::new([1, 2, 3]).stop([5, 6]), 40);
        let first = scheduler.plan(&[]).unwrap();
        let second = scheduler.plan(&first.choices).unwrap();
        assert_eq!(second.follow, [(0, 0)]);
        assert_eq!(scheduler.accept(id, 4), None);
        let third = scheduler.plan(&second.choices).unwrap();
        assert_eq!(scheduler.accept(id, 6), Some(Finish::Stop));
        assert!(scheduler.is_empty());
        // The third step was already on its way.
        assert_eq!(scheduler.accept(third.choices[0].id, 7), None);
        assert!(scheduler.plan(&third.choices).is_none());
        assert_eq!(scheduler.free.len(), limits.pages);
    }
}
