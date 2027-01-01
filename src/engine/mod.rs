//! Many requests, one model.

mod generation;
mod handle;
mod request;
mod sampler;
mod scheduler;

use std::{
    collections::HashMap,
    fmt,
    ops::Range,
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
};

use nn::{DType, Pages, Reading, Tensor, cat, embedding, masked_fill};

use self::{
    generation::Writer,
    handle::Handle,
    scheduler::{Choice, Limits, Scheduler, Step},
};
use crate::{
    Cache, Decoder, Error, Result,
    decoder::{Per, Seen},
    grammar::Matcher,
};

pub use generation::{Finish, Generation, Output};
pub use request::Request;

/// Positions in one cache page
const PAGE: usize = 64;
/// The size of the cache on devices that use main memory
const CPU_CACHE: usize = 8192;
/// How many states there are on those
const CPU_STATES: usize = 16;
/// If memory is short, there are as many requests at once as fit with this many tokens
/// each. Some will need more, and others less.
const REQUEST_TOKENS: usize = 1024;
/// With less room than this, smaller steps are better. They need less memory, and only make long
/// prompts slower.
const LEAST_CACHE: usize = 16 * 1024;

/// Room for a picture is measured with one that has this many tokens, because the largest ones
/// take seconds. The memory grows with the size.
const PICTURE_TOKENS: usize = 1024;

/// A new request, where it ends at the latest, and where its tokens go
type New = (Request, usize, Writer);

/// Settings for an [`Engine`]. Start with [`Engine::options`].
#[derive(Debug, Clone)]
#[must_use]
pub struct EngineOptions {
    memory: f32,
    cache_tokens: Option<usize>,
    step_tokens: usize,
    requests: usize,
}

impl EngineOptions {
    /// The share of the device's memory that can be used, with the model. What the
    /// model does not need becomes the cache. The default is 0.9.
    pub fn memory(mut self, share: f32) -> Self {
        self.memory = share;
        self
    }

    /// Room for this many tokens in the cache, instead of as many as fit.
    pub fn cache_tokens(mut self, count: usize) -> Self {
        self.cache_tokens = Some(count);
        self
    }

    /// The most tokens in one step, for all requests together. The default is 8192.
    ///
    /// Long prompts are split into pieces of this size. More makes them faster, but
    /// other requests wait longer for their next token. If a model nearly fills the memory, the
    /// steps are smaller, so that there is room for the cache.
    pub fn step_tokens(mut self, count: usize) -> Self {
        self.step_tokens = count;
        self
    }

    /// The most requests that run at the same time. Others wait. The default is
    /// 256.
    ///
    /// Some models keep a state for each request. Then there are only as many as
    /// half of the cache has room for.
    pub fn requests(mut self, count: usize) -> Self {
        self.requests = count;
        self
    }

    /// Starts an engine with this model.
    pub fn start(&self, decoder: Decoder) -> Result<Engine> {
        let bad = |message: &str| Err(Error::Input(message.into()));
        if self.requests == 0 || self.step_tokens < self.requests {
            return bad("a step needs at least one token for each request");
        }
        if !(self.memory > 0.0 && self.memory <= 1.0) {
            return bad("the share of the memory has to be above 0 and at most 1");
        }
        // Some models have to read a whole picture at once.
        let cut = decoder.cut().filter(|cut| cut.sees_ahead);
        let least = cut.map_or(0, |cut| cut.most_groups() + self.requests);
        if self.step_tokens < least {
            return self.clone().step_tokens(least).start(decoder);
        }
        let (pages, sequences) = self.room(&decoder)?;
        let smaller = self.step_tokens / 4;
        let is_short = pages * PAGE < LEAST_CACHE && decoder.device().memory()?.is_some();
        if is_short && self.cache_tokens.is_none() && smaller >= least.max(self.requests) {
            return self.clone().step_tokens(smaller).start(decoder);
        }
        if pages == 0 || sequences == 0 {
            return bad("there is no memory left for the cache");
        }
        let cache = decoder.cache(pages * PAGE, sequences)?;
        let limits = Limits {
            page_length: PAGE,
            pages,
            step_tokens: self.step_tokens,
            sequences,
            whole_prompts: decoder.reads_ahead(),
        };
        let (vocabulary, context) = (decoder.vocabulary(), decoder.context());
        let start = decoder.start();
        let (requests, receiver) = mpsc::channel();
        let worker = Worker {
            decoder,
            cache,
            scheduler: Scheduler::new(limits),
            writers: HashMap::new(),
            rules: HashMap::new(),
            excluded: Vec::new(),
            pictures: HashMap::new(),
        };
        let thread = thread::Builder::new().name("llm-engine".into());
        let started = thread.spawn(move || worker.run(&receiver));
        let thread = started.map_err(|error| Error::Engine(error.to_string()))?;
        Ok(Engine {
            handle: Arc::new(Handle::new(requests, thread)),
            vocabulary,
            start,
            // A prompt that cannot be split has to fit next to all others.
            step: limits.whole_prompts.then(|| self.step_tokens - sequences),
            context,
            cache_tokens: pages * PAGE,
            requests_at_once: sequences,
        })
    }

    /// How many pages and how many requests fit into the memory.
    fn room(&self, decoder: &Decoder) -> Result<(usize, usize)> {
        let pages = self.cache_tokens.map(|count| count.div_ceil(PAGE));
        let small = decoder.cache(PAGE, 1)?;
        let has_states = small.sequences().is_some();
        if let (Some(pages), false) = (pages, has_states) {
            return Ok((pages, self.requests));
        }
        let Some(left) = self.memory_left(decoder, &small)? else {
            let most = if has_states {
                CPU_STATES
            } else {
                self.requests
            };
            let pages = pages.unwrap_or(CPU_CACHE / PAGE);
            return Ok((pages, self.requests.min(most)));
        };
        if !has_states {
            return Ok((small.fits(Per::Position, left) / PAGE, self.requests));
        }
        if let Some(pages) = pages {
            let left = left.saturating_sub(small.needs(Per::Position, pages * PAGE));
            let sequences = small.fits(Per::Sequence, left).min(self.requests);
            return Ok((pages, sequences));
        }
        let needs = |count| {
            small.needs(Per::Sequence, count) + small.needs(Per::Position, count * REQUEST_TOKENS)
        };
        let sequences = (1..=self.requests)
            .rev()
            .find(|&count| needs(count) <= left);
        let sequences = sequences.unwrap_or(1);
        let left = left.saturating_sub(small.needs(Per::Sequence, sequences));
        Ok((small.fits(Per::Position, left) / PAGE, sequences))
    }

    /// The bytes that the cache can have, if the device has its own memory.
    fn memory_left(&self, decoder: &Decoder, small: &Cache) -> Result<Option<usize>> {
        let device = decoder.device();
        // A model that ran here before may have left some.
        device.release_memory()?;
        let Some(before) = device.memory()? else {
            return Ok(None);
        };
        // What is taken since then, also if it is not used anymore
        let taken = || -> Result<usize> {
            device.synchronize()?;
            let now = device.memory()?.map_or(0, |memory| memory.free);
            Ok(before.free.saturating_sub(now))
        };
        let (mut for_pictures, mut for_vectors) = (0, 0);
        if let Some(cut) = decoder.cut() {
            let most = cut.most_groups();
            let patches = cut.empty(most.min(PICTURE_TOKENS));
            let vectors = decoder.look(&patches)?;
            let times = most.div_ceil(patches.groups());
            let most_taken = taken()?;
            for_vectors = vectors.len() * vectors.dtype().size() * times;
            drop(vectors);
            device.release_memory()?;
            // Kernels stay, and don't grow with the picture.
            let kernels = taken()?;
            for_pictures = kernels + most_taken.saturating_sub(kernels) * times;
        }
        // The largest step shows how much memory the model needs while it runs. What
        // it calculates does not matter, so one page is enough.
        let count = self.step_tokens;
        let sequence = nn::Sequence {
            pages: vec![0; count.div_ceil(PAGE)],
            cached: 0,
            new: count,
            ..Default::default()
        };
        let tokens = Tensor::from_slice(&vec![0; count], [count], device)?;
        let rows = decoder.forward(&tokens, &Pages::new(PAGE, &[sequence], device)?, small)?;
        let last = Tensor::from_slice(&vec![0; self.requests], [self.requests], device)?;
        decoder.scores(&embedding(&last, &rows)?)?;

        // A picture is turned into vectors before a step, never at the same time. If the memory of
        // one is in the way of the other, `nn` gives it back.
        let needs = taken()?.max(for_pictures) + for_vectors;
        let keep = before.total as f64 * f64::from(1.0 - self.memory);
        Ok(Some(before.free.saturating_sub(keep as usize + needs)))
    }
}

/// Runs many requests with one model, at the same time.
///
/// New requests join at any time. In each step, every request gets its next token,
/// or reads a piece of its prompt. The work happens on a thread of its own. Clones
/// use the same engine, and it stops when they and all requests are gone. Dropping the last
/// of them waits until the device is done, which takes no longer than a step.
///
/// ```no_run
/// use llm::{Decoder, Engine, Request};
///
/// # fn main() -> llm::Result<()> {
/// let engine = Engine::start(Decoder::open("qwen3:0.6b")?)?;
/// let request = Request::new([785, 6722, 315, 9625, 374]).max_tokens(20);
/// for token in engine.generate(request)? {
///     println!("{}", token?);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Engine {
    handle: Arc<Handle>,
    vocabulary: usize,
    /// Tokens that come before each prompt
    start: Range<u32>,
    /// The most tokens in a prompt, if it cannot be split
    step: Option<usize>,
    context: usize,
    cache_tokens: usize,
    requests_at_once: usize,
}

impl Engine {
    /// Starts an engine with this model and the default settings.
    pub fn start(decoder: Decoder) -> Result<Self> {
        Self::options().start(decoder)
    }

    /// Chooses the size of the cache and other settings before starting.
    pub fn options() -> EngineOptions {
        EngineOptions {
            memory: 0.9,
            cache_tokens: None,
            step_tokens: 8192,
            requests: 256,
        }
    }

    /// Adds a request. This does not wait.
    pub fn generate(&self, mut request: Request) -> Result<Generation> {
        let bad = |message: String| Err(Error::Input(message));
        request.sampling.check().map_err(Error::Input)?;
        let prompt = request.tokens.len();
        let start = self.start.len();
        let limit = self.context.min(self.cache_tokens.saturating_sub(start));
        if prompt == 0 {
            return bad("the prompt is empty".into());
        }
        if prompt >= limit {
            return bad(format!(
                "the prompt has {prompt} tokens, but there is only room for {limit}"
            ));
        }
        if let Some(step) = self.step.filter(|&step| start + prompt > step) {
            return bad(format!(
                "the prompt has {prompt} tokens, but the model reads it in one step, which has room \
                 for {step}"
            ));
        }
        if request.max_tokens == 0 {
            return bad("a request needs room for at least one new token".into());
        }
        let unknown = |token: &&u32| **token as usize >= self.vocabulary;
        if let Some(token) = request.tokens.iter().find(unknown) {
            return bad(format!("the model has no token {token}"));
        }
        let end = prompt.saturating_add(request.max_tokens).min(limit);
        request.tokens.splice(0..0, self.start.clone());
        let end = end + start;
        let (writer, generation) = Generation::new(Some(self.handle.clone()));
        if !self.handle.send((request, end, writer)) {
            return Err(Error::Engine("the engine has stopped".into()));
        }
        Ok(generation)
    }

    /// How many tokens fit into the cache, for all requests together.
    pub fn cache_tokens(&self) -> usize {
        self.cache_tokens
    }

    /// How many requests run at the same time. Others wait.
    pub fn requests_at_once(&self) -> usize {
        self.requests_at_once
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("cache_tokens", &self.cache_tokens)
            .field("requests_at_once", &self.requests_at_once)
            .finish_non_exhaustive()
    }
}

/// For each byte, which of its bits are not set
static UNSET: [[bool; 8]; 256] = {
    let mut table = [[false; 8]; 256];
    let mut at = 0;
    while at < 256 * 8 {
        table[at / 8][at % 8] = (at / 8) >> (at % 8) & 1 == 0;
        at += 1;
    }
    table
};

/// A step whose tokens are not chosen yet.
struct Started {
    choices: Vec<Choice>,
    penalties: Vec<(usize, Vec<u32>)>,
    /// What the model reads in this step
    tokens: Tensor,
    /// One row for each choice
    scores: Option<Tensor>,
}

/// A step that the device is working on.
struct Running {
    choices: Vec<Choice>,
    tokens: Tensor,
    reading: Reading,
}

/// The thread that owns the model.
struct Worker {
    decoder: Decoder,
    cache: Cache,
    scheduler: Scheduler,
    writers: HashMap<u64, Writer>,
    /// For requests that may not write everything, and the tokens that end them
    rules: HashMap<u64, (Matcher, Vec<u32>)>,
    /// For [`exclude`](Self::exclude), kept because new memory takes time
    excluded: Vec<bool>,
    /// The vectors of pictures that a request has not read to the end: its number, and which of
    /// its pictures
    pictures: HashMap<(u64, usize), Tensor>,
}

impl Worker {
    fn run(mut self, requests: &Receiver<New>) {
        let mut running: Option<Running> = None;
        while self.receive(requests, running.is_some()) {
            // The next step starts before the results of the last one are here. So
            // the device always has something to do.
            let last = running.take();
            let result = self.next(last);
            match result {
                Ok(next) => running = next,
                Err(error) => self.fail(&error),
            }
        }
    }

    /// Starts a step, and hands out the results of the last one.
    fn next(&mut self, last: Option<Running>) -> Result<Option<Running>> {
        let Some(next) = self.start(last.as_ref())? else {
            if let Some(last) = last {
                self.finish(&last)?;
            }
            return Ok(None);
        };
        let has_rules = |choice: &Choice| self.rules.contains_key(&choice.id);
        // What these requests may write depends on their last token. The device works on the new
        // step in the meantime.
        let must_wait = next.choices.iter().any(has_rules);
        if let (true, Some(last)) = (must_wait, &last) {
            self.finish(last)?;
        }
        let next = self.choose(next)?;
        if let (false, Some(last)) = (must_wait, &last) {
            self.finish(last)?;
        }
        Ok(Some(next))
    }

    /// Takes new requests, and waits for one if there is nothing else to do.
    /// Returns whether there will be more work.
    fn receive(&mut self, requests: &Receiver<New>, is_running: bool) -> bool {
        // Nobody is listening to these anymore.
        self.writers.retain(|&id, writer| {
            let is_abandoned = writer.is_abandoned();
            if is_abandoned {
                self.scheduler.remove(id);
                self.rules.remove(&id);
            }
            !is_abandoned
        });
        loop {
            let next = if self.scheduler.is_empty() && !is_running {
                requests.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                requests.try_recv()
            };
            match next {
                Ok((mut request, end, writer)) => {
                    let grammar = request.grammar.take();
                    let rules = grammar.map(|it| (it.matcher(), request.stop.clone()));
                    let id = self.scheduler.add(request, end);
                    self.writers.insert(id, writer);
                    self.rules.extend(rules.map(|rules| (id, rules)));
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => {
                    return is_running || !self.scheduler.is_empty();
                }
            }
        }
    }

    /// Starts the next step, if there is one.
    fn start(&mut self, last: Option<&Running>) -> Result<Option<Started>> {
        let previous = last.map_or(&[][..], |last| &last.choices);
        let Some(step) = self.scheduler.plan(previous) else {
            return Ok(None);
        };
        let device = self.decoder.device();
        let tokens = self.tokens(&step, last)?;
        let mut pages = Pages::new(PAGE, &step.sequences, device)?;
        if !step.moved.is_empty() {
            pages = pages.with_positions(self.positions(&step)?)?;
        }
        let seen = self.look(&step)?;
        let device = self.decoder.device();
        let decoder = &self.decoder;
        let mut rows = decoder.forward_with(
            &tokens,
            seen.as_ref(),
            &pages,
            &self.cache,
            decoder.reads_ahead(),
        )?;

        let choices = step.choices;
        if choices.len() < step.tokens.len() {
            let ends: Vec<_> = choices.iter().map(|choice| choice.row as i32).collect();
            rows = embedding(&Tensor::from_slice(&ends, [ends.len()], device)?, &rows)?;
        }
        let scores = if choices.is_empty() {
            None
        } else {
            Some(self.decoder.scores(&rows)?)
        };
        Ok(Some(Started {
            choices,
            penalties: step.penalties,
            tokens,
            scores,
        }))
    }

    /// The vectors of all parts of pictures in a step. A picture that is new is turned into
    /// vectors here.
    fn look(&mut self, step: &Step) -> Result<Option<Seen>> {
        let Self {
            pictures,
            scheduler,
            decoder,
            ..
        } = self;
        pictures.retain(|&(id, _), _| scheduler.has(id));
        if step.looks.is_empty() {
            return Ok(None);
        }
        let (mut rows, mut parts) = (Vec::new(), Vec::new());
        for look in &step.looks {
            let key = (look.id, look.picture);
            let vectors = match pictures.remove(&key) {
                Some(vectors) => vectors,
                None => decoder.look(&look.patches)?,
            };
            if !look.is_last() {
                pictures.insert(key, vectors.clone());
            }
            parts.push(vectors.slice(0, look.groups.clone())?);
            rows.extend(look.rows.iter().map(|&row| row as i32));
        }
        let parts: Vec<_> = parts.iter().collect();
        Ok(Some(Seen {
            rows: Tensor::from_slice(&rows, [rows.len()], decoder.device())?,
            vectors: cat(&parts, 0)?,
        }))
    }

    /// The positions of all tokens in a step, if some are not the usual ones. As long as there
    /// is only text, one direction is enough.
    fn positions(&self, step: &Step) -> Result<Tensor> {
        let usual = |sequence: &nn::Sequence| sequence.cached..sequence.cached + sequence.new;
        let usual = step.sequences.iter().flat_map(usual);
        let mut all: Vec<_> = usual.map(|at| [at; 3]).collect();
        for &(row, position) in &step.moved {
            all[row] = position;
        }
        let is_flat = all
            .iter()
            .all(|[time, row, column]| time == row && time == column);
        let directions = if is_flat { 1 } else { 3 };
        let along = |direction: usize| all.iter().map(move |at| at[direction] as i32);
        let values: Vec<_> = (0..directions).flat_map(along).collect();
        let shape = match directions {
            1 => vec![all.len()],
            _ => vec![directions, all.len()],
        };
        Ok(Tensor::from_slice(&values, shape, self.decoder.device())?)
    }

    /// Chooses the next tokens.
    fn choose(&mut self, step: Started) -> Result<Running> {
        let choices = step.choices;
        let device = self.decoder.device().clone();
        let tokens = if let Some(mut scores) = step.scores {
            for (place, known) in &step.penalties {
                let Choice { row, draw, .. } = choices[*place];
                // The device may be the only one that knows the last token.
                let last = step.tokens.slice(0, row..row + 1)?;
                // Those before the prompt have no scores.
                let start = self.decoder.start();
                let known = known.iter().filter(|&token| !start.contains(token));
                let known: Vec<_> = known.map(|&token| token as i32).collect();
                let known = Tensor::from_slice(&known, [known.len()], &device)?;
                let seen = cat(&[&known, &last], 0)?;
                let scores = scores.slice(0, *place..place + 1)?;
                sampler::penalize(&scores, &seen, draw.sampling.repetition_penalty)?;
            }
            if self.exclude(&choices, scores.shape()[1]) {
                let excluded = Tensor::from_slice(&self.excluded, scores.shape(), &device)?;
                scores = masked_fill(&scores, &excluded, f32::NEG_INFINITY)?;
            }
            let draws: Vec<_> = choices.iter().map(|choice| choice.draw).collect();
            sampler::sample(&scores, &draws)?
        } else {
            Tensor::zeros([0], DType::I32, &device)?
        };
        Ok(Running {
            choices,
            reading: tokens.start_read()?,
            tokens,
        })
    }

    /// Finds the tokens that the rules exclude, for each choice. Returns whether there are rules.
    fn exclude(&mut self, choices: &[Choice], vocabulary: usize) -> bool {
        let has_rules = |choice: &Choice| self.rules.contains_key(&choice.id);
        if !choices.iter().any(has_rules) {
            return false;
        }
        self.excluded.resize(choices.len() * vocabulary, false);
        for (choice, row) in choices.iter().zip(self.excluded.chunks_mut(vocabulary)) {
            let Some((matcher, stop)) = self.rules.get_mut(&choice.id) else {
                row.fill(false);
                continue;
            };
            let allowed = matcher.allowed();
            let (parts, rest) = row.as_chunks_mut::<8>();
            let mut bits = allowed.iter().flat_map(|word| word.to_le_bytes());
            for part in parts {
                let bits = bits.next().unwrap_or(0);
                *part = UNSET[usize::from(bits)];
            }
            let bits = bits.next().unwrap_or(0);
            rest.copy_from_slice(&UNSET[usize::from(bits)][..rest.len()]);
            let can_end = matcher.can_end();
            for &token in &*stop {
                if let Some(is_excluded) = row.get_mut(token as usize) {
                    *is_excluded = !can_end;
                }
            }
        }
        true
    }

    /// The new tokens of a step. Some are results of the last one, and only the
    /// device knows them.
    fn tokens(&self, step: &Step, last: Option<&Running>) -> Result<Tensor> {
        let (device, count) = (self.decoder.device(), step.tokens.len());
        let known: Vec<_> = step.tokens.iter().map(|&token| token as i32).collect();
        let tokens = Tensor::from_slice(&known, [count], device)?;
        if let (Some(last), false) = (last, step.follow.is_empty()) {
            let numbers = |value: &dyn Fn(&(usize, usize)) -> usize| {
                let values: Vec<_> = step.follow.iter().map(|pair| value(pair) as i32).collect();
                Tensor::from_slice(&values, [values.len()], device)
            };
            // `embedding` takes floats, which can hold every token exactly.
            let results = last.tokens.cast(DType::F32)?;
            let results = results.reshape([last.choices.len(), 1])?;
            let chosen = embedding(&numbers(&|pair| pair.1)?, &results)?;
            let chosen = chosen.reshape([step.follow.len()])?.cast(DType::I32)?;
            tokens.index_copy(0, &numbers(&|pair| pair.0)?, &chosen)?;
        }
        Ok(tokens)
    }

    /// Waits for the results of a step and hands them out.
    fn finish(&mut self, step: &Running) -> Result<()> {
        let tokens = step.reading.wait::<i32>()?;
        for (choice, token) in step.choices.iter().zip(tokens) {
            let token = token as u32;
            let Some(writer) = self.writers.get(&choice.id) else {
                continue; // It has ended.
            };
            writer.token(token);
            let mut finish = self.scheduler.accept(choice.id, token).map(Ok);
            if let (None, Some((matcher, _))) = (&finish, self.rules.get_mut(&choice.id)) {
                if !matcher.push(token) {
                    finish = Some(Err("no token fits to the schema".to_owned()));
                } else if matcher.is_done() {
                    finish = Some(Ok(Finish::Stop));
                }
            }
            if let Some(finish) = finish {
                self.scheduler.remove(choice.id);
                self.rules.remove(&choice.id);
                if let Some(writer) = self.writers.remove(&choice.id) {
                    writer.end(finish);
                }
            }
        }
        Ok(())
    }

    /// Ends all requests with an error.
    fn fail(&mut self, error: &Error) {
        self.rules.clear();
        let mut message = error.to_string();
        let mut source = std::error::Error::source(error);
        while let Some(cause) = source {
            message = format!("{message}: {cause}");
            source = cause.source();
        }
        for (id, writer) in self.writers.drain() {
            self.scheduler.remove(id);
            writer.end(Err(message.clone()));
        }
    }
}
