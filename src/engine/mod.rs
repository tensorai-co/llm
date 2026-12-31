//! Many requests, one model.

mod generation;
mod handle;
mod request;
mod sampler;
mod scheduler;

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
};

use nn::{DType, Pages, Reading, Tensor, cat, embedding};

use self::{
    generation::Writer,
    handle::Handle,
    scheduler::{Choice, Limits, Scheduler, Step},
};
use crate::{Cache, Decoder, Error, Result, decoder::Per};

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
    /// other requests wait longer for their next token.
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
        let (pages, sequences) = self.room(&decoder)?;
        if pages == 0 || sequences == 0 {
            return bad("there is no memory left for the cache");
        }
        let cache = decoder.cache(pages * PAGE, sequences)?;
        let limits = Limits {
            page_length: PAGE,
            pages,
            step_tokens: self.step_tokens,
            sequences,
        };
        let (vocabulary, context) = (decoder.vocabulary(), decoder.context());
        let (requests, receiver) = mpsc::channel();
        let worker = Worker {
            decoder,
            cache,
            scheduler: Scheduler::new(limits),
            writers: HashMap::new(),
        };
        let thread = thread::Builder::new().name("llm-engine".into());
        let started = thread.spawn(move || worker.run(&receiver));
        let thread = started.map_err(|error| Error::Engine(error.to_string()))?;
        Ok(Engine {
            handle: Arc::new(Handle::new(requests, thread)),
            vocabulary,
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
        if device.memory()?.is_none() {
            return Ok(None);
        }
        // The largest step shows how much memory the model needs while it runs. What
        // it calculates does not matter, so one page is enough.
        let count = self.step_tokens;
        let sequence = nn::Sequence {
            pages: vec![0; count.div_ceil(PAGE)],
            cached: 0,
            new: count,
            state: 0,
        };
        let tokens = Tensor::from_slice(&vec![0; count], [count], device)?;
        let rows = decoder.forward(&tokens, &Pages::new(PAGE, &[sequence], device)?, small)?;
        let last = Tensor::from_slice(&vec![0; self.requests], [self.requests], device)?;
        decoder.scores(&embedding(&last, &rows)?)?;
        device.synchronize()?;

        let left = device.memory()?.map(|memory| {
            let keep = memory.total as f64 * f64::from(1.0 - self.memory);
            memory.free.saturating_sub(keep as usize)
        });
        Ok(left)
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
    pub fn generate(&self, request: Request) -> Result<Generation> {
        let bad = |message: String| Err(Error::Input(message));
        request.sampling.check().map_err(Error::Input)?;
        let prompt = request.tokens.len();
        let limit = self.context.min(self.cache_tokens);
        if prompt == 0 {
            return bad("the prompt is empty".into());
        }
        if prompt >= limit {
            return bad(format!(
                "the prompt has {prompt} tokens, but there is only room for {limit}"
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
}

impl Worker {
    fn run(mut self, requests: &Receiver<New>) {
        let mut running: Option<Running> = None;
        while self.receive(requests, running.is_some()) {
            // The next step starts before the results of the last one are here. So
            // the device always has something to do.
            let result = self.start(running.as_ref()).and_then(|next| {
                match std::mem::replace(&mut running, next) {
                    Some(last) => self.finish(&last),
                    None => Ok(()),
                }
            });
            if let Err(error) = result {
                running = None;
                self.fail(&error);
            }
        }
    }

    /// Takes new requests, and waits for one if there is nothing else to do.
    /// Returns whether there will be more work.
    fn receive(&mut self, requests: &Receiver<New>, is_running: bool) -> bool {
        // Nobody is listening to these anymore.
        self.writers.retain(|&id, writer| {
            let is_abandoned = writer.is_abandoned();
            if is_abandoned {
                self.scheduler.remove(id);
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
                Ok((request, end, writer)) => {
                    let id = self.scheduler.add(request, end);
                    self.writers.insert(id, writer);
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => {
                    return is_running || !self.scheduler.is_empty();
                }
            }
        }
    }

    /// Starts the next step, if there is one.
    fn start(&mut self, last: Option<&Running>) -> Result<Option<Running>> {
        let previous = last.map_or(&[][..], |last| &last.choices);
        let Some(step) = self.scheduler.plan(previous) else {
            return Ok(None);
        };
        let device = self.decoder.device();
        let tokens = self.tokens(&step, last)?;
        let pages = Pages::new(PAGE, &step.sequences, device)?;
        let mut rows = self.decoder.forward(&tokens, &pages, &self.cache)?;

        let choices = step.choices;
        if choices.len() < step.tokens.len() {
            let ends: Vec<_> = choices.iter().map(|choice| choice.row as i32).collect();
            rows = embedding(&Tensor::from_slice(&ends, [ends.len()], device)?, &rows)?;
        }
        let tokens = if choices.is_empty() {
            Tensor::zeros([0], DType::I32, device)?
        } else {
            let scores = self.decoder.scores(&rows)?;
            for (place, known) in &step.penalties {
                let Choice { row, draw, .. } = choices[*place];
                // The device may be the only one that knows the last token.
                let last = tokens.slice(0, row..row + 1)?;
                let known: Vec<_> = known.iter().map(|&token| token as i32).collect();
                let known = Tensor::from_slice(&known, [known.len()], device)?;
                let seen = cat(&[&known, &last], 0)?;
                let scores = scores.slice(0, *place..place + 1)?;
                sampler::penalize(&scores, &seen, draw.sampling.repetition_penalty)?;
            }
            let draws: Vec<_> = choices.iter().map(|choice| choice.draw).collect();
            sampler::sample(&scores, &draws)?
        };
        Ok(Some(Running {
            choices,
            reading: tokens.start_read()?,
            tokens,
        }))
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
            if let Some(finish) = self.scheduler.accept(choice.id, token)
                && let Some(writer) = self.writers.remove(&choice.id)
            {
                writer.end(Ok(finish));
            }
        }
        Ok(())
    }

    /// Ends all requests with an error.
    fn fail(&mut self, error: &Error) {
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
