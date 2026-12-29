//! Many requests, one model.

mod generation;
mod request;
mod sampler;
mod scheduler;

use std::{
    collections::HashMap,
    fmt,
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread,
};

use nn::{DType, Pages, Reading, Tensor, embedding};

use self::{
    generation::Writer,
    scheduler::{Choice, Limits, Scheduler, Step},
};
use crate::{Cache, Decoder, Error, Result};

pub use generation::{Finish, Generation, Output};
pub use request::Request;

/// Positions in one cache page
const PAGE: usize = 64;
/// The size of the cache on devices that use main memory
const CPU_CACHE: usize = 8192;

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

    /// The most tokens in one step, for all requests together. The default is 4096.
    ///
    /// Long prompts are split into pieces of this size. More makes them faster, but
    /// other requests wait longer for their next token.
    pub fn step_tokens(mut self, count: usize) -> Self {
        self.step_tokens = count;
        self
    }

    /// The most requests that run at the same time. Others wait. The default is
    /// 256.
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
        let pages = match self.cache_tokens {
            Some(count) => count.div_ceil(PAGE),
            None => self.pages(&decoder)?,
        };
        if pages == 0 {
            return bad("there is no memory left for the cache");
        }
        let cache = decoder.cache(pages * PAGE)?;
        let limits = Limits {
            page_length: PAGE,
            pages,
            step_tokens: self.step_tokens,
            sequences: self.requests,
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
        started.map_err(|error| Error::Engine(error.to_string()))?;
        Ok(Engine {
            requests,
            vocabulary,
            context,
            cache_tokens: pages * PAGE,
        })
    }

    /// How many pages fit into the memory.
    fn pages(&self, decoder: &Decoder) -> Result<usize> {
        let small = decoder.cache(PAGE)?;
        if decoder.device().memory()?.is_none() {
            return Ok(CPU_CACHE / PAGE);
        }
        // The largest step shows how much memory the model needs while it runs.
        let count = self.step_tokens;
        let sequences: Vec<_> = (0..count.div_ceil(PAGE))
            .map(|i| nn::Sequence {
                pages: vec![0],
                cached: 0,
                new: PAGE.min(count - i * PAGE),
            })
            .collect();
        let device = decoder.device();
        let tokens = Tensor::from_slice(&vec![0; count], [count], device)?;
        let rows = decoder.forward(&tokens, &Pages::new(PAGE, &sequences, device)?, &small)?;
        let last = Tensor::from_slice(&vec![0; self.requests], [self.requests], device)?;
        decoder.scores(&embedding(&last, &rows)?)?;
        device.synchronize()?;

        let Some(memory) = device.memory()? else {
            return Ok(CPU_CACHE / PAGE);
        };
        let keep = memory.total as f64 * f64::from(1.0 - self.memory);
        let left = memory.free.saturating_sub(keep as usize);
        Ok(small.pages_in(left, PAGE))
    }
}

/// Runs many requests with one model, at the same time.
///
/// New requests join at any time. In each step, every request gets its next token,
/// or reads a piece of its prompt. The work happens on a thread of its own. Clones
/// use the same engine, and it stops when they and all requests are gone.
///
/// ```no_run
/// use llm::{Decoder, Engine, Request};
///
/// # fn main() -> llm::Result<()> {
/// let engine = Engine::start(Decoder::open("models/Qwen3-0.6B")?)?;
/// let request = Request::new([785, 6722, 315, 9625, 374]).max_tokens(20);
/// for token in engine.generate(request)? {
///     println!("{}", token?);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Engine {
    requests: Sender<(Request, usize, Writer)>,
    vocabulary: usize,
    context: usize,
    cache_tokens: usize,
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
            step_tokens: 4096,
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
        let (writer, generation) = Generation::new();
        let sent = self.requests.send((request, end, writer));
        sent.map_err(|_| Error::Engine("the engine has stopped".into()))?;
        Ok(generation)
    }

    /// How many tokens fit into the cache, for all requests together.
    pub fn cache_tokens(&self) -> usize {
        self.cache_tokens
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("cache_tokens", &self.cache_tokens)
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
    fn run(mut self, requests: &Receiver<(Request, usize, Writer)>) {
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
    fn receive(&mut self, requests: &Receiver<(Request, usize, Writer)>, is_running: bool) -> bool {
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
            let draws: Vec<_> = choices.iter().map(|choice| choice.draw).collect();
            sampler::sample(&self.decoder.scores(&rows)?, &draws)?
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
