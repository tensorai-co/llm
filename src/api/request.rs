use std::{
    fmt,
    future::{Future, IntoFuture},
    pin::Pin,
};

use serde_json::Value;

use super::{Model, Reply, ReplyStream};
use crate::{
    Error, Request, Result,
    chat::{Answer, Arguments, Message, Messages, StopWords},
};

/// Something to write, from [`Model::chat`] or [`Model::complete`].
///
/// ```no_run
/// # fn main() -> llm::Result<()> {
/// # let model = llm::Model::open("qwen3.5:4b")?;
/// let reply = model.chat("Why is the sky blue?").max_tokens(500).wait()?;
/// # Ok(())
/// # }
/// ```
///
/// [`wait`](Self::wait) returns the whole reply, and [`stream`](Self::stream) each
/// piece as it is written. In async code, use `.await`.
///
/// How it chooses tokens comes from the model's `generation_config.json`, unless you
/// set it here.
#[derive(Clone)]
#[must_use = "nothing happens before `wait`, `stream` or `.await`"]
pub struct TextRequest {
    model: Model,
    input: Input,
    arguments: Arguments,
    stop: Vec<String>,
    /// Without its tokens
    request: Request,
}

#[derive(Debug, Clone)]
enum Input {
    Chat(Vec<Message>),
    Text(String),
}

impl TextRequest {
    pub(super) fn chat(model: Model, messages: Messages) -> Self {
        Self::new(model, Input::Chat(messages.0))
    }

    pub(super) fn complete(model: Model, text: String) -> Self {
        Self::new(model, Input::Text(text))
    }

    fn new(model: Model, input: Input) -> Self {
        let settings = &model.0.settings;
        let request = Request::new([])
            .temperature(settings.temperature)
            .top_k(settings.top_k)
            .top_p(settings.top_p)
            .repetition_penalty(settings.repetition_penalty)
            .stop(model.0.tokenizer.special_tokens().eos.clone());
        Self {
            model,
            input,
            arguments: Arguments::new(),
            stop: Vec::new(),
            request,
        }
    }

    /// The most new tokens, with reasoning. Without it, only the model and the cache
    /// are the limit.
    pub fn max_tokens(mut self, count: usize) -> Self {
        self.request = self.request.max_tokens(count);
        self
    }

    /// How much is left to chance. 0 always takes the most likely token.
    /// See [`Request::temperature`].
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.request = self.request.temperature(temperature);
        self
    }

    /// Chooses only from this many of the most likely tokens. 0 means all.
    pub fn top_k(mut self, count: usize) -> Self {
        self.request = self.request.top_k(count);
        self
    }

    /// Chooses only from the most likely tokens that have this probability
    /// together. 1 means all.
    pub fn top_p(mut self, probability: f32) -> Self {
        self.request = self.request.top_p(probability);
        self
    }

    /// Above 1, tokens that are already there become less likely.
    /// See [`Request::repetition_penalty`].
    pub fn repetition_penalty(mut self, penalty: f32) -> Self {
        self.request = self.request.repetition_penalty(penalty);
        self
    }

    /// Makes the choices repeatable. See [`Request::seed`].
    pub fn seed(mut self, seed: u64) -> Self {
        self.request = self.request.seed(seed);
        self
    }

    /// Ends the text before any of these words. They do not count in reasoning.
    pub fn stop<W: Into<String>>(mut self, words: impl IntoIterator<Item = W>) -> Self {
        self.stop = words.into_iter().map(Into::into).collect();
        self
    }

    /// Sets a value for the model's chat template. Which ones there are depends on the
    /// model: Qwen3 has `enable_thinking`, and gpt-oss has `reasoning_effort`.
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// let request = model.chat("Hello!").template_value("enable_thinking", false);
    /// # Ok(())
    /// # }
    /// ```
    pub fn template_value(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.arguments.insert(name.into(), value.into());
        self
    }

    /// The tokens that the model will read.
    pub fn tokens(&self) -> Result<Vec<u32>> {
        let tokenizer = self.model.tokenizer();
        match &self.input {
            Input::Chat(messages) => {
                let template = self.model.template()?;
                let prompt = template.render(messages, &self.arguments, tokenizer)?;
                Ok(tokenizer.encode_prompt(&prompt)?)
            }
            Input::Text(text) => {
                let mut tokens = tokenizer.special_tokens().prefix.clone();
                tokens.extend(tokenizer.encode(text)?);
                Ok(tokens)
            }
        }
    }

    /// Starts to write. Returns the pieces as soon as they are there.
    pub fn stream(self) -> Result<ReplyStream> {
        if self.stop.iter().any(String::is_empty) {
            return Err(Error::Input("a stop word cannot be empty".into()));
        }
        let tokens = self.tokens()?;
        let parts = &*self.model.0;
        let stop = StopWords::new(self.stop);
        let answer = match self.input {
            Input::Chat(_) => Answer::new(&parts.tokenizer, parts.format.reader(&tokens), stop),
            Input::Text(_) => Answer::continued(&parts.tokenizer, &tokens, stop)?,
        };
        let ends = self.request.stop.clone();
        let count = tokens.len();
        let generation = parts.engine.generate(self.request.tokens(tokens))?;
        Ok(ReplyStream::new(generation, answer, ends, count))
    }

    /// Waits for the whole reply. In async code, use `.await` instead.
    pub fn wait(self) -> Result<Reply> {
        let mut reply = Reply::new();
        for event in self.stream()? {
            reply.add(event?);
        }
        Ok(reply)
    }
}

impl IntoFuture for TextRequest {
    type Output = Result<Reply>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let mut reply = Reply::new();
            let mut events = self.stream()?;
            while let Some(event) = events.recv().await {
                reply.add(event?);
            }
            Ok(reply)
        })
    }
}

impl fmt::Debug for TextRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextRequest")
            .field("input", &self.input)
            .field("arguments", &self.arguments)
            .field("stop", &self.stop)
            .field("request", &self.request)
            .finish_non_exhaustive()
    }
}
