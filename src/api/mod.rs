//! What most apps need: text in, text out.

mod reply;
mod request;
mod settings;

use std::{fmt, path::Path, sync::Arc};

use nn::{DType, Device};
use tokenizer::Tokenizer;

use self::settings::Settings;
use crate::{
    Decoder, Engine, EngineOptions, Error, Options, Result,
    chat::{Format, Messages, Template},
    models,
};

pub use reply::{Event, Reply, ReplyStream, Summary};
pub use request::TextRequest;

/// How to open a [`Model`]. Start with [`Model::options`].
#[derive(Debug, Clone)]
#[must_use]
pub struct ModelOptions {
    decoder: Options,
    engine: EngineOptions,
}

impl ModelOptions {
    /// Where to run. The default is [`Device::best`].
    pub fn device(mut self, device: &Device) -> Self {
        self.decoder = self.decoder.device(device);
        self
    }

    /// The type to calculate in, see [`Options::dtype`].
    pub fn dtype(mut self, dtype: DType) -> Self {
        self.decoder = self.decoder.dtype(dtype);
        self
    }

    /// The share of the device's memory that can be used. The default is 0.9.
    pub fn memory(mut self, share: f32) -> Self {
        self.engine = self.engine.memory(share);
        self
    }

    /// All settings for running many requests at once. This replaces
    /// [`memory`](Self::memory).
    pub fn engine(mut self, options: EngineOptions) -> Self {
        self.engine = options;
        self
    }

    /// Settings for downloads, such as the folder of the cache.
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn hf(mut self, options: hf::Options) -> Self {
        self.decoder = self.decoder.hf(options);
        self
    }

    /// Opens a model folder, as published on Hugging Face.
    pub fn open(&self, folder: impl AsRef<Path>) -> Result<Model> {
        let folder = folder.as_ref();
        // The weights take the longest, so mistakes in small files show up before.
        let kind = models::kind(folder)?;
        let settings = Settings::open(folder)?;
        let template = Template::open(folder)?;
        let tokenizer = Tokenizer::open(folder)?;
        let format = (kind.format)(&tokenizer);
        let engine = self.engine.start(self.decoder.open(folder)?)?;
        Ok(Model(Arc::new(Parts {
            engine,
            tokenizer,
            template,
            format,
            settings,
        })))
    }

    /// See [`Model::from_hf`].
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn from_hf(&self, name: &str) -> Result<Model> {
        self.open(self.decoder.fetch(name)?)
    }
}

/// A language model that reads and writes text.
///
/// ```no_run
/// use llm::Model;
///
/// # fn main() -> llm::Result<()> {
/// let model = Model::open("models/Qwen3-0.6B")?;
/// let reply = model.chat("Why is the sky blue?").wait()?;
/// println!("{}", reply.text());
/// # Ok(())
/// # }
/// ```
///
/// Clones share the same model, and any thread can use it. Requests that arrive
/// together run together.
#[derive(Clone)]
pub struct Model(Arc<Parts>);

struct Parts {
    engine: Engine,
    tokenizer: Tokenizer,
    template: Option<Template>,
    format: Box<dyn Format>,
    settings: Settings,
}

impl Model {
    /// Opens a model folder, as published on Hugging Face. It runs on the first GPU,
    /// or else on the CPU.
    pub fn open(folder: impl AsRef<Path>) -> Result<Self> {
        Self::options().open(folder)
    }

    /// Opens a model by its name on Hugging Face, and downloads it the first time. See
    /// [`Decoder::from_hf`].
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    pub fn from_hf(name: &str) -> Result<Self> {
        Self::options().from_hf(name)
    }

    /// Chooses the device, the memory and other settings before opening.
    pub fn options() -> ModelOptions {
        ModelOptions {
            decoder: Decoder::options(),
            engine: Engine::options(),
        }
    }

    /// Answers a question or continues a chat.
    ///
    /// Takes a text, one [`Message`](crate::Message) or a list of them. Nothing in the
    /// messages can pretend to be a message from somebody else.
    pub fn chat(&self, messages: impl Into<Messages>) -> TextRequest {
        TextRequest::chat(self.clone(), messages.into())
    }

    /// Continues a text as it is, without a chat template. This is for models that were
    /// not trained to chat.
    pub fn complete(&self, text: impl Into<String>) -> TextRequest {
        TextRequest::complete(self.clone(), text.into())
    }

    /// Turns text into tokens, and back.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.0.tokenizer
    }

    /// Runs requests with token numbers instead of text.
    pub fn engine(&self) -> &Engine {
        &self.0.engine
    }

    fn template(&self) -> Result<&Template> {
        self.0.template.as_ref().ok_or_else(|| {
            Error::Template("the model has no chat template, it can only complete texts".into())
        })
    }
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("engine", &self.0.engine)
            .field("tokenizer", &self.0.tokenizer)
            .finish_non_exhaustive()
    }
}
