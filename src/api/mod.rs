//! What most apps need: text in, text out.

mod reply;
mod request;
mod settings;

use std::{
    fmt,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use nn::{DType, Device};
use tokenizer::Tokenizer;

use self::settings::Settings;
use crate::{
    Capability, Decoder, Engine, EngineOptions, Error, Feature, Modality, Options, Result, catalog,
    chat::{Format, Messages, Template, Thinking, ToolUse, Writing},
    grammar::{Grammar, Vocabulary},
    image::{Cut, Marks},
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

    /// Several devices for one model, see [`Options::devices`].
    pub fn devices(mut self, devices: &[Device]) -> Self {
        self.decoder = self.decoder.devices(devices);
        self
    }

    /// The type to calculate in, see [`Options::dtype`].
    pub fn dtype(mut self, dtype: DType) -> Self {
        self.decoder = self.decoder.dtype(dtype);
        self
    }

    /// The share of each device's memory that can be used. The default is 0.9.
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

    /// See [`Model::open`].
    pub fn open(&self, name: &str) -> Result<Model> {
        let (entry, files) = catalog::files(name)?;
        let mut parts = self.open_parts(&files.folder, files.weights.as_deref())?;
        parts.name.clone_from(&entry.model.name);
        if entry.model.is_base {
            // A few have a template, but they were not trained to chat.
            parts.template = None;
        }
        let can_call = parts.tool_use.is_some();
        parts.capabilities.clone_from(&entry.model.capabilities);
        parts
            .capabilities
            .retain(|it| *it != Capability::Tools || can_call);
        Ok(Model(Arc::new(parts)))
    }

    /// See [`Options::open_files`].
    #[doc(hidden)]
    pub fn open_files(&self, folder: impl AsRef<Path>, weights: Option<&Path>) -> Result<Model> {
        let parts = self.open_parts(folder.as_ref(), weights)?;
        Ok(Model(Arc::new(parts)))
    }

    fn open_parts(&self, folder: &Path, weights: Option<&Path>) -> Result<Parts> {
        // The weights take the longest, so mistakes in small files show up before.
        let kind = models::kind(folder)?;
        let settings = Settings::open(folder)?;
        let template = Template::open(folder)?;
        let tokenizer = Tokenizer::open(folder)?;
        let format = (kind.format)(&tokenizer);
        let template_ref = template.as_ref();
        let tool_use = template_ref.and_then(|it| ToolUse::find(it, &tokenizer, &*format));
        let thinking = template_ref.map(|it| Thinking::find(it, &tokenizer));
        let thinking = thinking.unwrap_or_default();
        let mut capabilities = vec![Capability::StructuredOutputs];
        if tool_use.is_some() {
            capabilities.push(Capability::Tools);
        }
        if thinking.is_known() {
            capabilities.push(Capability::Reasoning);
        }
        let decoder = self.decoder.open_files(folder, weights)?;
        let marks = kind.pictures.as_ref().map(|pictures| &pictures.marks);
        let marks = marks.and_then(|names| Marks::find(names, &tokenizer));
        let pictures = decoder.cut().zip(marks);
        let mut modalities = vec![Modality::Text];
        if pictures.is_some() {
            modalities.push(Modality::Image);
        }
        let engine = self.engine.start(decoder)?;
        Ok(Parts {
            name: "this model".into(),
            capabilities,
            modalities,
            pictures,
            engine,
            tokenizer,
            template,
            tool_use,
            thinking,
            format,
            settings,
            rules: Rules::default(),
        })
    }
}

/// A language model that writes text. It reads text, and some models also read pictures.
///
/// ```no_run
/// use llm::Model;
///
/// # fn main() -> llm::Result<()> {
/// let model = Model::open("qwen3.5:4b")?;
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
    /// For errors
    name: String,
    capabilities: Vec<Capability>,
    modalities: Vec<Modality>,
    /// How it wants pictures, if it can read them
    pictures: Option<(Cut, Marks)>,
    engine: Engine,
    tokenizer: Tokenizer,
    template: Option<Template>,
    tool_use: Option<ToolUse>,
    thinking: Thinking,
    format: Box<dyn Format>,
    settings: Settings,
    rules: Rules,
}

/// What is needed for schemas. It is made when the first request asks for it.
#[derive(Default)]
struct Rules {
    vocabulary: OnceLock<Arc<Vocabulary>>,
    writing: OnceLock<Writing>,
    /// The last ones that were used, by what they are made from
    grammars: Mutex<Vec<(String, Grammar)>>,
}

impl Model {
    /// Opens a model by its name in the [list](crate::catalog), such as `qwen3.5:4b`. It runs
    /// on the first GPU, or else on the CPU.
    ///
    /// The model has to be on this computer. [`llm::download`](crate::download) gets it.
    pub fn open(name: &str) -> Result<Self> {
        Self::options().open(name)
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

    /// Whether it was trained to chat, and has a template for that. If not, [`chat`](Self::chat) is an error, and only
    /// [`complete`](Self::complete) works.
    pub fn can_chat(&self) -> bool {
        self.0.template.is_some()
    }

    /// What it can do besides chatting. Asking for anything else is an
    /// [error](Error::Unsupported).
    pub fn capabilities(&self) -> &[Capability] {
        &self.0.capabilities
    }

    /// Whether it can do this.
    ///
    /// ```no_run
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// assert!(model.supports(llm::Capability::Tools));
    /// # Ok::<(), llm::Error>(())
    /// ```
    pub fn supports(&self, capability: Capability) -> bool {
        self.0.capabilities.contains(&capability)
    }

    /// What it can read. Every model reads text.
    pub fn input_modalities(&self) -> &[Modality] {
        &self.0.modalities
    }

    fn needs(&self, capability: Capability) -> Result<()> {
        if self.supports(capability) {
            return Ok(());
        }
        Err(self.unsupported(Feature::Capability(capability)))
    }

    fn unsupported(&self, feature: Feature) -> Error {
        let model = self.0.name.clone();
        Error::Unsupported { model, feature }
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
