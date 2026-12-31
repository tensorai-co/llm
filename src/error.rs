use std::{fmt, io, path::PathBuf};

use crate::Feature;

/// What went wrong.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be read.
    Io {
        /// The file
        path: PathBuf,
        /// The reason
        source: io::Error,
    },
    /// `config.json` is wrong, or asks for something `llm` does not support.
    Config(String),
    /// The same for another file with settings, such as `generation_config.json`.
    Settings(String),
    /// A weight is missing, not used by the model, or has the wrong shape or
    /// type.
    Weight(String),
    /// The input does not fit the model or the cache.
    Input(String),
    /// A picture cannot be opened, or is too large.
    Image(String),
    /// The engine had to end a request.
    Engine(String),
    /// The chat template is missing or not valid, or does not accept the messages.
    Template(String),
    /// Text could not be turned into tokens, or back.
    Tokenizer(tokenizer::Error),
    /// A weight file is not valid.
    Safetensors(safetensors::Error),
    /// A GGUF file is not valid.
    Gguf(gguf::Error),
    /// An operation failed, for example because the device is out of memory.
    Nn(nn::Error),
    /// There is no model with this name in the [list](crate::catalog).
    Name(String),
    /// The model with this name has to be downloaded first.
    NotHere(String),
    /// The model could not be downloaded.
    Hf(hf::Error),
    /// The model cannot do what a request asks for. Nothing was started.
    Unsupported {
        /// Its name, such as `smollm2:1.7b`
        model: String,
        /// What was asked for
        feature: Feature,
    },
    /// The model wrote something that does not have the expected type. See
    /// [`ToolCall::parse`](crate::ToolCall::parse).
    Parse(serde_json::Error),
}

/// A result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, .. } => write!(f, "cannot read {}", path.display()),
            Self::Config(message) => write!(f, "config.json: {message}"),
            Self::Template(message) => write!(f, "chat template: {message}"),
            Self::NotHere(name) => {
                write!(f, "{name} is not on this computer. `llm::download` gets it")
            }
            Self::Name(message)
            | Self::Settings(message)
            | Self::Weight(message)
            | Self::Input(message)
            | Self::Image(message)
            | Self::Engine(message) => f.write_str(message),
            Self::Tokenizer(_) => f.write_str("cannot use the tokenizer"),
            Self::Safetensors(_) | Self::Gguf(_) => f.write_str("cannot read the weights"),
            Self::Nn(_) => f.write_str("cannot run the model"),
            Self::Hf(_) => f.write_str("cannot get the model"),
            Self::Unsupported { model, feature } => write!(f, "{model} cannot {feature}"),
            Self::Parse(_) => f.write_str("the model wrote something else than expected"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Tokenizer(source) => Some(source),
            Self::Safetensors(source) => Some(source),
            Self::Gguf(source) => Some(source),
            Self::Nn(source) => Some(source),
            Self::Hf(source) => Some(source),
            Self::Parse(source) => Some(source),
            Self::Name(_)
            | Self::NotHere(_)
            | Self::Config(_)
            | Self::Settings(_)
            | Self::Weight(_)
            | Self::Input(_)
            | Self::Image(_)
            | Self::Engine(_)
            | Self::Template(_)
            | Self::Unsupported { .. } => None,
        }
    }
}

impl From<safetensors::Error> for Error {
    fn from(error: safetensors::Error) -> Self {
        Self::Safetensors(error)
    }
}

impl From<gguf::Error> for Error {
    fn from(error: gguf::Error) -> Self {
        Self::Gguf(error)
    }
}

impl From<tokenizer::Error> for Error {
    fn from(error: tokenizer::Error) -> Self {
        Self::Tokenizer(error)
    }
}

impl From<nn::Error> for Error {
    fn from(error: nn::Error) -> Self {
        Self::Nn(error)
    }
}

impl From<hf::Error> for Error {
    fn from(error: hf::Error) -> Self {
        Self::Hf(error)
    }
}
