use std::{fmt, io, path::PathBuf};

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
    /// The engine had to end a request.
    Engine(String),
    /// The chat template is missing or not valid, or does not accept the messages.
    Template(String),
    /// Text could not be turned into tokens, or back.
    Tokenizer(tokenizer::Error),
    /// A weight file is not valid.
    Safetensors(safetensors::Error),
    /// An operation failed, for example because the device is out of memory.
    Nn(nn::Error),
    /// The model could not be found or downloaded.
    #[cfg(feature = "hf")]
    #[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
    Hf(hf::Error),
}

/// A result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, .. } => write!(f, "cannot read {}", path.display()),
            Self::Config(message) => write!(f, "config.json: {message}"),
            Self::Template(message) => write!(f, "chat template: {message}"),
            Self::Settings(message)
            | Self::Weight(message)
            | Self::Input(message)
            | Self::Engine(message) => f.write_str(message),
            Self::Tokenizer(_) => f.write_str("cannot use the tokenizer"),
            Self::Safetensors(_) => f.write_str("cannot read the weights"),
            Self::Nn(_) => f.write_str("cannot run the model"),
            #[cfg(feature = "hf")]
            Self::Hf(_) => f.write_str("cannot get the model from Hugging Face"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Tokenizer(source) => Some(source),
            Self::Safetensors(source) => Some(source),
            Self::Nn(source) => Some(source),
            #[cfg(feature = "hf")]
            Self::Hf(source) => Some(source),
            Self::Config(_)
            | Self::Settings(_)
            | Self::Weight(_)
            | Self::Input(_)
            | Self::Engine(_)
            | Self::Template(_) => None,
        }
    }
}

impl From<safetensors::Error> for Error {
    fn from(error: safetensors::Error) -> Self {
        Self::Safetensors(error)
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

#[cfg(feature = "hf")]
impl From<hf::Error> for Error {
    fn from(error: hf::Error) -> Self {
        Self::Hf(error)
    }
}
