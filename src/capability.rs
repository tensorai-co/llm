//! What a model can do. The names are the same in the list of models, in errors and in the API
//! of `ollm`.

use std::fmt;

use serde::{Deserialize, Serialize};

/// A kind of input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Modality {
    /// `text`
    Text,
    /// `image`
    Image,
    /// `video`
    Video,
    /// `audio`
    Audio,
}

/// Something that only some models can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Capability {
    /// `tools`: it can ask the app to call a function, and read the result.
    Tools,
    /// `reasoning`: it can think before it answers.
    Reasoning,
    /// `structured_outputs`: the answer always follows a JSON schema.
    StructuredOutputs,
}

/// What a request needs from a model, see [`Error::Unsupported`](crate::Error::Unsupported).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Feature {
    /// To read this kind of input
    Input(Modality),
    /// To do this
    Capability(Capability),
    /// To answer without reasoning. Some models always do it.
    NoReasoning,
}

impl Modality {
    /// The name in lists of models.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

impl Capability {
    /// The name in lists of models.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tools => "tools",
            Self::Reasoning => "reasoning",
            Self::StructuredOutputs => "structured_outputs",
        }
    }
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What the model cannot do, such as `use tools`
impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Input(Modality::Text) => "read text",
            Self::Input(Modality::Image) => "read pictures",
            Self::Input(Modality::Video) => "read videos",
            Self::Input(Modality::Audio) => "read sound",
            Self::Capability(Capability::Tools) => "use tools",
            Self::Capability(Capability::Reasoning) => "reason",
            Self::Capability(Capability::StructuredOutputs) => "follow a schema",
            Self::NoReasoning => "answer without reasoning",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_the_same_everywhere() {
        use Capability::{Reasoning, StructuredOutputs, Tools};
        use Modality::{Audio, Image, Text, Video};
        for modality in [Text, Image, Video, Audio] {
            let name = serde_json::to_value(modality).unwrap();
            assert_eq!(name, modality.as_str());
        }
        for capability in [Tools, Reasoning, StructuredOutputs] {
            let name = serde_json::to_value(capability).unwrap();
            assert_eq!(name, capability.as_str());
        }
    }
}
