#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod api;
mod capability;
pub mod catalog;
mod chat;
mod config;
mod decoder;
mod engine;
mod error;
mod grammar;
mod image;
mod layers;
mod models;
mod weights;

pub use api::{Event, Model, ModelOptions, Reply, ReplyStream, Summary, TextRequest};
pub use capability::{Capability, Feature, Modality};
pub use catalog::download;
pub use chat::{Content, Message, Messages, ReasoningEffort, Role, Tool, ToolCall, ToolChoice};
pub use decoder::{Cache, Decoder, Options};
pub use engine::{Engine, EngineOptions, Finish, Generation, Output, Request};
pub use error::{Error, Result};
/// How far a download is, see [`catalog::Entry::download`].
pub use hf::Progress;
pub use image::Image;
#[doc(hidden)] // for tests
pub use models::{MODELS, ModelKind};
/// The operations that models are built from. `llm` uses its types for devices,
/// tensors and cache pages.
pub use nn;
/// Turns text into tokens. `llm` uses its type for the tokenizer of a model.
pub use tokenizer;
