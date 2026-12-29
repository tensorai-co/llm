#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod config;
mod decoder;
mod engine;
mod error;
mod layers;
mod models;
mod weights;

pub use decoder::{Cache, Decoder, Options};
pub use engine::{Engine, EngineOptions, Finish, Generation, Output, Request};
pub use error::{Error, Result};
/// Finds and downloads models. `llm` uses its settings for downloads.
#[cfg(feature = "hf")]
#[cfg_attr(docsrs, doc(cfg(feature = "hf")))]
pub use hf;
pub use models::{MODELS, Model};
/// The operations that models are built from. `llm` uses its types for devices,
/// tensors and cache pages.
pub use nn;
