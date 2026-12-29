#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod config;
mod decoder;
mod error;
mod layers;
mod models;
mod weights;

pub use decoder::{Cache, Decoder, Options};
pub use error::{Error, Result};
pub use models::{MODELS, Model};
/// The operations that models are built from. `llm` uses its types for devices,
/// tensors and cache pages.
pub use nn;
