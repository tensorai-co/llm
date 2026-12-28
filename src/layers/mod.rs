//! Layers that more than one model uses. A layer that only one model has is in
//! that model's folder.

mod attention;
mod gated;

pub(crate) use attention::Attention;
pub(crate) use gated::Gated;
