use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
};

use crate::{grammar::Grammar, image::Placed};

/// A prompt, and how to continue it.
///
/// ```
/// let request = llm::Request::new([785, 6722, 315])
///     .max_tokens(100)
///     .stop([151645])
///     .temperature(0.6)
///     .top_p(0.95);
/// ```
///
/// Without [`temperature`](Self::temperature), it always takes the most likely
/// token.
#[derive(Debug, Clone)]
#[must_use]
pub struct Request {
    pub(crate) tokens: Vec<u32>,
    pub(crate) max_tokens: usize,
    pub(crate) stop: Vec<u32>,
    pub(crate) sampling: Sampling,
    pub(crate) grammar: Option<Grammar>,
    /// In the order of the prompt
    pub(crate) pictures: Vec<Placed>,
}

/// How to choose a token from its scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sampling {
    /// 0 takes the most likely token
    pub temperature: f32,
    /// How many tokens to choose from. 0 means all
    pub top_k: usize,
    pub top_p: f32,
    /// How likely a token has to be, compared with the most likely one. 0 means all
    pub min_p: f32,
    /// What the scores of earlier tokens are divided by. 1 changes nothing
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Request {
    /// Continues these tokens.
    pub fn new(tokens: impl Into<Vec<u32>>) -> Self {
        Self {
            tokens: tokens.into(),
            max_tokens: usize::MAX,
            stop: Vec::new(),
            sampling: Sampling {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                seed: RandomState::new().build_hasher().finish(),
            },
            grammar: None,
            pictures: Vec::new(),
        }
    }

    /// Replaces the prompt.
    pub(crate) fn tokens(mut self, tokens: Vec<u32>) -> Self {
        self.tokens = tokens;
        self
    }

    /// Says which tokens of the prompt stand for parts of pictures.
    pub(crate) fn pictures(mut self, pictures: Vec<Placed>) -> Self {
        self.pictures = pictures;
        self
    }

    /// The most new tokens. Without it, only the model and the cache are the limit.
    pub fn max_tokens(mut self, count: usize) -> Self {
        self.max_tokens = count;
        self
    }

    /// Only tokens that these rules allow
    pub(crate) fn grammar(mut self, grammar: Option<Grammar>) -> Self {
        self.grammar = grammar;
        self
    }

    /// Stops after any of these tokens. It is the last token of the result.
    pub fn stop(mut self, tokens: impl Into<Vec<u32>>) -> Self {
        self.stop = tokens.into();
        self
    }

    /// Chooses by chance. Below 1, likely tokens become even more likely, and
    /// above 1 less so. 0 always takes the most likely token.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.sampling.temperature = temperature;
        self
    }

    /// Chooses only from this many of the most likely tokens. 0 means all.
    pub fn top_k(mut self, count: usize) -> Self {
        self.sampling.top_k = count;
        self
    }

    /// Chooses only from the most likely tokens that have this probability
    /// together. 1 means all.
    pub fn top_p(mut self, probability: f32) -> Self {
        self.sampling.top_p = probability;
        self
    }

    /// Leaves out tokens with less than this share of the probability that the most likely
    /// one has. 0 means all.
    pub fn min_p(mut self, share: f32) -> Self {
        self.sampling.min_p = share;
        self
    }

    /// Above 1, tokens that are already in the prompt or the result become less
    /// likely. 1 changes nothing.
    pub fn repetition_penalty(mut self, penalty: f32) -> Self {
        self.sampling.repetition_penalty = penalty;
        self
    }

    /// Makes the choices repeatable. The other requests that run at the same time
    /// can still change the scores a little, and so the result.
    pub fn seed(mut self, seed: u64) -> Self {
        self.sampling.seed = seed;
        self
    }
}

impl Sampling {
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1
    }

    /// Says what is wrong, if something is.
    pub fn check(&self) -> Result<(), String> {
        let Self {
            temperature,
            top_p,
            min_p,
            repetition_penalty: penalty,
            ..
        } = *self;
        if !(temperature.is_finite() && temperature >= 0.0) {
            return Err(format!("the temperature cannot be {temperature}"));
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(format!(
                "top_p has to be above 0 and at most 1, not {top_p}"
            ));
        }
        if !(0.0..=1.0).contains(&min_p) {
            return Err(format!("min_p has to be from 0 to 1, not {min_p}"));
        }
        if !(penalty.is_finite() && penalty > 0.0) {
            return Err(format!(
                "the repetition penalty has to be above 0, not {penalty}"
            ));
        }
        Ok(())
    }
}
