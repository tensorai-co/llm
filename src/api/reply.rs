use std::{collections::VecDeque, fmt};

use serde::de::DeserializeOwned;

use crate::{
    Error, Finish, Generation, Message, Result, ToolCall,
    chat::{Answer, Piece},
};

/// Something that happened while the model writes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Event {
    /// More of the answer
    Text(String),
    /// More of what the model thinks before it answers
    Reasoning(String),
    /// The model asks for a function. It comes when the call is complete.
    ToolCall(ToolCall),
    /// The end. Nothing comes after it.
    Done(Summary),
}

/// How a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Summary {
    /// Why it ended
    pub finish: Finish,
    /// How many tokens the model read
    pub prompt_tokens: usize,
    /// How many tokens it wrote, with reasoning and control tokens
    pub tokens: usize,
    /// How many of them were reasoning
    pub reasoning_tokens: usize,
}

/// Everything that a model wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    text: String,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
    summary: Summary,
}

impl Reply {
    /// Before the first event
    pub(super) fn new() -> Self {
        let summary = Summary {
            finish: Finish::Length,
            prompt_tokens: 0,
            tokens: 0,
            reasoning_tokens: 0,
        };
        Self {
            text: String::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            summary,
        }
    }

    /// The answer
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The answer, without copying it
    pub fn into_text(self) -> String {
        self.text
    }

    /// Reads the answer as JSON, see [`TextRequest::json_schema`](crate::TextRequest::json_schema).
    pub fn parse<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_str(&self.text).map_err(Error::Parse)
    }

    /// What the model thought before it answered, if it did
    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    /// The functions that the model asks for, see [`TextRequest::tools`](crate::TextRequest::tools)
    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    /// Why it ended, and how many tokens there were
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// The reply as a message, to continue the chat.
    pub fn message(&self) -> Message {
        let mut message = Message::assistant(&*self.text);
        message.reasoning.clone_from(&self.reasoning);
        message.tool_calls.clone_from(&self.tool_calls);
        message
    }

    pub(super) fn add(&mut self, event: Event) {
        match event {
            Event::Text(text) => self.text += &text,
            Event::Reasoning(text) => *self.reasoning.get_or_insert_default() += &text,
            Event::ToolCall(call) => self.tool_calls.push(call),
            Event::Done(summary) => self.summary = summary,
        }
    }
}

/// A reply, piece by piece.
///
/// It is an iterator that waits for each piece. In async code, use
/// [`recv`](Self::recv) instead. Dropping it cancels the request.
///
/// The pieces never split a character. The end of a piece is held back if it could be the
/// beginning of a stop word.
#[must_use = "dropping this cancels the request"]
pub struct ReplyStream {
    /// `None` after the end
    generation: Option<Generation>,
    answer: Answer,
    /// Tokens that end the answer, and are not part of it
    ends: Vec<u32>,
    events: VecDeque<Event>,
    pieces: Vec<Piece>,
    prompt_tokens: usize,
    tokens: usize,
    reasoning_tokens: usize,
    /// How many calls are still allowed
    calls: usize,
}

impl ReplyStream {
    pub(super) fn new(
        generation: Generation,
        answer: Answer,
        ends: Vec<u32>,
        prompt_tokens: usize,
        calls: usize,
    ) -> Self {
        Self {
            generation: Some(generation),
            answer,
            ends,
            events: VecDeque::new(),
            pieces: Vec::new(),
            prompt_tokens,
            tokens: 0,
            reasoning_tokens: 0,
            calls,
        }
    }

    /// What is next, or `None` after the end. This works with any async runtime.
    pub async fn recv(&mut self) -> Option<Result<Event>> {
        loop {
            if let Some(event) = self.events.pop_front() {
                return Some(Ok(event));
            }
            let token = self.generation.as_mut()?.recv().await;
            if let Err(error) = self.add(token) {
                return Some(Err(error));
            }
        }
    }

    /// Takes the next token, or the end.
    fn add(&mut self, token: Option<Result<u32>>) -> Result<()> {
        let mut finish = match token {
            Some(Ok(token)) => {
                self.tokens += 1;
                let is_word =
                    !self.ends.contains(&token) && self.answer.push(token, &mut self.pieces);
                self.reasoning_tokens += usize::from(self.answer.is_reasoning());
                is_word.then_some(Finish::Stop)
            }
            Some(Err(error)) => {
                self.generation = None;
                return Err(error);
            }
            None => {
                let finish = self.generation.as_ref().and_then(Generation::finish);
                let is_word = self.answer.finish(&mut self.pieces);
                if is_word {
                    Some(Finish::Stop)
                } else {
                    finish.or(Some(Finish::Length))
                }
            }
        };
        for piece in self.pieces.drain(..) {
            let event = match piece {
                Piece::Text(text) => Event::Text(text),
                Piece::Reasoning(text) => Event::Reasoning(text),
                Piece::Call(call) => {
                    self.calls -= 1;
                    Event::ToolCall(call)
                }
            };
            self.events.push_back(event);
            if self.calls == 0 {
                // If the limit has cut it, that is what counts.
                finish.get_or_insert(Finish::Stop);
                break;
            }
        }
        if let Some(finish) = finish {
            // This also cancels the request, if a stop word ended it.
            self.generation = None;
            self.events.push_back(Event::Done(Summary {
                finish,
                prompt_tokens: self.prompt_tokens,
                tokens: self.tokens,
                reasoning_tokens: self.reasoning_tokens,
            }));
        }
        Ok(())
    }
}

impl Iterator for ReplyStream {
    type Item = Result<Event>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(event) = self.events.pop_front() {
                return Some(Ok(event));
            }
            let token = self.generation.as_mut()?.next();
            if let Err(error) = self.add(token) {
                return Some(Err(error));
            }
        }
    }
}

impl fmt::Debug for ReplyStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplyStream")
            .field("prompt_tokens", &self.prompt_tokens)
            .field("tokens", &self.tokens)
            .finish_non_exhaustive()
    }
}
