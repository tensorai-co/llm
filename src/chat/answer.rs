use tokenizer::{DecodeStream, Tokenizer};

use super::{Calls, Part, Reader, StopWords, ToolCall, calls::Split};
use crate::Result;

/// Turns the tokens of an answer into the text of its parts.
pub(crate) struct Answer {
    tokenizer: Tokenizer,
    /// Without it, everything is text.
    reader: Option<Reader>,
    stop: StopWords,
    decoder: DecodeStream,
    part: Option<Part>,
    /// Whether there was a part before
    is_open: bool,
    /// Which parts have text already
    seen: Vec<Part>,
    /// Leave out spaces until something else comes.
    trim: bool,
    /// Spaces that are left out if nothing else comes
    spaces: String,
    /// Finds calls, if the request has tools
    calls: Option<Calls>,
    /// The text of a message for a tool
    message: String,
    /// Who it is for
    tool: Option<String>,
}

/// A piece of an answer
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    Text(String),
    Reasoning(String),
    Call(ToolCall),
}

impl Answer {
    /// An answer in a chat.
    pub fn new(tokenizer: &Tokenizer, reader: Reader, stop: StopWords) -> Self {
        Self {
            tokenizer: tokenizer.clone(),
            reader: Some(reader),
            stop,
            decoder: tokenizer.decode_stream(),
            part: None,
            is_open: false,
            seen: Vec::new(),
            trim: false,
            spaces: String::new(),
            calls: None,
            message: String::new(),
            tool: None,
        }
    }

    /// The text after a prompt without a chat.
    pub fn continued(tokenizer: &Tokenizer, prompt: &[u32], stop: StopWords) -> Result<Self> {
        // A word can begin in the prompt, even a character.
        let mut decoder = tokenizer.decode_stream();
        for &token in prompt {
            decoder.push(token)?;
        }
        Ok(Self {
            tokenizer: tokenizer.clone(),
            reader: None,
            stop,
            decoder,
            part: Some(Part::Text),
            is_open: true,
            seen: Vec::new(),
            trim: false,
            spaces: String::new(),
            calls: None,
            message: String::new(),
            tool: None,
        })
    }

    /// Looks for calls of tools. Without this, they are ordinary text.
    pub fn with_calls(mut self, calls: Calls) -> Self {
        self.calls = Some(calls);
        self
    }

    /// The text that is complete with this token
    fn decode(&mut self, token: u32) -> Option<String> {
        let mark = self.calls.as_ref().and_then(|calls| calls.text(token));
        let Some(mark) = mark else {
            // Models can have more scores than tokens. The others have no text.
            return self.decoder.push(token).ok().flatten();
        };
        let decoder = std::mem::replace(&mut self.decoder, self.tokenizer.decode_stream());
        Some(decoder.finish() + &mark)
    }

    /// Whether the last token was reasoning
    pub fn is_reasoning(&self) -> bool {
        self.part == Some(Part::Reasoning)
    }

    /// Adds a token. Returns whether a stop word was found, and nothing may follow.
    pub fn push(&mut self, token: u32, pieces: &mut Vec<Piece>) -> bool {
        let is_call = self
            .calls
            .as_ref()
            .is_some_and(|calls| calls.is_start(token));
        let part = match &mut self.reader {
            Some(Reader::Tokens(reader)) => {
                if is_call {
                    reader.call();
                }
                reader.read(token)
            }
            Some(Reader::Text(_)) => {
                let text = self.decode(token);
                let Some(Reader::Text(tags)) = &mut self.reader else {
                    return false;
                };
                let found = text.map(|text| tags.push(&text));
                return self.add_all(found.unwrap_or_default(), pieces);
            }
            None => Some(Part::Text),
        };
        if part != self.part {
            if self.close(pieces) {
                return true;
            }
            self.decoder = self.tokenizer.decode_stream();
            if let Some(part) = part {
                if let (Part::Call, Some(Reader::Tokens(reader))) = (part, &self.reader) {
                    self.tool = reader.tool().map(str::to_owned);
                }
                self.open(part);
            }
        }
        let Some(part) = part else {
            return false;
        };
        let text = self.decode(token).unwrap_or_default();
        self.add(part, &text, pieces)
    }

    /// Adds parts that were found in the text.
    fn add_all(&mut self, found: Vec<(Part, String)>, pieces: &mut Vec<Piece>) -> bool {
        found.into_iter().any(|(part, text)| {
            if text.is_empty() {
                return false;
            }
            if self.part != Some(part) {
                // Its last text is already here.
                if self.end(pieces) {
                    return true;
                }
                self.open(part);
            }
            self.add(part, &text, pieces)
        })
    }

    /// Ends the answer. Returns whether a stop word was found.
    pub fn finish(&mut self, pieces: &mut Vec<Piece>) -> bool {
        let Some(Reader::Text(tags)) = &mut self.reader else {
            return self.close(pieces);
        };
        let decoder = std::mem::replace(&mut self.decoder, self.tokenizer.decode_stream());
        let mut found = tags.push(&decoder.finish());
        found.push(tags.finish());
        let is_end = self.add_all(found, pieces);
        is_end || self.end(pieces)
    }

    fn open(&mut self, part: Part) {
        self.part = Some(part);
        // The line breaks around reasoning are not part of anything.
        self.trim = std::mem::replace(&mut self.is_open, true) || part == Part::Reasoning;
        if self.seen.contains(&part) {
            self.spaces = "\n\n".into();
        }
    }

    fn close(&mut self, pieces: &mut Vec<Piece>) -> bool {
        let Some(part) = self.part else {
            return false;
        };
        let decoder = std::mem::replace(&mut self.decoder, self.tokenizer.decode_stream());
        let is_end = self.add(part, &decoder.finish(), pieces);
        if is_end {
            self.part = None;
            self.spaces.clear();
            return true;
        }
        self.end(pieces)
    }

    /// Ends the part, without anything else.
    fn end(&mut self, pieces: &mut Vec<Piece>) -> bool {
        self.spaces.clear();
        match (self.part.take(), &mut self.calls) {
            (Some(Part::Text), calls) => {
                let found = calls.as_mut().map(Calls::finish).unwrap_or_default();
                if self.add_split(found, pieces) {
                    return true;
                }
                emit(Piece::Text(self.stop.finish()), pieces);
            }
            (Some(Part::Call), Some(calls)) => {
                let message = std::mem::take(&mut self.message);
                let found = calls.message(self.tool.take().as_deref(), &message);
                self.add_split(found, pieces);
            }
            _ => self.message.clear(),
        }
        false
    }

    /// Adds text that was searched for calls.
    fn add_split(&mut self, found: Vec<Split>, pieces: &mut Vec<Piece>) -> bool {
        found.into_iter().any(|part| match part {
            Split::Text(text) => {
                let (text, is_end) = self.stop.push(&text);
                emit(Piece::Text(text), pieces);
                is_end
            }
            Split::Call(call) => {
                emit(Piece::Text(self.stop.finish()), pieces);
                pieces.push(Piece::Call(call));
                false
            }
        })
    }

    fn add(&mut self, part: Part, text: &str, pieces: &mut Vec<Piece>) -> bool {
        if part == Part::Call {
            self.message.push_str(text);
            return false;
        }
        let text = if self.trim { text.trim_start() } else { text };
        if text.is_empty() {
            return false;
        }
        self.trim = false;
        if !self.seen.contains(&part) {
            self.seen.push(part);
        }
        let mut text = std::mem::take(&mut self.spaces) + text;
        match part {
            Part::Reasoning => {
                self.spaces = text.split_off(text.trim_end().len());
                emit(Piece::Reasoning(text), pieces);
                false
            }
            Part::Text | Part::Call => {
                let found = match &mut self.calls {
                    Some(calls) => calls.push(&text),
                    None => vec![Split::Text(text)],
                };
                self.add_split(found, pieces)
            }
        }
    }
}

fn emit(piece: Piece, pieces: &mut Vec<Piece>) {
    if let Piece::Text(text) | Piece::Reasoning(text) = &piece
        && text.is_empty()
    {
        return;
    }
    pieces.push(piece);
}
