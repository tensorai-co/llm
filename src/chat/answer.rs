use tokenizer::{DecodeStream, Tokenizer};

use super::{Part, Reader, StopWords};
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
}

/// A piece of an answer
pub(crate) type Piece = (Part, String);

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
        })
    }

    /// Adds a token. Returns whether a stop word was found, and nothing may follow.
    pub fn push(&mut self, token: u32, pieces: &mut Vec<Piece>) -> bool {
        let part = match &mut self.reader {
            Some(Reader::Tokens(reader)) => reader.read(token),
            Some(Reader::Text(tags)) => {
                let Ok(Some(text)) = self.decoder.push(token) else {
                    return false;
                };
                let found = tags.push(&text);
                return self.add_all(found, pieces);
            }
            None => Some(Part::Text),
        };
        if part != self.part {
            if self.close(pieces) {
                return true;
            }
            self.decoder = self.tokenizer.decode_stream();
            if let Some(part) = part {
                self.open(part);
            }
        }
        // Models can have more scores than tokens. The others have no text.
        match (part, self.decoder.push(token)) {
            (Some(part), Ok(Some(text))) => self.add(part, &text, pieces),
            _ => false,
        }
    }

    /// Adds parts that were found in the text.
    fn add_all(&mut self, found: Vec<Piece>, pieces: &mut Vec<Piece>) -> bool {
        found.into_iter().any(|(part, text)| {
            if text.is_empty() {
                return false;
            }
            if self.part != Some(part) {
                // Its last text is already here.
                self.end(pieces);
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
        if !is_end {
            self.end(pieces);
        }
        is_end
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
        } else {
            self.end(pieces);
        }
        is_end
    }

    /// Ends the part, without anything else.
    fn end(&mut self, pieces: &mut Vec<Piece>) {
        self.spaces.clear();
        if self.part.take() == Some(Part::Text) {
            emit(Part::Text, self.stop.finish(), pieces);
        }
    }

    fn add(&mut self, part: Part, text: &str, pieces: &mut Vec<Piece>) -> bool {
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
                emit(part, text, pieces);
                false
            }
            Part::Text => {
                let (text, is_end) = self.stop.push(&text);
                emit(part, text, pieces);
                is_end
            }
        }
    }
}

fn emit(part: Part, text: String, pieces: &mut Vec<Piece>) {
    if !text.is_empty() {
        pieces.push((part, text));
    }
}
