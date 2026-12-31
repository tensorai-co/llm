//! gpt-oss answers in several messages. Each one has a header that says who it is for:
//!
//! ```text
//! <|channel|>analysis<|message|>The user asks …<|end|>
//! <|start|>assistant<|channel|>final<|message|>Hello!<|return|>
//! ```

use tokenizer::Tokenizer;

use crate::chat::{Format, Part, Reader, TokenReader};

#[derive(Clone)]
struct Harmony {
    tokenizer: Tokenizer,
    start: Option<u32>,
    message: Option<u32>,
    end: Option<u32>,
}

struct HarmonyReader {
    format: Harmony,
    /// The header of the current message, until it is complete
    header: Option<Vec<u32>>,
    part: Option<Part>,
}

pub(super) fn open(tokenizer: &Tokenizer) -> Box<dyn Format> {
    Box::new(Harmony {
        tokenizer: tokenizer.clone(),
        start: tokenizer.token_to_id("<|start|>"),
        message: tokenizer.token_to_id("<|message|>"),
        end: tokenizer.token_to_id("<|end|>"),
    })
}

impl Format for Harmony {
    fn reader(&self, _: &[u32]) -> Reader {
        // The prompt ends with `<|start|>assistant`.
        Reader::Tokens(Box::new(HarmonyReader {
            format: self.clone(),
            header: Some(Vec::new()),
            part: None,
        }))
    }
}

impl Harmony {
    /// Who a message is for, by its header
    fn part(&self, header: &[u32]) -> Option<Part> {
        let mut bytes = Vec::new();
        for &token in header {
            bytes.extend(self.tokenizer.token_bytes(token).unwrap_or_default());
        }
        let header = String::from_utf8_lossy(&bytes);
        let channel = header.split("<|channel|>").nth(1).unwrap_or_default();
        if header.contains("to=") {
            // For a tool
            None
        } else if channel.trim_start().starts_with("analysis") {
            Some(Part::Reasoning)
        } else {
            // `final`, or `commentary` about what it does next
            Some(Part::Text)
        }
    }
}

impl TokenReader for HarmonyReader {
    fn read(&mut self, token: u32) -> Option<Part> {
        let token_is = |other: Option<u32>| other == Some(token);
        if token_is(self.format.start) {
            self.header = Some(Vec::new());
        } else if token_is(self.format.end) {
            self.part = None;
        } else if let Some(header) = &mut self.header {
            if token_is(self.format.message) {
                self.part = self.format.part(header);
                self.header = None;
            } else {
                header.push(token);
            }
        } else {
            return self.part;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::open;
    use crate::chat::testing;

    fn read(answer: &str) -> (String, String) {
        let tokens = [
            "<|start|>",
            "<|message|>",
            "<|end|>",
            "<|channel|>",
            "<|return|>",
        ];
        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        testing::read(&testing::tokenizer(&tokens), open, (prompt, answer), &[])
    }

    #[test]
    fn separates_the_messages() {
        let answer = "<|channel|>analysis<|message|>A greeting.<|end|>\
            <|start|>assistant<|channel|>final<|message|>Hello!<|return|>";
        assert_eq!(read(answer), ("A greeting.".into(), "Hello!".into()));
        // Without reasoning
        let answer = "<|channel|>final<|message|> Hello!";
        assert_eq!(read(answer), ("".into(), " Hello!".into()));
        // It ends in a header.
        let answer = "<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>fi";
        assert_eq!(read(answer), ("Hm.".into(), "".into()));
    }

    #[test]
    fn several_messages_for_the_same_reader() {
        let answer = "<|channel|>analysis<|message|>One.<|end|>\
            <|start|>assistant<|channel|>commentary<|message|>I look it up.<|end|>\
            <|start|>assistant<|channel|>analysis<|message|>Two.<|end|>\
            <|start|>assistant to=functions.search<|channel|>commentary json<|message|>{}<|end|>\
            <|start|>assistant<|channel|>final<|message|>Done.<|return|>";
        let expected = ("One.\n\nTwo.".into(), "I look it up.\n\nDone.".into());
        assert_eq!(read(answer), expected);
    }
}
