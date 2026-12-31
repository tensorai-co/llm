//! HyperCLOVA X Think writes its reasoning as a message of its own:
//!
//! ```text
//! <|im_start|>assistant/think
//! The user asks …<|im_end|>
//! <|im_start|>assistant
//! Hello!<|im_end|><|endofturn|>
//! ```

use tokenizer::Tokenizer;

use crate::chat::{Format, Part, Reader, TokenReader};

#[derive(Clone)]
struct Messages {
    tokenizer: Tokenizer,
    start: Option<u32>,
    end: Option<u32>,
}

struct MessagesReader {
    format: Messages,
    /// The first line of the current message, until it is complete
    header: Option<String>,
    part: Option<Part>,
}

pub(super) fn open(tokenizer: &Tokenizer) -> Box<dyn Format> {
    Box::new(Messages {
        tokenizer: tokenizer.clone(),
        start: tokenizer.token_to_id("<|im_start|>"),
        end: tokenizer.token_to_id("<|im_end|>"),
    })
}

impl Format for Messages {
    fn reader(&self, prompt: &[u32]) -> Reader {
        let mut reader = MessagesReader {
            format: self.clone(),
            header: None,
            part: Some(Part::Text),
        };
        // The prompt ends with the start of a message, and sometimes with its whole first
        // line.
        let start = prompt.iter().rposition(|&token| self.start == Some(token));
        for &token in start.map_or(&[][..], |start| &prompt[start..]) {
            reader.read(token);
        }
        Reader::Tokens(Box::new(reader))
    }
}

/// What a message is, by its first line. `None` if it is for a tool.
fn part(header: &str) -> Option<Part> {
    match header.trim() {
        header if header.contains("->") => None,
        header if header.ends_with("/think") => Some(Part::Reasoning),
        _ => Some(Part::Text),
    }
}

impl TokenReader for MessagesReader {
    fn read(&mut self, token: u32) -> Option<Part> {
        if self.format.start == Some(token) {
            (self.header, self.part) = (Some(String::new()), None);
        } else if self.format.end == Some(token) {
            (self.header, self.part) = (None, None);
        } else if let Some(header) = &mut self.header {
            let bytes = self.format.tokenizer.token_bytes(token).unwrap_or_default();
            header.push_str(&String::from_utf8_lossy(bytes));
            if header.contains('\n') {
                self.part = part(header);
                self.header = None;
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

    fn read(prompt: &str, answer: &str) -> (String, String) {
        let tokens = ["<|im_start|>", "<|im_end|>", "<|endofturn|>"];
        let prompt = format!("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant{prompt}");
        testing::read(&testing::tokenizer(&tokens), open, (&prompt, answer), &[])
    }

    #[test]
    fn the_reasoning_is_a_message() {
        let answer = "/think\nA greeting.\nEasy.<|im_end|>\n\
            <|im_start|>assistant\nHello!\nBye.<|im_end|><|endofturn|>";
        let expected = ("A greeting.\nEasy.".into(), "Hello!\nBye.".into());
        assert_eq!(read("", answer), expected);
        // The prompt can also begin the reasoning.
        let rest = answer.strip_prefix("/think\n").unwrap();
        assert_eq!(read("/think\n", rest), expected);
        // Or it has no reasoning.
        assert_eq!(read("", "\nHello!<|im_end|>"), ("".into(), "Hello!".into()));
        let closed = "/think\n<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(read(closed, "Hello!"), ("".into(), "Hello!".into()));
        // It had no time to answer.
        assert_eq!(read("", "/think\nHm"), ("Hm".into(), "".into()));
        assert_eq!(read("", "/thi"), ("".into(), "".into()));
    }

    #[test]
    fn messages_for_tools_are_not_text() {
        let answer = "\nI look it up.<|im_end|>\n\
            <|im_start|>assistant -> tool/function_call\n[{}]<|im_end|>";
        assert_eq!(read("", answer), ("".into(), "I look it up.".into()));
    }
}
