//! HyperCLOVA X Think writes its reasoning as a message of its own:
//!
//! ```text
//! <|im_start|>assistant/think
//! The user asks …<|im_end|>
//! <|im_start|>assistant
//! Hello!<|im_end|><|endofturn|>
//! ```

use tokenizer::Tokenizer;

use crate::{
    Result,
    chat::{Answers, Format, Part, Reader, Text, TokenReader, mark, marks, until},
    grammar::{Id, Nodes},
};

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

    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        // What the prompt has of the first line
        let start = prompt.iter().rposition(|&token| self.start == Some(token));
        let bytes = start.map_or(&[][..], |start| &prompt[start + 1..]).iter();
        let bytes = bytes.filter_map(|&token| self.tokenizer.token_bytes(token));
        let line: Vec<u8> = bytes.flat_map(<[u8]>::to_vec).collect();
        let line = String::from_utf8_lossy(&line);
        let line = line.strip_prefix("assistant").unwrap_or(&line);

        let mut last = Vec::new();
        // The rest of the first line, if there is one, and the message
        let mut add = |nodes: &mut Nodes, header: &str, message: Id| {
            if let Some(rest) = header.strip_prefix(line) {
                let rest = nodes.text(rest);
                last.push(nodes.sequence([rest, message]));
            }
            let header = nodes.text(header);
            nodes.sequence([header, message])
        };
        let mut after = Vec::new();
        if let Some(text) = answers.text {
            let text = match text {
                Text::Any => nodes.without(&marks(&self.tokenizer, "<|im_start|>")?),
                Text::Rule(text) => text,
            };
            after.push(add(nodes, "\n", text));
        }
        if let Some((_, calls)) = answers.calls {
            after.push(add(nodes, " -> tool/function_call\n", calls));
        }
        let after = nodes.choice(after);
        let reasoning = until(&self.tokenizer, nodes, "<|im_end|>")?;
        let next = mark(&self.tokenizer, nodes, "\n<|im_start|>assistant")?;
        let reasoning = nodes.sequence([reasoning, next, after]);
        add(nodes, "/think\n", reasoning);
        Ok(nodes.choice(last))
    }
}

/// What a message is, by its first line
fn part(header: &str) -> Part {
    match header.trim() {
        header if header.contains("->") => Part::Call,
        header if header.ends_with("/think") => Part::Reasoning,
        _ => Part::Text,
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
                self.part = Some(part(header));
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
