//! Answers of several messages. Each one has a header that says what it is:
//!
//! ```text
//! <|start|>assistant to=self<|message|>The user asks …<|eom|>
//! <|start|>assistant to=user<|message|>Hello!<|eot|>
//! ```

use tokenizer::Tokenizer;

use super::{
    Answers, Format, Part, Reader, Text, TokenReader, calls::in_rules, mark, marks, until,
};
use crate::{
    Result,
    grammar::{Id, Nodes},
};

/// How a model writes its messages.
pub(crate) struct Headers {
    /// The control token that begins a message
    pub start: &'static str,
    /// The control tokens that can end a header
    pub opens: &'static [&'static str],
    /// What ends a message. The last one of an answer can end in another way.
    pub end: &'static str,
    /// The whole header of reasoning
    pub reasoning: &'static str,
    /// The whole header of text
    pub text: &'static str,
    pub calls: CallHeader,
    /// What a message is, by its header with the token that ends it
    pub part: fn(&str) -> Part,
}

/// Where a call is.
pub(crate) enum CallHeader {
    /// After this header, which is the same for all
    Same(&'static str),
    /// In a message of its own for each call. This is what comes before and after the arguments
    /// of a tool.
    Own(fn(&str) -> [String; 2]),
}

/// Reads and writes such messages.
pub(crate) fn messages(tokenizer: &Tokenizer, headers: &'static Headers) -> Box<dyn Format> {
    let id = |token: &str| tokenizer.token_to_id(token);
    Box::new(Messages {
        headers,
        start: id(headers.start),
        opens: headers.opens.iter().filter_map(|open| id(open)).collect(),
        end: id(headers.end),
        tokenizer: tokenizer.clone(),
    })
}

#[derive(Clone)]
struct Messages {
    headers: &'static Headers,
    start: Option<u32>,
    opens: Vec<u32>,
    end: Option<u32>,
    tokenizer: Tokenizer,
}

struct MessagesReader {
    format: Messages,
    /// The header of the current message, until it is complete
    header: Option<String>,
    part: Option<Part>,
}

impl Messages {
    /// The message that the prompt has already begun
    fn begun<'a>(&self, prompt: &'a [u32]) -> &'a [u32] {
        let start = prompt.iter().rposition(|&token| self.start == Some(token));
        let message = start.map_or(&[][..], |start| &prompt[start..]);
        if message.iter().any(|&token| self.end == Some(token)) {
            return &[];
        }
        message
    }
}

impl Format for Messages {
    fn reader(&self, prompt: &[u32]) -> Reader {
        let mut reader = MessagesReader {
            format: self.clone(),
            header: None,
            part: None,
        };
        for &token in self.begun(prompt) {
            reader.read(token);
        }
        Reader::Tokens(Box::new(reader))
    }

    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        let tokenizer = &self.tokenizer;
        let begun = in_rules(tokenizer, self.begun(prompt));
        let end = mark(tokenizer, nodes, self.headers.end)?;

        // Each message with its header, and without what the prompt has of it
        let mut last = Vec::new();
        let mut rest = Vec::new();
        let mut add = |nodes: &mut Nodes, header: &str, message: Id| -> Result<()> {
            let header = marks(tokenizer, header)?;
            if let Some(header) = header.strip_prefix(&begun[..]) {
                let header = nodes.text(header);
                rest.push(nodes.sequence([header, message]));
            }
            let header = nodes.text(header);
            last.push(nodes.sequence([header, message]));
            Ok(())
        };
        if let Some(text) = answers.text {
            let text = match text {
                // A new message could be anything.
                Text::Any => nodes.without(&marks(tokenizer, self.headers.start)?),
                Text::Rule(text) => {
                    let end = nodes.optional(end);
                    nodes.sequence([text, end])
                }
            };
            add(nodes, self.headers.text, text)?;
        }
        match (&self.headers.calls, &answers.calls) {
            (CallHeader::Same(header), Some((start, calls))) => {
                let start = nodes.text(start);
                let calls = nodes.sequence([start, *calls]);
                add(nodes, header, calls)?;
            }
            (CallHeader::Own(around), Some(_)) => {
                let mut calls = Vec::new();
                for (name, arguments) in &answers.tools {
                    let [before, after] = around(name);
                    let after = mark(tokenizer, nodes, &after)?;
                    calls.push((before, nodes.sequence([*arguments, after])));
                }
                let mut whole = Vec::new();
                for (before, call) in &calls {
                    let before = mark(tokenizer, nodes, before)?;
                    whole.push(nodes.sequence([before, *call]));
                }
                let more = nodes.choice(whole);
                let more = nodes.sequence([end, more]);
                let most = if answers.is_parallel { None } else { Some(0) };
                let more = nodes.repeat(more, 0, most);
                let end = nodes.optional(end);
                for (before, call) in calls {
                    let call = nodes.sequence([call, more, end]);
                    add(nodes, &before, call)?;
                }
            }
            (_, None) => {}
        }

        let last = nodes.choice(last);
        let thought = until(tokenizer, nodes, self.headers.end)?;
        let header = marks(tokenizer, self.headers.reasoning)?;
        let whole = nodes.text(&header);
        let reasoning = nodes.sequence([whole, thought]);
        let more = nodes.repeat(reasoning, 0, None);
        if let Some(header) = header.strip_prefix(&begun[..]) {
            let header = nodes.text(header);
            rest.push(nodes.sequence([header, thought, more, last]));
        }
        Ok(nodes.choice(rest))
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
            if self.format.opens.contains(&token) {
                self.part = Some((self.format.headers.part)(header));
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
    use super::*;
    use crate::chat::testing;

    const HEADERS: Headers = Headers {
        start: "<|start|>",
        opens: &["<|message|>"],
        end: "<|eom|>",
        reasoning: "<|start|>assistant to=self<|message|>",
        text: "<|start|>assistant to=user<|message|>",
        calls: CallHeader::Own(|name| [name.into(), String::new()]),
        part: |header| match header {
            _ if header.contains("to=self") => Part::Reasoning,
            _ => Part::Text,
        },
    };

    fn read(prompt: &str, answer: &str) -> (String, String) {
        let tokens = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
        let prompt = format!("<|start|>user<|message|>Hi<|eot|>{prompt}");
        let open = |tokenizer: &Tokenizer| messages(tokenizer, &HEADERS);
        testing::read(&testing::tokenizer(&tokens), open, (&prompt, answer), &[])
    }

    #[test]
    fn the_header_says_what_a_message_is() {
        let parts = |reasoning: &str, text: &str| (reasoning.into(), text.into());
        let start = "<|start|>assistant";
        let answer = " to=self<|message|>A greeting.<|eom|>\
            <|start|>assistant to=user<|message|>Hello!<|eot|>";
        assert_eq!(read(start, answer), parts("A greeting.", "Hello!"));
        // The prompt can have nothing or more of the first message.
        let whole = format!("{start}{answer}");
        assert_eq!(read("", &whole), parts("A greeting.", "Hello!"));
        let open = "<|start|>assistant to=self<|message|>";
        let rest = answer.strip_prefix(" to=self<|message|>").unwrap();
        assert_eq!(read(open, rest), parts("A greeting.", "Hello!"));
        let closed = "<|start|>assistant to=self<|message|><|eom|>";
        let text = "<|start|>assistant to=user<|message|>Hello!";
        assert_eq!(read(closed, text), parts("", "Hello!"));
        // It had no time to answer.
        assert_eq!(read(start, " to=self<|message|>Hm"), parts("Hm", ""));
        assert_eq!(read(start, " to=se"), parts("", ""));
    }
}
