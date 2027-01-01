//! gpt-oss answers in several messages. Each one has a header that says who it is for:
//!
//! ```text
//! <|channel|>analysis<|message|>The user asks …<|end|>
//! <|start|>assistant<|channel|>final<|message|>Hello!<|return|>
//! ```

use tokenizer::Tokenizer;

use crate::{
    Result,
    chat::{Answers, Format, Part, Reader, Text, TokenReader, mark, marks, until},
    grammar::{Id, Nodes},
};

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
    /// The function that the current message is for
    tool: Option<String>,
}

pub(in crate::models) fn open(tokenizer: &Tokenizer) -> Box<dyn Format> {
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
            tool: None,
        }))
    }

    fn rules(&self, _: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        let mark = |nodes: &mut Nodes, text: &str| mark(&self.tokenizer, nodes, text);
        let end = until(&self.tokenizer, nodes, "<|end|><|start|>assistant")?;
        let reasoning = mark(nodes, "<|channel|>analysis<|message|>")?;
        // It can say what it does next.
        let plan = mark(nodes, "<|channel|>commentary<|message|>")?;
        let before = if answers.tools.is_empty() {
            reasoning
        } else {
            nodes.choice([reasoning, plan])
        };
        let before = nodes.sequence([before, end]);
        let before = nodes.repeat(before, 0, None);

        let json = [" <|constrain|>json", " <|constrain|> json", " json"];
        let [first, second, third] = json.map(|json| mark(nodes, json));
        let json = [first?, second?, third?];
        let json = nodes.choice(json);
        let json = nodes.optional(json);
        let message = mark(nodes, "<|message|>")?;
        // Some tokenizers put a space before what comes after a control token.
        let mut before_json = marks(&self.tokenizer, "<|message|>{")?;
        before_json.pop();
        let before_json = nodes.text(before_json);
        let mut last = Vec::new();
        if let Some(text) = answers.text {
            let start = mark(nodes, "<|channel|>final")?;
            let (message, text) = match text {
                // A new message could be anything.
                Text::Any => {
                    let text = nodes.without(&marks(&self.tokenizer, "<|start|>")?);
                    (message, text)
                }
                Text::Rule(text) => (before_json, text),
            };
            last.push(nodes.sequence([start, json, message, text]));
        }
        let mut calls = Vec::new();
        for (name, arguments) in &answers.tools {
            let headers = [
                format!("<|channel|>commentary to=functions.{name}"),
                format!(" to=functions.{name}<|channel|>commentary"),
            ];
            let [first, second] = headers.map(|header| mark(nodes, &header));
            let header = nodes.choice([first?, second?]);
            calls.push(nodes.sequence([header, json, before_json, *arguments]));
        }
        if !calls.is_empty() {
            let call = nodes.choice(calls);
            let more = nodes.sequence([end, call]);
            let most = if answers.is_parallel { None } else { Some(0) };
            let more = nodes.repeat(more, 0, most);
            last.push(nodes.sequence([call, more]));
        }
        let last = nodes.choice(last);
        Ok(nodes.sequence([before, last]))
    }
}

impl Harmony {
    /// What a message is by its header, and the function that it is for
    fn part(&self, header: &[u32]) -> (Part, Option<String>) {
        let mut bytes = Vec::new();
        for &token in header {
            bytes.extend(self.tokenizer.token_bytes(token).unwrap_or_default());
        }
        let header = String::from_utf8_lossy(&bytes);
        let channel = header.split("<|channel|>").nth(1).unwrap_or_default();
        // It can be before or after the channel.
        if let Some((_, tool)) = header.split_once("to=") {
            let end = tool.find(|char: char| char.is_whitespace() || char == '<');
            let tool = &tool[..end.unwrap_or(tool.len())];
            let tool = tool.strip_prefix("functions.").unwrap_or(tool);
            (Part::Call, Some(tool.to_owned()))
        } else if channel.trim_start().starts_with("analysis") {
            (Part::Reasoning, None)
        } else {
            // `final`, or `commentary` about what it does next
            (Part::Text, None)
        }
    }
}

impl TokenReader for HarmonyReader {
    fn tool(&self) -> Option<&str> {
        self.tool.as_deref()
    }

    fn read(&mut self, token: u32) -> Option<Part> {
        let token_is = |other: Option<u32>| other == Some(token);
        if token_is(self.format.start) {
            self.header = Some(Vec::new());
        } else if token_is(self.format.end) {
            self.part = None;
        } else if let Some(header) = &mut self.header {
            if token_is(self.format.message) {
                let (part, tool) = self.format.part(header);
                (self.part, self.tool, self.header) = (Some(part), tool, None);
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
