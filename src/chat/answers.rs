use tokenizer::Tokenizer;

use super::marks;
use crate::{
    Result,
    grammar::{Id, Nodes},
};

/// What a model may write after its reasoning. At least one of the first two is there.
pub(crate) struct Answers {
    pub text: Option<Text>,
    /// What starts a call, and the rules for everything after it
    pub calls: Option<(Vec<u8>, Id)>,
    /// The rules for the arguments of each tool, for formats that have its name in the header
    /// of a message
    pub tools: Vec<(String, Id)>,
    /// Whether there can be more than one call
    pub is_parallel: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Text {
    Any,
    Rule(Id),
}

impl Answers {
    /// The same with another text
    pub fn with_text(&self, text: Option<Text>) -> Self {
        Self {
            text,
            calls: self.calls.clone(),
            tools: self.tools.clone(),
            is_parallel: self.is_parallel,
        }
    }

    /// The rules for a text, or for calls that begin with a mark. A text without rules can
    /// also come before a call.
    pub fn whole(&self, nodes: &mut Nodes) -> Id {
        let mut parts = Vec::new();
        match (self.text, &self.calls) {
            (Some(Text::Rule(text)), _) => parts.push(text),
            (Some(Text::Any), Some((start, rest))) => {
                parts.push(nodes.without(start));
                let before = nodes.until(start);
                parts.push(nodes.sequence([before, *rest]));
                return nodes.choice(parts);
            }
            (Some(Text::Any), None) => parts.push(any(nodes)),
            (None, _) => {}
        }
        if let Some((start, rest)) = &self.calls {
            let start = nodes.text(start);
            parts.push(nodes.sequence([start, *rest]));
        }
        nodes.choice(parts)
    }
}

fn any(nodes: &mut Nodes) -> Id {
    let byte = nodes.byte(&[(0, u8::MAX)]);
    nodes.repeat(byte, 0, None)
}

/// Up to a few spaces and line breaks
pub(crate) fn some_space(nodes: &mut Nodes) -> Id {
    let space = nodes.byte(&[(b' ', b' '), (b'\n', b'\n')]);
    nodes.repeat(space, 0, Some(4))
}

/// A text where control tokens count
pub(crate) fn mark(tokenizer: &Tokenizer, nodes: &mut Nodes, text: &str) -> Result<Id> {
    Ok(nodes.text(marks(tokenizer, text)?))
}

/// Everything up to this text
pub(crate) fn until(tokenizer: &Tokenizer, nodes: &mut Nodes, text: &str) -> Result<Id> {
    Ok(nodes.until(&marks(tokenizer, text)?))
}
