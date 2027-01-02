//! How a model writes its calls, as rules for what it may write.
//!
//! The form says how the arguments look. Everything around them, down to the line breaks, is
//! read from a call that the chat template has written.

use tokenizer::Tokenizer;

use super::{Arguments, Kind, Message, Prompt, Template, Tool, ToolCall, ToolUse};
use crate::{
    Error, Result,
    grammar::{Id, Nodes, Style, Values, Vocabulary, any_object, compile},
};

/// Texts from a template, as they are between the parts of a call
#[derive(Debug)]
pub(crate) struct Writing {
    /// What starts a call. It is empty if a call is a message of its own.
    pub start: Vec<u8>,
    /// After `start`, before the name
    before: Vec<u8>,
    /// Between the name and the arguments
    open: Vec<u8>,
    /// After the arguments, up to the next name. `None` if there can only be one call.
    next: Option<Vec<u8>>,
    /// After the last arguments, up to the end of the answer
    close: Vec<u8>,
    /// The spaces after that. Not every answer has them.
    spaces: Vec<u8>,
    style: Style,
    /// `None` if the arguments are a JSON object
    values: Option<Values>,
    /// `open` begins with the number of the call, such as `:0`.
    has_number: bool,
}

/// Control tokens in a text are only one of them in the rules, and not their letters.
pub(crate) fn marks(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u8>> {
    // Some tokenizers put a space before the first word.
    let bytes = in_rules(tokenizer, &tokenizer.encode_prompt(text)?);
    let spaces = |text: &[u8]| text.iter().take_while(|&&byte| byte == b' ').count();
    let has_space = spaces(&bytes) > spaces(text.as_bytes());
    Ok(bytes[usize::from(has_space)..].into())
}

/// The same for a text that something else follows. Some tokenizers put a space after each
/// control token.
fn open_marks(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u8>> {
    let mut bytes = marks(tokenizer, text)?;
    let ids = tokenizer.encode_prompt(&format!("{text}x"))?;
    let (marks, rest) = ids.split_at(
        ids.iter()
            .rposition(|&id| tokenizer.is_control(id))
            .map_or(0, |at| at + 1),
    );
    if !marks.is_empty() && in_rules(tokenizer, rest) == b" x" {
        bytes.push(b' ');
    }
    Ok(bytes)
}

/// How tokens look in the rules
pub(crate) fn in_rules(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &id in ids {
        if tokenizer.is_control(id) {
            bytes.extend(Vocabulary::control(id));
        } else {
            bytes.extend(tokenizer.token_bytes(id).unwrap_or_default());
        }
    }
    bytes
}

/// A text from the template. The model can write other numbers of calls.
fn with_ids(nodes: &mut Nodes, mut text: &[u8]) -> Id {
    let mut parts = Vec::new();
    let is_id = |id: &[u8]| id.starts_with(b"call") && id.ends_with(b"abcd");
    while let Some(at) = text.windows(ID_SIZE).position(is_id) {
        parts.push(nodes.text(&text[..at]));
        let ranges = [
            (b'a', b'z'),
            (b'A', b'Z'),
            (b'0', b'9'),
            (b'_', b'_'),
            (b'-', b'-'),
        ];
        let byte = nodes.byte(&ranges);
        parts.push(nodes.repeat(byte, 1, Some(64)));
        text = &text[at + ID_SIZE..];
    }
    parts.push(nodes.text(text));
    nodes.sequence(parts)
}

/// The length of `call0abcd`
const ID_SIZE: usize = 9;

const NAME: &str = "get_weather";
const KEYS: [&str; 2] = ["city", "town"];
/// They don't exist, so no system prompt of a model mentions them.
const VALUES: [[&str; 2]; 2] = [["Qarnith", "Velmora"], ["Orlune", "Tavik"]];
const QUESTION: &str = "How warm is it there?";
const RESULT: &str = "Twelve degrees";

impl Writing {
    /// Lets the template write calls, and takes them apart.
    pub fn find(template: &Template, tokenizer: &Tokenizer, tools: &ToolUse) -> Result<Self> {
        let count = if tools.style.one_by_one { 1 } else { 2 };
        let text = written(template, tokenizer, tools, count)?;
        let found = take_apart(&text, tools, count, |id| {
            String::from_utf8_lossy(tokenizer.token_bytes(id).unwrap_or_default()).into_owned()
        });
        let ends = &tokenizer.special_tokens().eos;
        let found = found(ends).ok_or_else(|| {
            Error::Template("it is not clear how the model writes its calls".into())
        })?;
        let marks = |text: &str| marks(tokenizer, text);
        let open_marks = |text: &str| open_marks(tokenizer, text);
        let before = open_marks(&[tools.form.start, found.before].concat())?;
        let start = marks(tools.form.start)?;
        let close = marks(found.close.trim_end())?;
        let values = found.values.map(|values| {
            Ok::<_, Error>(Values {
                start: open_marks(values.start)?,
                middle: open_marks(values.middle)?,
                other_middle: match tools.form.kind {
                    Kind::Tags(_) => marks(&values.middle.replace("=\"true\"", "=\"false\""))?,
                    _ => Vec::new(),
                },
                end: marks(values.end)?,
                between: marks(values.between)?,
                is_raw: matches!(tools.form.kind, Kind::Tags(_)),
            })
        });
        Ok(Self {
            before: before[start.len()..].into(),
            start,
            open: match tools.form.kind {
                // With the first character, to see whether a space comes before it.
                Kind::Json => {
                    let mut open = marks(&format!("{}{{", found.open))?;
                    open.pop();
                    open
                }
                _ => marks(found.open)?,
            },
            next: found.next.map(open_marks).transpose()?,
            spaces: marks(found.close)?[close.len()..].into(),
            close,
            style: match tools.form.kind {
                Kind::Json => Style::Json,
                // Between tags, some models write `True` and others `true`.
                Kind::Tags(_) | Kind::Python => Style::Python,
                Kind::Marks(mark) => Style::Marks(marks(mark)?),
            },
            values: values.transpose()?,
            has_number: tools.style.named_ids,
        })
    }

    /// What is between the name and the arguments
    fn open(&self, nodes: &mut Nodes) -> Id {
        let Some(rest) = self.open.strip_prefix(b":0").filter(|_| self.has_number) else {
            return with_ids(nodes, &self.open);
        };
        let digit = nodes.byte(&[(b'0', b'9')]);
        let parts = [
            nodes.text(b":"),
            nodes.repeat(digit, 1, Some(4)),
            nodes.text(rest),
        ];
        nodes.sequence(parts)
    }

    /// The rules for the arguments of a tool. If the schema cannot be checked, they are any
    /// object, unless the tool is strict.
    pub fn arguments(&self, nodes: &mut Nodes, tool: &Tool) -> Result<Id> {
        let values = self.values.as_ref();
        let found = compile(nodes, &tool.parameters, &self.style, values);
        match found {
            Err(problem) if tool.is_strict => {
                Err(Error::Input(format!("the tool `{}`: {problem}", tool.name)))
            }
            // Without a JSON object, only names from the schema are known.
            Err(_) if values.is_none() => {
                compile(nodes, any_object(), &self.style, None).map_err(Error::Input)
            }
            found => found.map_err(Error::Input),
        }
    }

    /// The rules for one or more calls, after `start`
    pub fn calls(&self, nodes: &mut Nodes, tools: &[&Tool], is_parallel: bool) -> Result<Id> {
        let mut choices = Vec::new();
        for tool in tools {
            let name = nodes.text(&tool.name);
            let open = self.open(nodes);
            let arguments = self.arguments(nodes, tool)?;
            choices.push(nodes.sequence([name, open, arguments]));
        }
        let call = nodes.choice(choices);
        let mut parts = vec![with_ids(nodes, &self.before), call];
        if let Some(next) = self.next.as_ref().filter(|_| is_parallel) {
            let next = with_ids(nodes, next);
            let more = nodes.sequence([next, call]);
            parts.push(nodes.repeat(more, 0, None));
        }
        parts.push(with_ids(nodes, &self.close));
        if !self.spaces.is_empty() {
            let spaces = nodes.text(&self.spaces);
            parts.push(nodes.optional(spaces));
        }
        Ok(nodes.sequence(parts))
    }
}

/// An answer with calls, up to the first result
fn written(
    template: &Template,
    tokenizer: &Tokenizer,
    tools: &ToolUse,
    count: usize,
) -> Result<String> {
    let names = KEYS.map(|key| (key.to_owned(), serde_json::json!({"type": "string"})));
    let names: serde_json::Map<_, _> = names.into_iter().collect();
    let schema = serde_json::json!({"type": "object", "properties": names});
    let tool = Tool::new(NAME)
        .description("The weather")
        .parameters(schema);
    let mut call = Message::assistant("");
    let mut messages = vec![Message::user(QUESTION)];
    for (at, [first, second]) in VALUES.iter().enumerate().take(count) {
        let arguments = serde_json::json!({KEYS[0]: first, KEYS[1]: second}).to_string();
        let id = format!("call{at}abcd");
        call.tool_calls.push(ToolCall::new(&id, NAME, arguments));
        messages.push(Message::tool(id, RESULT));
    }
    messages.insert(1, call);
    let prompt = Prompt {
        messages: &messages,
        tools: std::slice::from_ref(&tool),
        arguments: &Arguments::new(),
        style: tools.style,
    };
    let text = template.render(&prompt, tokenizer)?;
    let start = text.rfind(QUESTION).map_or(0, |at| at + QUESTION.len());
    let end = text[start..]
        .find(RESULT)
        .map_or(text.len(), |at| start + at);
    Ok(text[start..end].to_owned())
}

#[derive(Debug)]
struct Parts<'a> {
    before: &'a str,
    open: &'a str,
    next: Option<&'a str>,
    close: &'a str,
    values: Option<ValueParts<'a>>,
}

#[derive(Debug, Clone, Copy)]
struct ValueParts<'a> {
    start: &'a str,
    middle: &'a str,
    end: &'a str,
    between: &'a str,
}

fn take_apart<'a>(
    text: &'a str,
    tools: &'a ToolUse,
    count: usize,
    token: impl Fn(u32) -> String,
) -> impl FnOnce(&[u32]) -> Option<Parts<'a>> {
    let end_token = tools.end.map(&token);
    move |ends| {
        let after = |start: usize, what: &str| {
            text[start..]
                .find(what)
                .map(|at| (start + at, start + at + what.len()))
        };
        let form = tools.form;
        // The name can also be in a header before the call.
        let (_, first) = after(0, form.start)?;
        let (name, open) = after(first, NAME)?;
        // A message for a tool has a header, which is not a part of this.
        let head = &text[..name];
        let start = if form.start.is_empty() {
            head.rfind('\n').map_or(0, |at| at + 1)
        } else {
            head.rfind(form.start)? + form.start.len()
        };
        let (key, middle) = after(open, KEYS[0])?;
        let (value, first_end) = after(middle, VALUES[0][0])?;
        let (_, last_end) = after(first_end, VALUES[0][1])?;
        let last = if count == 1 {
            last_end
        } else {
            after(last_end, VALUES[1][1])?.1
        };
        // The first token that ends the answer
        let ends = ends.iter().map(|&id| token(id)).chain(end_token);
        let ends = ends.filter_map(|end| text[last..].find(&end)).min();
        let end = last + ends.unwrap_or(text.len() - last);
        let next = (count > 1)
            .then(|| after(last_end, NAME))
            .flatten()
            .map(|(next, _)| next);
        let (quote, start_mark) = match form.kind {
            Kind::Json => {
                // From the first bracket of the object to the last
                let object = text[..key].rfind('{').filter(|at| *at >= open)?;
                let after_object = |at: usize| after(at, "}").map(|(_, end)| end);
                let next = match next {
                    Some(next) => Some(&text[after_object(last_end)?..next]),
                    None => None,
                };
                return Some(Parts {
                    before: &text[start..name],
                    open: &text[open..object],
                    next,
                    close: text.get(after_object(last)?..end)?,
                    values: None,
                });
            }
            Kind::Tags(mark) => ("", mark),
            // Either quotes are fine for these.
            Kind::Python => (&text[value - 1..value], ""),
            Kind::Marks(mark) => (mark, ""),
        };
        let between = text[first_end..].strip_prefix(quote)?;
        let between = &between[..between.find(KEYS[1])?];
        let between = between.strip_suffix(start_mark)?;
        // Tags have an end after each value, and the others something between two values. After
        // the last one, there may be fewer spaces.
        let (value_end, between) = match form.kind {
            Kind::Tags(_) => {
                let pairs = between.char_indices().zip(text[last..].chars());
                let other = pairs.into_iter().find(|((_, a), b)| a != b);
                between.split_at(other.map_or(between.len(), |((at, _), _)| at))
            }
            _ => ("", between),
        };
        let rest = |at: usize, to: usize| {
            text.get(at..to)?
                .strip_prefix(quote)?
                .strip_prefix(value_end)
        };
        Some(Parts {
            before: &text[start..name],
            open: text[open..key].strip_suffix(start_mark)?,
            next: match next {
                Some(next) => Some(rest(last_end, next)?),
                None => None,
            },
            close: rest(last, end)?,
            values: Some(ValueParts {
                start: start_mark,
                middle: text[middle..value].strip_suffix(quote)?,
                end: value_end,
                between,
            }),
        })
    }
}
