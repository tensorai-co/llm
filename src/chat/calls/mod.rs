//! Finds the calls of tools in an answer.
//!
//! Every model writes them in its own form. The form comes from its chat template: `llm` lets
//! the template write a call, and looks for the form that reads the same call back.

mod gemma;
mod json;
mod python;
mod tags;
mod write;

use serde_json::{Map, Value, json};
use tokenizer::Tokenizer;

use self::tags::Tags;
pub(crate) use self::write::{Writing, in_rules, marks};
use super::{
    Answer, Arguments, Format, Message, Piece, Prompt, StopWords, Template, Tool, ToolCall,
    ToolStyle,
};

/// A call without its number
#[derive(Debug)]
struct Found {
    name: String,
    arguments: String,
}

impl Found {
    fn new(name: &str, arguments: Map<String, Value>) -> Self {
        Self {
            name: name.to_owned(),
            arguments: Value::Object(arguments).to_string(),
        }
    }
}

/// How a model writes a call.
#[derive(Debug)]
pub(crate) struct Form {
    /// What comes before a call, or before a list of them. It is empty if a call is a message
    /// of its own.
    start: &'static str,
    /// What comes after it. If it is empty, only the next call or the end of the answer does.
    end: &'static str,
    /// How the arguments are written
    kind: Kind,
    /// Reads what is between.
    read: fn(&str, &[Tool]) -> Option<Vec<Found>>,
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// One JSON object
    Json,
    /// Each one between tags. This is before its name.
    Tags(&'static str),
    /// `city='Paris', days=2`
    Python,
    /// Almost JSON, but with these marks instead of quotes
    Marks(&'static str),
}

const FUNCTION_TAGS: Tags = Tags {
    key: ["<parameter=", ">"],
    end: "</parameter>",
};
const KEY_TAGS: Tags = Tags {
    key: ["<arg_key>", "</arg_key>"],
    end: "</arg_value>",
};
const PARAM_TAGS: Tags = Tags {
    key: ["<param name=\"", "\">"],
    end: "</param>",
};

const ATEM_TAGS: Tags = Tags {
    key: ["<atem:parameter name=\"", "\">"],
    end: "</atem:parameter>",
};
const GCML_TAGS: Tags = Tags {
    key: ["<｜GCML｜parameter name=\"", "\">"],
    end: "</｜GCML｜parameter>",
};
const PARAM_KEY_TAGS: Tags = Tags {
    key: ["<param_key>", "</param_key><param_value>"],
    end: "</param_value>",
};

/// `<function=get_weather>` with a tag for each argument
fn function(text: &str, tools: &[Tool]) -> Option<Vec<Found>> {
    let text = text.trim();
    let (name, rest) = text.strip_prefix("<function=")?.split_once('>')?;
    let rest = rest.trim_end();
    let rest = rest.strip_suffix("</function>").unwrap_or(rest);
    Some(vec![tags::read(name, rest, &FUNCTION_TAGS, tools)?])
}

/// The name, and then a tag for each key and each value
fn keys_and_values(text: &str, tools: &[Tool]) -> Option<Vec<Found>> {
    let (name, rest) = text.split_at(text.find(KEY_TAGS.key[0]).unwrap_or(text.len()));
    if name.trim().contains(char::is_whitespace) || name.contains(['{', '<']) {
        return None;
    }
    // There can be a line break and spaces between a key and its value.
    let parts = rest.split(KEY_TAGS.key[1]).map(|part| {
        let value = part.trim_start().strip_prefix("<arg_value>");
        value.unwrap_or(part)
    });
    let rest = parts.collect::<Vec<_>>().join(KEY_TAGS.key[1]);
    Some(vec![tags::read(name, &rest, &KEY_TAGS, tools)?])
}

/// The same with other names of the tags, and with marks around each call
fn named_keys_and_values(text: &str, tools: &[Tool]) -> Option<Vec<Found>> {
    let calls = text.split("<ifm|tool_call>").skip(1).map(|call| {
        let call = call.trim_end().trim_end_matches("</ifm|tool_call>");
        let call = ["arg_key>", "arg_value>"]
            .iter()
            .fold(call.to_owned(), |call, tag| {
                call.replace(&format!("<ifm|{tag}"), &format!("<{tag}"))
                    .replace(&format!("</ifm|{tag}"), &format!("</{tag}"))
            });
        keys_and_values(&call, tools)
    });
    let calls: Vec<_> = calls
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    (!calls.is_empty()).then_some(calls)
}

/// `<invoke name="get_weather">` with a tag for each argument, as often as there are calls
fn invokes(text: &str, [start, end]: [&str; 2], tags: &Tags, tools: &[Tool]) -> Option<Vec<Found>> {
    let calls = text.split(start).skip(1).map(|call| {
        let (name, rest) = call.split_once("\">")?;
        let rest = rest.trim_end();
        tags::read(name, rest.strip_suffix(end).unwrap_or(rest), tags, tools)
    });
    let calls: Vec<_> = calls.collect::<Option<_>>()?;
    (!calls.is_empty()).then_some(calls)
}

/// The name and the arguments of each call in tags, and the arguments in JSON
fn named_json(text: &str, _: &[Tool]) -> Option<Vec<Found>> {
    let calls = text.split("<name>").skip(1).map(|call| {
        let (name, rest) = call.split_once("</name>")?;
        let (_, rest) = rest.split_once("<arguments>")?;
        let arguments = rest
            .rsplit_once("</arguments>")
            .map_or(rest, |(json, _)| json);
        Some(Found {
            name: name.trim().to_owned(),
            arguments: arguments.trim().to_owned(),
        })
    });
    let calls: Vec<_> = calls.collect::<Option<_>>()?;
    (!calls.is_empty()).then_some(calls)
}

/// Each call has marks of its own inside of those around all of them.
fn code_blocks(text: &str, _: &[Tool]) -> Option<Vec<Found>> {
    let calls = text.split("<tool_call>").skip(1);
    let calls = calls.map(|call| {
        let call = call.trim().trim_end_matches("</tool_call>");
        json::after_name(call, "\n```json", "```")
    });
    let calls: Vec<_> = calls
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    (!calls.is_empty()).then_some(calls)
}

/// The ID of each call has the name of the function, as in `functions.get_weather:0`.
fn by_id(text: &str, _: &[Tool]) -> Option<Vec<Found>> {
    let calls = text.split("<|tool_call_begin|>").skip(1).map(|call| {
        let (id, rest) = call.split_once("<|tool_call_argument_begin|>")?;
        let id = id.trim();
        let id = id.strip_prefix("functions.").unwrap_or(id);
        let arguments = rest.split("<|tool_call_end|>").next().unwrap_or(rest);
        Some(Found {
            name: id.rsplit_once(':').map_or(id, |(name, _)| name).to_owned(),
            arguments: arguments.trim().to_owned(),
        })
    });
    let calls: Vec<_> = calls.collect::<Option<_>>()?;
    (!calls.is_empty()).then_some(calls)
}

/// All forms. What fits is found by trying, so the order does not matter for most of them.
static FORMS: &[Form] = &[
    // Qwen3, Granite 4, Jamba and most others
    Form {
        start: "<tool_call>",
        end: "</tool_call>",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // Qwen3.5, Nemotron 3 and others
    Form {
        start: "<tool_call>",
        end: "</tool_call>",
        kind: Kind::Tags(FUNCTION_TAGS.key[0]),
        read: function,
    },
    // Ling 3
    Form {
        start: "<tool_call>",
        end: "</tool_call>",
        kind: Kind::Tags(KEY_TAGS.key[0]),
        read: keys_and_values,
    },
    // Xing 4
    Form {
        start: "<tool_call>",
        end: "</tool_call>",
        kind: Kind::Tags(PARAM_KEY_TAGS.key[0]),
        read: |text, tools| {
            let end = text.find(PARAM_KEY_TAGS.key[0])?;
            let (name, rest) = text.split_at(end);
            Some(vec![tags::read(name, rest, &PARAM_KEY_TAGS, tools)?])
        },
    },
    // Seed-OSS
    Form {
        start: "<seed:tool_call>",
        end: "</seed:tool_call>",
        kind: Kind::Tags(FUNCTION_TAGS.key[0]),
        read: function,
    },
    // Muse Glimmer
    Form {
        start: "<atem:function_calls>",
        end: "</atem:function_calls>",
        kind: Kind::Tags(ATEM_TAGS.key[0]),
        read: |text, tools| {
            let marks = ["<atem:invoke name=\"", "</atem:invoke>"];
            invokes(text, marks, &ATEM_TAGS, tools)
        },
    },
    // GigaChat 4
    Form {
        start: "<｜GCML｜tool_calls>",
        end: "</｜GCML｜tool_calls>",
        kind: Kind::Tags(GCML_TAGS.key[0]),
        read: |text, tools| {
            let text = text.replace("\" string=\"true\">", "\">");
            let text = text.replace("\" string=\"false\">", "\">");
            let marks = ["<｜GCML｜invoke name=\"", "</｜GCML｜invoke>"];
            invokes(&text, marks, &GCML_TAGS, tools)
        },
    },
    // Olala
    Form {
        start: "<toolcalls>",
        end: "</toolcalls>",
        kind: Kind::Json,
        read: named_json,
    },
    // North
    Form {
        start: "<|START_ACTION|>",
        end: "<|END_ACTION|>",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // K2 Horizon
    Form {
        start: "<ifm|tool_calls>",
        end: "</ifm|tool_calls>",
        kind: Kind::Tags("<ifm|arg_key>"),
        read: named_keys_and_values,
    },
    // ZAYA1
    Form {
        start: "<zyphra_tool_call>",
        end: "</zyphra_tool_call>",
        kind: Kind::Tags(FUNCTION_TAGS.key[0]),
        read: function,
    },
    // Aion
    Form {
        start: "<|tool_call|>",
        end: "<|/tool_call|>",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // Nemotron Nano 2
    Form {
        start: "<TOOLCALL>",
        end: "</TOOLCALL>",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // openPangu R
    Form {
        start: "[unused11]",
        end: "[unused12]",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // LFM2
    Form {
        start: "<|tool_call_start|>",
        end: "<|tool_call_end|>",
        kind: Kind::Python,
        read: |text, _| python::read(text),
    },
    // Olmo 3
    Form {
        start: "<function_calls>",
        end: "</function_calls>",
        kind: Kind::Python,
        read: |text, _| python::read(text),
    },
    // Ministral 3
    Form {
        start: "[TOOL_CALLS]",
        end: "",
        kind: Kind::Json,
        read: |text, _| json::after_name(text, "[ARGS]", ""),
    },
    // Mistral Small 3.2
    Form {
        start: "[TOOL_CALLS]",
        end: "",
        kind: Kind::Json,
        read: |text, _| {
            // The model itself often leaves out the ID.
            let (name, arguments) = text.split_once("[ARGS]")?;
            let name = name.split("[CALL_ID]").next()?;
            json::after_name(&format!("{name}[ARGS]{arguments}"), "[ARGS]", "")
        },
    },
    // Mistral Small 3
    Form {
        start: "[TOOL_CALLS]",
        end: "",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // Gemma 4
    Form {
        start: "<|tool_call>",
        end: "<tool_call|>",
        kind: Kind::Marks(gemma::QUOTE),
        read: |text, _| gemma::read(text),
    },
    // Hunyuan
    Form {
        start: "<tool_calls>",
        end: "</tool_calls>",
        kind: Kind::Json,
        read: code_blocks,
    },
    // Hunyuan A13B: a list
    Form {
        start: "<tool_calls>",
        end: "</tool_calls>",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // MiniCPM5
    Form {
        start: "<function name=\"",
        end: "</function>",
        kind: Kind::Tags(PARAM_TAGS.key[0]),
        read: |text, tools| {
            let (name, rest) = text.split_once("\">")?;
            Some(vec![tags::read(name, rest, &PARAM_TAGS, tools)?])
        },
    },
    // Kimi
    Form {
        start: "<|tool_calls_section_begin|>",
        end: "<|tool_calls_section_end|>",
        kind: Kind::Json,
        read: by_id,
    },
    // Kanana 1.5
    Form {
        start: "<function=",
        end: "</function>",
        kind: Kind::Json,
        read: |text, _| json::after_name(text, ">", ""),
    },
    // Apertus
    Form {
        start: "<|tools_prefix|>",
        end: "<|tools_suffix|>",
        kind: Kind::Json,
        read: |text, _| json::by_name(text),
    },
    // GigaChat
    Form {
        start: "<|function_call|>",
        end: "",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
    // HyperCLOVA X Think and Inkling. In gpt-oss, the header of the message has the name.
    Form {
        start: "",
        end: "",
        kind: Kind::Json,
        read: |text, _| json::read(text),
    },
];

/// Finds the calls of one answer.
pub(crate) struct Calls {
    form: &'static Form,
    tools: Vec<Tool>,
    /// `start`, if it is a single token
    start: Option<u32>,
    tokenizer: Tokenizer,
    /// What came after `start`
    call: Option<String>,
    /// The end of the text, if it could be the beginning of `start`, with the spaces before
    held: String,
    /// The spaces before a call. They are only part of the text if it is none.
    spaces: String,
    /// There was a call before.
    has_call: bool,
}

/// A part of the text
pub(crate) enum Split {
    Text(String),
    Call(ToolCall),
}

/// Whether this is a control token without a text. The first space of a text has none either.
fn is_hidden(tokenizer: &Tokenizer, token: u32) -> bool {
    let decoded = tokenizer.decode(&[token]);
    tokenizer.is_control(token) && decoded.is_ok_and(|text| text.is_empty())
}

impl Calls {
    pub fn new(form: &'static Form, tools: Vec<Tool>, tokenizer: &Tokenizer) -> Self {
        let start = (!form.start.is_empty()).then(|| tokenizer.token_to_id(form.start));
        Self {
            form,
            tools,
            start: start.flatten(),
            tokenizer: tokenizer.clone(),
            call: None,
            held: String::new(),
            spaces: String::new(),
            has_call: false,
        }
    }

    /// Whether this token starts a call.
    pub fn is_start(&self, token: u32) -> bool {
        self.start == Some(token)
    }

    /// The text of a control token that belongs to a call. Usually, they have none.
    pub fn text(&self, token: u32) -> Option<String> {
        let bytes = self.tokenizer.token_bytes(token)?;
        // The start can also have several tokens.
        if self.call.is_none() && !self.form.start.as_bytes().starts_with(bytes) {
            return None;
        }
        self.hidden(token)
    }

    /// What a control token says, if it usually has no text
    pub fn hidden(&self, token: u32) -> Option<String> {
        let bytes = self.tokenizer.token_bytes(token)?;
        let is_hidden = is_hidden(&self.tokenizer, token) && !bytes.is_empty();
        is_hidden.then(|| String::from_utf8_lossy(bytes).into_owned())
    }

    /// Whether the text shows where a call ends.
    pub fn has_end(&self) -> bool {
        !self.form.end.is_empty()
    }

    /// What follows the calls at the start of a text. `None` while one of them is open.
    pub fn after<'a>(&self, text: &'a str) -> Option<&'a str> {
        let mut rest = text.trim_start();
        while let Some(call) = rest.strip_prefix(self.form.start) {
            rest = call.split_once(self.form.end)?.1.trim_start();
        }
        Some(rest)
    }

    /// Adds more text. It does not matter how it is split.
    pub fn push(&mut self, text: &str) -> Vec<Split> {
        let Form { start, end, .. } = *self.form;
        let mut found = Vec::new();
        if start.is_empty() {
            found.push(Split::Text(text.to_owned()));
            return found;
        }
        self.held.push_str(text);
        loop {
            let held = std::mem::take(&mut self.held);
            let Some(call) = &mut self.call else {
                if let Some(at) = held.find(start) {
                    self.text_before_call(&held[..at], &mut found);
                    self.held = held[at + start.len()..].to_owned();
                    self.call = Some(String::new());
                    continue;
                }
                let sure = held.len() - partial(&held, start);
                let sure = held[..sure].trim_end().len();
                let text = if self.has_call {
                    held[..sure].trim_start()
                } else {
                    &held[..sure]
                };
                if !text.is_empty() {
                    self.has_call = false;
                    found.push(Split::Text(text.to_owned()));
                }
                self.held = held[sure..].to_owned();
                return found;
            };
            let mark = if end.is_empty() { start } else { end };
            call.push_str(&held);
            let from = call.len() - held.len();
            let from = from.saturating_sub(mark.len());
            let from = call.floor_char_boundary(from);
            let Some(at) = call[from..].find(mark) else {
                return found;
            };
            let at = from + at;
            let rest = call[at + mark.len()..].to_owned();
            call.truncate(at);
            self.held = rest;
            self.end_call(true, &mut found);
            // The next call began.
            if end.is_empty() {
                self.call = Some(String::new());
            }
        }
    }

    /// The spaces before a call are not part of the text.
    fn text_before_call(&mut self, text: &str, found: &mut Vec<Split>) {
        let text = if self.has_call {
            text.trim_start()
        } else {
            text
        };
        let end = text.trim_end().len();
        self.spaces = text[end..].to_owned();
        if end > 0 {
            found.push(Split::Text(text[..end].to_owned()));
        }
    }

    fn end_call(&mut self, has_end: bool, found: &mut Vec<Split>) {
        let Some(call) = self.call.take() else { return };
        let Form {
            start, end, read, ..
        } = *self.form;
        self.has_call = true;
        match read(&call, &self.tools) {
            Some(calls) => found.extend(calls.into_iter().map(written)),
            // It is something else, so the app should see it.
            None => {
                let end = if has_end { end } else { "" };
                let spaces = std::mem::take(&mut self.spaces);
                found.push(Split::Text(format!("{spaces}{start}{call}{end}")));
            }
        }
    }

    /// The rest, when no more text comes.
    pub fn finish(&mut self) -> Vec<Split> {
        let mut found = Vec::new();
        self.end_call(false, &mut found);
        let held = std::mem::take(&mut self.held);
        if !held.is_empty() && !(self.has_call && held.trim().is_empty()) {
            found.push(Split::Text(held));
        }
        found
    }

    /// Reads a message that is only for a tool. Its header can have the name.
    pub fn message(&self, name: Option<&str>, text: &str) -> Vec<Split> {
        let calls = match name {
            Some(name) => Some(vec![Found {
                name: name.to_owned(),
                arguments: text.trim().to_owned(),
            }]),
            None => json::read(text),
        };
        let calls = calls.into_iter().flatten().map(written);
        calls.collect()
    }
}

fn written(found: Found) -> Split {
    Split::Call(ToolCall::written(found.name, found.arguments))
}

/// How many bytes at the end of a text could be the beginning of a mark
fn partial(text: &str, mark: &str) -> usize {
    let sizes = (1..mark.len()).rev();
    let mut sizes = sizes.filter(|&size| mark.is_char_boundary(size));
    sizes
        .find(|&size| text.ends_with(&mark[..size]))
        .unwrap_or(0)
}

/// How a model works with tools.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ToolUse {
    pub form: &'static Form,
    pub style: ToolStyle,
    /// The token after a call. It has to end the answer.
    pub end: Option<u32>,
}

impl ToolUse {
    /// Lets the template write a chat with a call, and reads it back. `None` if the template
    /// leaves out the tools, the call or its result.
    pub fn find(template: &Template, tokenizer: &Tokenizer, format: &dyn Format) -> Option<Self> {
        let plain = ToolStyle::default();
        let styles = [(false, false), (true, false), (true, true), (false, true)];
        let styles = styles.map(|(text_arguments, flat_tools)| ToolStyle {
            text_arguments,
            flat_tools,
            ..plain
        });
        let named = ToolStyle {
            named_ids: true,
            ..plain
        };
        let listed = ToolStyle {
            listed_results: true,
            ..plain
        };
        styles.into_iter().chain([named, listed]).find_map(|style| {
            let (form, end) = try_out(template, tokenizer, format, style, 1)?;
            // Some templates only write the first call of a message.
            let one_by_one = try_out(template, tokenizer, format, style, 2).is_none();
            let style = ToolStyle {
                one_by_one,
                ..style
            };
            Some(Self { form, style, end })
        })
    }
}

const QUESTION: &str = "How warm is it there?";
/// They don't exist, so no system prompt of a model mentions them.
const CITIES: [&str; 2] = ["Qarnith", "Velmora"];
const RESULTS: [&str; 2] = ["Twelve degrees", "Thirty degrees"];

fn try_out(
    template: &Template,
    tokenizer: &Tokenizer,
    format: &dyn Format,
    style: ToolStyle,
    count: usize,
) -> Option<(&'static Form, Option<u32>)> {
    let tool = Tool::new("get_weather")
        .description("Looks out of the window")
        .parameters(json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "A city"}},
            "required": ["city"],
        }));
    let tools = [tool];
    let arguments = |index: usize| json!({"city": CITIES[index]});
    let mut call = Message::assistant("");
    let mut messages = vec![Message::user(QUESTION)];
    for (index, result) in RESULTS.iter().enumerate().take(count) {
        let arguments = arguments(index).to_string();
        let id = format!("call{index}abcd");
        call.tool_calls
            .push(ToolCall::new(&id, "get_weather", arguments));
        messages.push(Message::tool(id, *result));
    }
    messages.insert(1, call);
    let text = template.render(
        &Prompt {
            messages: &messages,
            tools: &tools,
            arguments: &Arguments::new(),
            style,
        },
        tokenizer,
    );
    let text = text.ok()?;
    let call = text.find(CITIES[0])?;
    let start = text[..call].rfind(QUESTION)? + QUESTION.len();
    let end = call + text[call..].find(RESULTS[0])?;
    if !text.contains("Looks out of the window") || !text.contains(RESULTS[count - 1]) {
        return None;
    }
    let ids = tokenizer.encode_prompt(&text[start..end]).ok()?;
    // An answer would end after the call, and not before.
    let last = text[..end]
        .rfind(CITIES[count - 1])
        .filter(|&last| last >= call)?;
    let before = tokenizer.encode_prompt(&text[start..last]).ok()?.len();
    let ends = &tokenizer.special_tokens().eos;
    let stop = (before..ids.len()).find(|&at| ends.contains(&ids[at]));
    let read = |form: &'static Form, ids: &[u32]| {
        let calls = Calls::new(form, tools.to_vec(), tokenizer);
        let reader = format.reader(&[]);
        let mut answer = Answer::new(tokenizer, reader, StopWords::default()).with_calls(calls);
        let mut pieces = Vec::new();
        for &id in ids {
            answer.push(id, &mut pieces);
        }
        answer.finish(&mut pieces);
        let calls = pieces.iter().filter_map(|piece| match piece {
            Piece::Call(call) => Some(call),
            _ => None,
        });
        let calls: Vec<_> = calls.collect();
        calls.len() == count
            && calls.iter().enumerate().all(|(index, call)| {
                let found = call.parse::<Value>();
                call.name == "get_weather" && found.is_ok_and(|found| found == arguments(index))
            })
    };
    let found = |ids: &[u32]| {
        let mut forms = FORMS.iter();
        forms.find(|form| text[start..end].contains(form.start) && read(form, ids))
    };
    if let Some(at) = stop {
        return Some((found(&ids[..at])?, Some(ids[at])));
    }
    // For some models, the end of a call is not one of the tokens that end an answer.
    let control = |&at: &usize| is_hidden(tokenizer, ids[at]);
    // Marks inside of a call can be control tokens, too. They come before its end.
    let closed = found(&ids).filter(|form| !form.end.is_empty());
    let closed =
        closed.and_then(|form| Some(call + text[call..end].rfind(form.end)? + form.end.len()));
    let first = match closed {
        Some(closed) => tokenizer.encode_prompt(&text[start..closed]).ok()?.len(),
        None => before,
    };
    let mut marks = (first..ids.len()).filter(control);
    let marked = marks.find_map(|at| Some((found(&ids[..at])?, Some(ids[at]))));
    marked.or_else(|| Some((found(&ids)?, None)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Reader, testing, think};

    /// The text, the calls and the reasoning of an answer
    fn read(start: &str, answer: &str, size: usize) -> (String, Vec<(String, String)>) {
        let tokenizer =
            testing::tokenizer(&["<|end|>", "<|tool_call_start|>", "<|tool_call_end|>"]);
        let form = FORMS.iter().find(|form| form.start == start).unwrap();
        let mut calls = Calls::new(form, Vec::new(), &tokenizer);
        let chars: Vec<char> = answer.chars().collect();
        let mut found: Vec<_> = chars
            .chunks(size)
            .flat_map(|chunk| calls.push(&chunk.iter().collect::<String>()))
            .collect();
        found.extend(calls.finish());
        let mut text = String::new();
        let mut calls = Vec::new();
        for part in found {
            match part {
                Split::Text(part) => text += &part,
                Split::Call(call) => calls.push((call.name, call.arguments)),
            }
        }
        (text, calls)
    }

    #[test]
    fn separates_calls_from_text() {
        let call = |name: &str| (name.to_owned(), "{}".to_owned());
        let a = r#"{"name": "a"}"#;
        for (start, answer, text, calls) in [
            (
                "<tool_call>",
                "No calls. <tool ",
                "No calls. <tool ",
                vec![],
            ),
            (
                "<tool_call>",
                &format!("I look.\n\n<tool_call>\n{a}\n</tool_call>\n<tool_call>{a}</tool_call>\n"),
                "I look.",
                vec![call("a"), call("a")],
            ),
            // Without its end, and with something else inside
            (
                "<tool_call>",
                &format!("<tool_call>{a}"),
                "",
                vec![call("a")],
            ),
            (
                "<tool_call>",
                "a <tool_call>b</tool_call>",
                "a <tool_call>b</tool_call>",
                vec![],
            ),
            (
                "<tool_call>",
                "<tool_call>{\"na",
                "<tool_call>{\"na",
                vec![],
            ),
            (
                "[TOOL_CALLS]",
                "Hm.[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}",
                "Hm.",
                vec![call("a"), call("b")],
            ),
            // Magistral can call a tool before the end of its reasoning.
            (
                "[TOOL_CALLS]",
                "[TOOL_CALLS]a[ARGS]{}[/THINK][TOOL_CALLS]b[ARGS]{}",
                "",
                vec![call("a"), call("b")],
            ),
            // Kimi
            (
                "<|tool_calls_section_begin|>",
                "Hm.<|tool_calls_section_begin|><|tool_call_begin|>functions.a:0\
                 <|tool_call_argument_begin|>{}<|tool_call_end|><|tool_call_begin|>functions.b:12\
                 <|tool_call_argument_begin|> {} <|tool_call_end|><|tool_calls_section_end|>",
                "Hm.",
                vec![call("a"), call("b")],
            ),
            (
                "<function name=\"",
                "<function name=\"a\"></function>",
                "",
                vec![call("a")],
            ),
            (
                "<tool_calls>",
                "<tool_calls><tool_call>a\n```json\n{}\n```</tool_call></tool_calls>",
                "",
                vec![call("a")],
            ),
        ] {
            for size in 1..answer.len().max(2) {
                assert_eq!(
                    read(start, answer, size),
                    (text.to_owned(), calls.clone()),
                    "{size}"
                );
            }
        }
    }

    #[test]
    fn control_tokens_can_be_part_of_a_call() {
        let tokenizer =
            testing::tokenizer(&["<|end|>", "<|tool_call_start|>", "<|tool_call_end|>"]);
        let form = FORMS
            .iter()
            .find(|form| form.start == "<|tool_call_start|>")
            .unwrap();
        let calls = Calls::new(form, Vec::new(), &tokenizer);
        let reader: Reader = think(&tokenizer).reader(&[]);
        let mut answer = Answer::new(&tokenizer, reader, StopWords::default()).with_calls(calls);
        let mut pieces = Vec::new();
        let text = "Hm.<|tool_call_start|>[a(x='1')]<|tool_call_end|>";
        for id in tokenizer.encode_prompt(text).unwrap() {
            answer.push(id, &mut pieces);
        }
        answer.finish(&mut pieces);
        assert!(matches!(&pieces[..], [.., Piece::Call(call)] if call.arguments == r#"{"x":"1"}"#));
    }

    #[test]
    fn a_call_in_the_reasoning_counts_if_nothing_follows() {
        let tokenizer = testing::tokenizer(&["<tool_call>", "</tool_call>", "<think>", "</think>"]);
        let form = |form: &&Form| form.start == "<tool_call>" && matches!(form.kind, Kind::Json);
        let form = FORMS.iter().find(form).unwrap();
        let call = "<tool_call>{\"name\": \"a\"}</tool_call>";
        for (answer, reasoning, text, count) in [
            ("<think>So {}", "So", "", 1),
            ("<think>So {}\n{}</think>", "So", "", 2),
            ("<think>So {}</think>\n{}", "So", "", 2),
            ("<think>Maybe {}. Yes.</think>{}", "Maybe {}. Yes.", "", 1),
            (
                "<think>Maybe {}{} or not.</think>No",
                "Maybe {}{} or not.",
                "No",
                0,
            ),
            (
                "<think>It begins with <tool_call></think>{}",
                "It begins with <tool_call>",
                "",
                1,
            ),
        ] {
            let calls = Calls::new(form, Vec::new(), &tokenizer);
            let reader = think(&tokenizer).reader(&[]);
            let stop = StopWords::default();
            let mut read = Answer::new(&tokenizer, reader, stop).with_calls(calls);
            let mut pieces = Vec::new();
            for id in tokenizer
                .encode_prompt(&answer.replace("{}", call))
                .unwrap()
            {
                read.push(id, &mut pieces);
            }
            read.finish(&mut pieces);
            let mut found = (String::new(), String::new(), 0);
            for piece in pieces {
                match piece {
                    Piece::Reasoning(more) => found.0 += &more,
                    Piece::Text(more) => found.1 += &more,
                    Piece::Call(_) => found.2 += 1,
                }
            }
            let expected = (reasoning.replace("{}", call), text.to_owned(), count);
            assert_eq!(found, expected, "{answer}");
        }
    }

    /// Every model in the list, with the files of its original in `MODELS`. The list has to say
    /// `tools` and `reasoning` for the right ones.
    #[test]
    #[ignore = "needs the files of many models"]
    fn the_list_says_what_templates_can_do() {
        let folder = std::env::var("MODELS").unwrap();
        let models = crate::catalog::models();
        let threads = std::thread::available_parallelism().map_or(4, |count| count.get().min(16));
        let folder = &folder;
        let problems: Vec<String> = std::thread::scope(|scope| {
            let parts = models.chunks(models.len().div_ceil(threads));
            let parts = parts.map(|models| {
                let check = || {
                    models
                        .iter()
                        .flat_map(|model| check(model, folder))
                        .collect()
                };
                scope.spawn(check)
            });
            let parts: Vec<std::thread::ScopedJoinHandle<Vec<String>>> = parts.collect();
            parts
                .into_iter()
                .flat_map(|part| part.join().unwrap())
                .collect()
        });
        assert!(problems.is_empty(), "{problems:#?}");
    }

    /// Compares one model with the list.
    fn check(model: &crate::catalog::Listed, folder: &str) -> Vec<String> {
        let mut problems = Vec::new();
        let folder = std::path::Path::new(folder).join(model.name.replace(':', "_"));
        let Some(template) = Template::open(&folder).unwrap() else {
            println!("{}: no template", model.name);
            return problems;
        };
        let tokenizer = match Tokenizer::open(&folder) {
            Ok(tokenizer) => tokenizer,
            Err(error) => return vec![format!("{}: {error}", model.name)],
        };
        let format = (crate::models::kind(&folder).unwrap().format)(&tokenizer);
        let found = ToolUse::find(&template, &tokenizer, &*format);
        let thinking = super::super::Thinking::find(&template, &tokenizer);
        let end = found.and_then(|found| found.end).map(|end| {
            let is_known = tokenizer.special_tokens().eos.contains(&end);
            let text = String::from_utf8_lossy(tokenizer.token_bytes(end).unwrap());
            format!("{text} {}", if is_known { "" } else { "ADDED" })
        });
        println!(
            "{}: {:?} {end:?} {:?} {thinking:?}",
            model.name,
            found.map(|found| found.form.start),
            found.map(|found| found.style),
        );
        let is_listed = |capability| model.capabilities.contains(&capability);
        if is_listed(crate::Capability::Tools) != found.is_some() {
            problems.push(format!("{}: tools {}", model.name, found.is_some()));
        }
        if thinking.is_known() && !is_listed(crate::Capability::Reasoning) {
            problems.push(format!("{}: reasoning", model.name));
        }
        if let Some(found) = found {
            let problem = round_trip(&template, &tokenizer, &*format, found, &model.name);
            problems.extend(problem);
            let most = if found.style.one_by_one { 1 } else { 2 };
            for count in 1..=most {
                let problem = fits_to_the_rules(&template, &tokenizer, &*format, found, count);
                problems.extend(problem.map(|problem| format!("{}: {problem}", model.name)));
            }
        }
        problems
    }

    /// The rules for calls have to allow what the template writes.
    fn fits_to_the_rules(
        template: &Template,
        tokenizer: &Tokenizer,
        format: &dyn Format,
        found: ToolUse,
        count: usize,
    ) -> Option<String> {
        use crate::{
            chat::Answers,
            grammar::{Grammar, Nodes, Vocabulary},
        };
        let kinds = json!({
            // By name, because some templates sort them
            "count": {"type": "integer", "minimum": 3}, "inner": {"type": "object"},
            "is_new": {"type": "boolean"},
            "list": {"type": "array", "items": {"type": "string", "maxLength": 5}},
            "number": {"enum": ["006", "007"]}, "share": {"type": "number"},
            "text": {"type": "string"},
        });
        let text = match found.form.kind {
            // Templates do not escape these.
            Kind::Python => "Zürich & 北京: {x}, [y]",
            _ => "It's \"new\",\nin <b>Zürich</b> & 北京: {x}, [y] \\ 100%",
        };
        let arguments = json!({
            "count": 12, "inner": {"k": [1, 2], "l": "m"}, "is_new": true, "list": ["a", "b c"],
            "number": "007", "share": -0.5, "text": text,
        });
        let schema = json!({"type": "object", "properties": kinds, "required": ["text"]});
        let tool = Tool::new("save_note").description("Saves it");
        let tool = tool.parameters(schema).strict(true);
        let mut call = Message::assistant("");
        let ids = (0..count).map(|at| format!("call0000{at}"));
        let calls = ids.map(|id| ToolCall::new(id, "save_note", arguments.to_string()));
        call.tool_calls = calls.collect();
        let mut messages = vec![Message::user("Save this."), call.clone()];
        let results = call.tool_calls.iter();
        messages.extend(results.map(|call| Message::tool(&call.id, "RESULT")));
        let prompt = Prompt {
            messages: &messages,
            tools: std::slice::from_ref(&tool),
            arguments: &Arguments::new(),
            style: found.style,
        };
        let text = template.render(&prompt, tokenizer).unwrap();
        let start = text.rfind("Save this.").unwrap();
        // With a message for each call, the header is a part of it.
        let start = match found.form.start {
            "" => match text[start..].find("<|message_model|>") {
                Some(at) => start + at,
                None => start + text[start..].find("assistant")? + "assistant".len(),
            },
            mark => start + text[start..].find(mark)?,
        };
        let writing = match Writing::find(template, tokenizer, &found) {
            Ok(writing) => writing,
            Err(error) => return Some(error.to_string()),
        };
        let mut nodes = Nodes::default();
        let calls = writing.calls(&mut nodes, &[&tool], true).unwrap();
        let arguments = writing.arguments(&mut nodes, &tool).unwrap();
        let answers = Answers {
            text: None,
            calls: Some((writing.start.clone(), calls)),
            tools: vec![("save_note".into(), arguments)],
            is_parallel: true,
        };
        let prompt = tokenizer.encode_prompt(&text[..start]).unwrap();
        let root = format.rules(&prompt, &mut nodes, &answers).unwrap();
        let vocabulary = (0..tokenizer.vocab_size() as u32).map(|id| {
            let bytes = tokenizer.token_bytes(id).unwrap_or_default().to_vec();
            (bytes, tokenizer.is_control(id))
        });
        let begin = std::time::Instant::now();
        let vocabulary = std::sync::Arc::new(Vocabulary::new(vocabulary));
        let grammar = Grammar::new(nodes, root, vocabulary).unwrap();
        let made = begin.elapsed();
        let mut matcher = grammar.matcher();
        let mut slowest = std::time::Duration::ZERO;
        let mut read = Vec::new();
        // Alone, the rest could begin with another space.
        let all = tokenizer.encode_prompt(&text).unwrap();
        let rest = all.strip_prefix(&prompt[..]).map(<[u32]>::to_vec);
        let rest = rest.unwrap_or_else(|| tokenizer.encode_prompt(&text[start..]).unwrap());
        for id in rest {
            if tokenizer.special_tokens().eos.contains(&id) || found.end == Some(id) {
                break;
            }
            let begin = std::time::Instant::now();
            let mask = matcher.allowed();
            slowest = slowest.max(begin.elapsed());
            read.push(id);
            let is_allowed = mask[id as usize / 64] >> (id % 64) & 1 == 1;
            if !matcher.push(id) || !is_allowed {
                let text = tokenizer.decode(&read).unwrap();
                return Some(format!("{count} calls do not fit at `{text}`: {writing:?}"));
            }
        }
        println!("{count} calls: rules made in {made:?}, slowest step {slowest:?}");
        (!matcher.can_end()).then(|| format!("cannot end after {count} calls: {writing:?}"))
    }

    /// Difficult arguments, and text before the call
    fn round_trip(
        template: &Template,
        tokenizer: &Tokenizer,
        format: &dyn Format,
        found: ToolUse,
        name: &str,
    ) -> Option<String> {
        let kinds = json!({
            "text": {"type": "string"}, "count": {"type": "integer"},
            "share": {"type": "number"}, "is_new": {"type": "boolean"},
            "list": {"type": "array", "items": {"type": "string"}},
            "inner": {"type": "object"}, "number": {"type": "string"},
        });
        let arguments = json!({
            "text": "It's \"new\",\nin <b>Zürich</b> & 北京: {x}, [y] \\ 100%",
            "count": 12, "share": -0.5, "is_new": true, "list": ["a", "b c"],
            "inner": {"k": [1, 2], "l": "m"}, "number": "007",
        });
        let tool = Tool::new("save_note")
            .description("Saves it")
            .parameters(json!({"type": "object", "properties": kinds}));
        let mut call = Message::assistant("MARK One moment.");
        call.tool_calls = vec![ToolCall::new(
            "call00001",
            "save_note",
            arguments.to_string(),
        )];
        let prompt = Prompt {
            messages: &[
                Message::user("Save this."),
                call,
                Message::tool("call00001", "RESULT"),
            ],
            tools: std::slice::from_ref(&tool),
            arguments: &Arguments::new(),
            style: found.style,
        };
        let text = match template.render(&prompt, tokenizer) {
            Ok(text) => text,
            Err(error) => return Some(format!("{name}: {error}")),
        };
        let start = text.rfind("Save this.")? + "Save this.".len();
        let ids = tokenizer.encode_prompt(&text[start..]).unwrap();
        let last = text.rfind("007")?;
        let last = tokenizer.encode_prompt(&text[start..last]).unwrap().len();
        let calls = Calls::new(found.form, vec![tool], tokenizer);
        let stop = StopWords::default();
        let mut answer = Answer::new(tokenizer, format.reader(&[]), stop).with_calls(calls);
        let mut pieces = Vec::new();
        for (at, id) in ids.into_iter().enumerate() {
            if at >= last && Some(id) == found.end {
                break;
            }
            answer.push(id, &mut pieces);
        }
        answer.finish(&mut pieces);
        let calls = pieces.iter().filter_map(|piece| match piece {
            Piece::Call(call) => Some(call),
            _ => None,
        });
        let calls: Vec<_> = calls.collect();
        let [call] = calls[..] else {
            return Some(format!(
                "{name}: {} calls in {:?}",
                calls.len(),
                &text[start..]
            ));
        };
        let read = call.parse::<Value>().unwrap_or_default();
        (read != arguments).then(|| format!("{name}: {} in {:?}", call.arguments, &text[start..]))
    }
}
