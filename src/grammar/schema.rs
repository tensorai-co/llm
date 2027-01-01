//! JSON schemas as rules
//!
//! A value often has to fit to several schemas at once, such as all of `allOf`. So everything
//! here is about lists of schemas: a property has to fit to what each of them says about it.
//! What we cannot check is an error, and never ignored.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

use serde_json::{Map, Value, json};

use super::{
    Id, Nodes, number,
    number::Limit,
    pattern::{self, Quote},
    state::{DEAD, Machine},
};

/// A schema with more rules than this is refused.
const MOST_NODES: usize = 400_000;
/// Both work in Python.
const QUOTES: [u8; 2] = *b"\"'";
/// The most patterns for the names of properties at the same place
const MOST_PATTERNS: usize = 4;

type Result<T> = std::result::Result<T, String>;
type Object = Map<String, Value>;

/// How values are written
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Style {
    Json,
    /// `None` and `True` are fine, and so are single quotes.
    Python,
    /// Names without quotes, and texts between these marks
    Marks(Vec<u8>),
}

/// How the values of an object are written if it is not in the usual form, such as
/// `<parameter=city>Paris</parameter>`
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Values {
    /// Before the name
    pub start: Vec<u8>,
    /// Between the name and the value
    pub middle: Vec<u8>,
    /// Another form of it, which some models use for what is not a text
    pub other_middle: Vec<u8>,
    pub end: Vec<u8>,
    /// Between two values
    pub between: Vec<u8>,
    /// A text is written as it is, up to `end`.
    pub is_raw: bool,
}

/// The rules for a schema. With `values`, it has to be about an object, and only what is
/// inside is written.
pub(crate) fn compile(
    nodes: &mut Nodes,
    schema: &Value,
    style: &Style,
    values: Option<&Values>,
) -> Result<Id> {
    let mut paths = HashMap::new();
    find_paths(schema, String::new(), &mut paths);
    let mut compiler = Compiler {
        root: schema,
        paths,
        style,
        known: HashMap::new(),
        open: Vec::new(),
        checked: RefCell::default(),
        spaces: spaces(nodes, style),
        nodes,
    };
    let items = [Item::Whole(schema)];
    let root = match values {
        Some(values) => compiler.values(&items, values),
        None => compiler.rule(&items, None),
    };
    compiler.finish()?;
    root
}

/// Any JSON object
pub(crate) fn any_object() -> &'static Value {
    static ANY: LazyLock<Value> = LazyLock::new(|| json!({"type": "object"}));
    &ANY
}

/// What may be between two parts: nothing, a space, or a new line.
fn spaces(nodes: &mut Nodes, style: &Style) -> Id {
    if matches!(style, Style::Marks(_)) {
        return nodes.empty();
    }
    let space = nodes.text(" ");
    let line = nodes.text("\n");
    let indent = nodes.byte(&[(b' ', b' '), (b'\t', b'\t')]);
    // Some models would write spaces forever.
    let indent = nodes.repeat(indent, 0, Some(64));
    let line = nodes.sequence([line, indent]);
    let any = nodes.choice([space, line]);
    nodes.optional(any)
}

/// Notes the place of each object, for errors.
fn find_paths(value: &Value, path: String, paths: &mut HashMap<*const Object, String>) {
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                let key = key.replace('~', "~0").replace('/', "~1");
                find_paths(value, format!("{path}/{key}"), paths);
            }
            paths.insert(object, path);
        }
        Value::Array(values) => {
            for (at, value) in values.iter().enumerate() {
                find_paths(value, format!("{path}/{at}"), paths);
            }
        }
        _ => {}
    }
}

/// One of the things that a value has to fit to
#[derive(Clone, Copy)]
enum Item<'a> {
    Whole(&'a Value),
    /// What an object says itself, without `anyOf`, `allOf` and `$ref`
    Own(&'a Object),
    /// Any one of these
    Any(&'a [Value]),
}

impl Item<'_> {
    fn key(&self) -> (u8, usize) {
        match *self {
            Self::Whole(value) => (0, std::ptr::from_ref(value).addr()),
            Self::Own(object) => (1, std::ptr::from_ref(object).addr()),
            Self::Any(values) => (2, values.as_ptr().addr()),
        }
    }
}

/// Items without `Whole`
struct Flat<'a> {
    own: Vec<&'a Object>,
    any: Vec<&'a [Value]>,
}

const NULL: u8 = 1;
const BOOLEAN: u8 = 2;
const INTEGER: u8 = 4;
/// Numbers that are not whole. `number` in a schema means both.
const FRACTION: u8 = 8;
const STRING: u8 = 16;
const ARRAY: u8 = 32;
const OBJECT: u8 = 64;
const ALL: u8 = 127;

/// These say nothing about what fits.
const NOTES: &[&str] = &[
    "title",
    "description",
    "default",
    "example",
    "examples",
    "deprecated",
    "discriminator",
    "externalDocs",
    "markdownDescription",
    "readOnly",
    "writeOnly",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "$schema",
    "$id",
    "id",
    "$comment",
    "$defs",
    "definitions",
];
const RULES: &[&str] = &[
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "patternProperties",
    "minProperties",
    "maxProperties",
    "propertyNames",
    "items",
    "prefixItems",
    "additionalItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];

struct Compiler<'a, 'n> {
    root: &'a Value,
    paths: HashMap<*const Object, String>,
    style: &'n Style,
    known: HashMap<(Vec<(u8, usize)>, bool), Id>,
    /// Rules that are still empty
    open: Vec<(Id, Vec<Item<'a>>, Option<Vec<u8>>)>,
    /// The lists of `oneOf` that are fine
    checked: RefCell<HashSet<usize>>,
    spaces: Id,
    nodes: &'n mut Nodes,
}

impl<'a> Compiler<'a, '_> {
    /// An error about one rule
    fn wrong(&self, object: &Object, rule: &str, why: &str) -> String {
        let place = self.paths.get(&std::ptr::from_ref(object));
        let place = place.map_or("", |place| place);
        format!("the schema rule `{place}/{rule}` {why}")
    }

    fn unsupported(&self, object: &Object, rule: &str) -> String {
        self.wrong(object, rule, "is not supported")
    }

    fn object(&self, object: &'a Object, rule: &str) -> Result<Option<&'a Object>> {
        let value = object.get(rule);
        let found = value.map(|value| value.as_object());
        let wrong = || self.wrong(object, rule, "has to be an object");
        found.map(|found| found.ok_or_else(wrong)).transpose()
    }

    fn list(&self, object: &'a Object, rule: &str) -> Result<Option<&'a Vec<Value>>> {
        let value = object.get(rule);
        let found = value.map(|value| value.as_array());
        let wrong = || self.wrong(object, rule, "has to be a list");
        found.map(|found| found.ok_or_else(wrong)).transpose()
    }

    fn count(&self, object: &'a Object, rule: &str) -> Result<Option<u32>> {
        let value = object.get(rule);
        let found = value.map(|value| {
            let whole = value
                .as_f64()
                .filter(|value| *value >= 0.0 && value.fract() == 0.0);
            whole.map(|value| value.min(f64::from(u32::MAX - 1)) as u32)
        });
        let wrong = || self.wrong(object, rule, "has to be a whole number from 0 up");
        found.map(|found| found.ok_or_else(wrong)).transpose()
    }

    /// Follows references, and puts everything into one list. Returns `None` if nothing fits.
    fn flatten(&self, items: &[Item<'a>]) -> Result<Option<Flat<'a>>> {
        let mut flat = Flat {
            own: Vec::new(),
            any: Vec::new(),
        };
        let mut seen: Vec<(u8, usize)> = Vec::new();
        let mut open: Vec<Item<'a>> = items.iter().rev().copied().collect();
        while let Some(item) = open.pop() {
            if seen.contains(&item.key()) {
                continue;
            }
            seen.push(item.key());
            let object = match item {
                Item::Own(object) => {
                    flat.own.push(object);
                    continue;
                }
                Item::Any(values) => {
                    flat.any.push(values);
                    continue;
                }
                Item::Whole(Value::Bool(true)) => continue,
                Item::Whole(Value::Bool(false)) => return Ok(None),
                Item::Whole(Value::Object(object)) => object,
                Item::Whole(_) => return Err("a schema has to be an object".into()),
            };
            let mut more = Vec::new();
            for (rule, value) in object {
                match rule.as_str() {
                    "$ref" => more.push(Item::Whole(self.target(object, value)?)),
                    "allOf" => {
                        let all = self.list(object, rule)?.into_iter().flatten();
                        more.extend(all.map(Item::Whole));
                    }
                    "anyOf" => {
                        more.extend(self.list(object, rule)?.map(|list| Item::Any(list)));
                    }
                    "oneOf" => {
                        let list = self.list(object, rule)?;
                        if let Some(list) = list {
                            self.check_that_only_one_fits(object, list)?;
                            more.push(Item::Any(list));
                        }
                    }
                    rule if NOTES.contains(&rule) || rule.starts_with("x-") => {}
                    rule if RULES.contains(&rule) => {}
                    _ => return Err(self.unsupported(object, rule)),
                }
            }
            if object.keys().any(|rule| RULES.contains(&rule.as_str())) {
                more.insert(0, Item::Own(object));
            }
            open.extend(more.into_iter().rev());
        }
        Ok(Some(flat))
    }

    fn target(&self, object: &Object, value: &Value) -> Result<&'a Value> {
        let path = value.as_str().and_then(|text| text.strip_prefix('#'));
        let path = path
            .and_then(decoded)
            .filter(|path| path.is_empty() || path.starts_with('/'));
        let path = path.ok_or_else(|| self.wrong(object, "$ref", "has to begin with `#`"))?;
        let target = self.root.pointer(&path);
        target.ok_or_else(|| self.wrong(object, "$ref", "leads nowhere"))
    }

    /// `oneOf` is only the same as `anyOf` if no value fits to two of them.
    fn check_that_only_one_fits(&self, object: &Object, list: &'a [Value]) -> Result<()> {
        // One of them can have the same list again.
        if !self.checked.borrow_mut().insert(list.as_ptr().addr()) {
            return Ok(());
        }
        for (at, first) in list.iter().enumerate() {
            for second in &list[..at] {
                if !self.are_apart(&[Item::Whole(first)], &[Item::Whole(second)], 0)? {
                    let why = "has two schemas that could fit to the same value. Use `anyOf`";
                    return Err(self.wrong(object, "oneOf", why));
                }
            }
        }
        Ok(())
    }

    /// Whether it is clear that nothing fits to both.
    fn are_apart(&self, first: &[Item<'a>], second: &[Item<'a>], depth: usize) -> Result<bool> {
        let (Some(first), Some(second)) = (self.flatten(first)?, self.flatten(second)?) else {
            return Ok(true);
        };
        let (first_types, second_types) = (self.types(&first.own)?, self.types(&second.own)?);
        let common = first_types & second_types;
        if common == 0 {
            return Ok(true);
        }
        if let (Some(first), Some(second)) = (self.fixed(&first.own)?, self.fixed(&second.own)?) {
            return Ok(!first.iter().any(|value| second.contains(value)));
        }
        if common != OBJECT || depth > 3 {
            return Ok(false);
        }
        let (first, second) = (self.properties(&first.own)?, self.properties(&second.own)?);
        for (here, there) in [(&first, &second), (&second, &first)] {
            for property in here.listed.iter().filter(|property| property.is_required) {
                let other = there
                    .listed
                    .iter()
                    .find(|other| other.name == property.name);
                let is_apart = match other {
                    Some(other) if !other.is_required => {
                        self.are_apart(&property.items, &other.items, depth + 1)?
                            || self.flatten(&other.items)?.is_none()
                    }
                    Some(other) => self.are_apart(&property.items, &other.items, depth + 1)?,
                    None => there.is_closed(self)?,
                };
                if is_apart {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn types(&self, own: &[&'a Object]) -> Result<u8> {
        let mut types = ALL;
        for object in own {
            let Some(value) = object.get("type") else {
                continue;
            };
            let names = match value {
                Value::Array(names) => &names[..],
                name => std::slice::from_ref(name),
            };
            let mut these = 0;
            for name in names {
                these |= match name.as_str() {
                    Some("null") => NULL,
                    Some("boolean") => BOOLEAN,
                    Some("integer") => INTEGER,
                    Some("number") => INTEGER | FRACTION,
                    Some("string") => STRING,
                    Some("array") => ARRAY,
                    Some("object") => OBJECT,
                    _ => return Err(self.wrong(object, "type", "has an unknown name")),
                };
            }
            types &= these;
        }
        Ok(types)
    }

    /// The values of `enum` and `const`
    fn fixed(&self, own: &[&'a Object]) -> Result<Option<Vec<&'a Value>>> {
        let mut fixed: Option<Vec<&Value>> = None;
        for object in own {
            let list = self.list(object, "enum")?.map(|list| list.iter().collect());
            let only = object.get("const").map(|value| vec![value]);
            for values in [list, only].into_iter().flatten() {
                fixed = Some(match fixed {
                    Some(mut before) => {
                        before.retain(|value| values.contains(value));
                        before
                    }
                    None => values,
                });
            }
        }
        Ok(fixed)
    }

    /// The rules for a value that fits to all items. With `end`, a text is written as it is, and
    /// the end follows. The rules come later, because they can need themselves.
    fn rule(&mut self, items: &[Item<'a>], end: Option<&[u8]>) -> Result<Id> {
        let key = (items.iter().map(Item::key).collect(), end.is_some());
        if let Some(&id) = self.known.get(&key) {
            return Ok(id);
        }
        if self.nodes.len() > MOST_NODES {
            return Err("the schema is too large".into());
        }
        let id = self.nodes.later();
        self.known.insert(key, id);
        let end = end.map(<[u8]>::to_vec);
        self.open.push((id, items.to_vec(), end));
        Ok(id)
    }

    /// Makes all rules that were needed so far.
    fn finish(&mut self) -> Result<()> {
        while let Some((id, items, end)) = self.open.pop() {
            let end = end.as_deref();
            let rule = match self.flatten(&items)? {
                None => self.nodes.never(),
                Some(flat) => match split(&flat) {
                    Some(cases) => {
                        let cases = cases.iter().map(|case| self.rule(case, end));
                        let cases = cases.collect::<Result<Vec<_>>>()?;
                        self.nodes.choice(cases)
                    }
                    None => self.value(&flat.own, end)?,
                },
            };
            self.nodes.set(id, rule);
        }
        Ok(())
    }

    fn value(&mut self, own: &[&'a Object], end: Option<&[u8]>) -> Result<Id> {
        let types = self.types(own)?;
        let mut parts = Vec::new();
        if let Some(values) = self.fixed(own)? {
            for value in self.that_fit(values, own)? {
                parts.push(match (value, end) {
                    (Value::String(text), Some(end)) => {
                        let text = [text.as_bytes(), end].concat();
                        self.nodes.text(text)
                    }
                    (value, end) => {
                        let value = self.exactly(value);
                        self.with_end(value, end)
                    }
                });
            }
            return Ok(self.nodes.choice(parts));
        }
        if types & STRING > 0 {
            parts.push(self.string(own, end)?);
        }
        let mut others = Vec::new();
        for (kind, word) in [(NULL, "null"), (BOOLEAN, "true"), (BOOLEAN, "false")] {
            if types & kind > 0 {
                others.push(self.word(word));
            }
        }
        if types & (INTEGER | FRACTION) > 0 {
            others.push(self.number(own, types & FRACTION == 0)?);
        }
        if types & ARRAY > 0 {
            others.push(self.array(own)?);
        }
        if types & OBJECT > 0 {
            others.push(self.object_value(own)?);
        }
        if !others.is_empty() {
            let others = self.nodes.choice(others);
            parts.push(self.with_end(others, end));
        }
        Ok(self.nodes.choice(parts))
    }

    fn with_end(&mut self, value: Id, end: Option<&[u8]>) -> Id {
        match end {
            Some(end) => {
                let end = self.nodes.text(end);
                self.nodes.sequence([value, end])
            }
            None => value,
        }
    }

    /// `null`, `true` or `false`
    fn word(&mut self, word: &str) -> Id {
        let json = self.nodes.text(word);
        if *self.style != Style::Python {
            return json;
        }
        let python = self.nodes.text(match word {
            "null" => "None",
            "true" => "True",
            _ => "False",
        });
        self.nodes.choice([python, json])
    }

    /// One value of `enum`
    fn exactly(&mut self, value: &Value) -> Id {
        let parts = match value {
            Value::Null => return self.word("null"),
            Value::Bool(true) => return self.word("true"),
            Value::Bool(false) => return self.word("false"),
            Value::Number(number) => return self.nodes.text(number.to_string()),
            Value::String(text) => return self.quoted(text),
            Value::Array(values) => {
                let values: Vec<_> = values.iter().map(|value| self.exactly(value)).collect();
                ("[", values, "]")
            }
            Value::Object(values) => {
                let values = values.iter().map(|(name, value)| {
                    let (name, value) = (self.name(name), self.exactly(value));
                    self.nodes.sequence([name, value])
                });
                let values: Vec<_> = values.collect();
                ("{", values, "}")
            }
        };
        let (start, values, end) = parts;
        let mut all = vec![self.nodes.text(start), self.spaces];
        for (at, value) in values.into_iter().enumerate() {
            if at > 0 {
                all.extend([self.nodes.text(","), self.spaces]);
            }
            all.push(value);
        }
        all.extend([self.spaces, self.nodes.text(end)]);
        self.nodes.sequence(all)
    }

    /// The values of `enum` that also fit to the other rules
    fn that_fit(&self, values: Vec<&'a Value>, own: &[&'a Object]) -> Result<Vec<&'a Value>> {
        let types = self.types(own)?;
        let is_type = |value: &&Value| {
            let kind = match value {
                Value::Null => NULL,
                Value::Bool(_) => BOOLEAN,
                Value::Number(number) if number.as_f64().is_some_and(|n| n.fract() == 0.0) => {
                    INTEGER
                }
                Value::Number(_) => FRACTION,
                Value::String(_) => STRING,
                Value::Array(_) => ARRAY,
                Value::Object(_) => OBJECT,
            };
            types & kind > 0
        };
        let values: Vec<_> = values.into_iter().filter(is_type).collect();
        let is_fixed = |rule: &String| ["enum", "const"].contains(&rule.as_str());
        let is_simple =
            |rule: &String| is_fixed(rule) || rule == "type" || !RULES.contains(&rule.as_str());
        if own.iter().all(|object| object.keys().all(is_simple)) {
            return Ok(values);
        }
        // The same rules without `enum`, for the values in their usual form
        let others = own.iter().map(|object| {
            // All others were followed already.
            let is_rule = |rule: &String| RULES.contains(&rule.as_str()) && !is_fixed(rule);
            let rules = object.iter().filter(|(rule, _)| is_rule(rule));
            Value::Object(
                rules
                    .map(|(rule, value)| (rule.clone(), value.clone()))
                    .collect(),
            )
        });
        let mut others = json!({ "allOf": others.collect::<Vec<_>>() });
        for name in ["$defs", "definitions"] {
            if let Some(shared) = self.root.get(name) {
                others[name] = shared.clone();
            }
        }
        let mut nodes = Nodes::default();
        let root = compile(&mut nodes, &others, &Style::Json, None)?;
        let mut machine = Machine::new(nodes, root);
        let mut fitting = Vec::new();
        for value in values {
            let state = machine.follow(machine.start(), value.to_string().as_bytes());
            if state != DEAD && machine.can_end(state) {
                fitting.push(value);
            } else if value.is_object() || value.is_array() {
                // It could be only the order.
                return Err("`enum` with objects or lists has to be without other rules".into());
            }
        }
        Ok(fitting)
    }

    /// A text that is known
    fn quoted(&mut self, text: &str) -> Id {
        match self.style {
            Style::Json => self.between_quotes(b'"', |nodes, quote| quote.text(nodes, text)),
            Style::Python => {
                let parts = QUOTES
                    .map(|mark| self.between_quotes(mark, |nodes, quote| quote.text(nodes, text)));
                self.nodes.choice(parts)
            }
            Style::Marks(mark) => {
                let text = [mark, text.as_bytes(), mark].concat();
                self.nodes.text(text)
            }
        }
    }

    fn between_quotes(&mut self, mark: u8, inside: impl FnOnce(&mut Nodes, Quote) -> Id) -> Id {
        let quote = self.nodes.text([mark]);
        let inside = inside(self.nodes, Quote::Escaped(mark));
        self.nodes.sequence([quote, inside, quote])
    }

    fn string(&mut self, own: &[&'a Object], end: Option<&[u8]>) -> Result<Id> {
        let (mut least, mut most, mut patterns) = (0, None::<u32>, Vec::new());
        for object in own {
            least = least.max(self.count(object, "minLength")?.unwrap_or(0));
            let limit = self.count(object, "maxLength")?;
            most = most.into_iter().chain(limit).min();
            if let Some(value) = object.get("pattern") {
                let text = value.as_str();
                let text = text.ok_or_else(|| self.wrong(object, "pattern", "has to be a text"))?;
                patterns.push((*object, "pattern", text.to_owned()));
            }
            if let Some(value) = object.get("format") {
                // Numbers have formats, too.
                let is_about_numbers = value.as_str().is_some_and(is_number_format);
                let Some(text) = value.as_str().and_then(pattern::format) else {
                    if is_about_numbers {
                        continue;
                    }
                    return Err(self.unsupported(object, "format"));
                };
                patterns.push((*object, "format", text));
            }
        }
        let wrong: Vec<_> = patterns
            .iter()
            .map(|(object, rule, _)| self.unsupported(object, rule))
            .collect();
        let has_limits = least > 0 || most.is_some();
        let inside = |nodes: &mut Nodes, quote: Quote| {
            let any = quote.any(nodes);
            let mut inside = None;
            if has_limits || patterns.is_empty() {
                inside = Some(nodes.repeat(any, least, most));
            }
            for ((.., text), wrong) in patterns.iter().zip(&wrong) {
                let next = pattern::pattern(nodes, text, quote).ok_or_else(|| wrong.clone())?;
                inside = Some(match inside {
                    Some(before) => nodes.both(next, before),
                    None => next,
                });
            }
            Ok::<_, String>(inside.unwrap_or(any))
        };
        let is_free = patterns.is_empty() && !has_limits;
        let (mark, start) = match (end, self.style) {
            (Some(end), _) => (end.to_vec(), None),
            (None, Style::Marks(mark)) => (mark.clone(), Some(mark)),
            (None, style) => {
                let marks = if *style == Style::Json {
                    &b"\""[..]
                } else {
                    &b"\"'"[..]
                };
                let mut parts = Vec::new();
                for &mark in marks {
                    let mut result = Ok(0);
                    let text = self.between_quotes(mark, |nodes, quote| {
                        result = inside(nodes, quote);
                        result.clone().unwrap_or(0)
                    });
                    result?;
                    parts.push(text);
                }
                return Ok(self.nodes.choice(parts));
            }
        };
        let mut parts = Vec::new();
        if let Some(start) = start {
            parts.push(self.nodes.text(start));
        }
        if is_free {
            parts.push(self.nodes.until(&mark));
        } else {
            parts.push(inside(self.nodes, Quote::Raw)?);
            parts.push(self.nodes.text(&mark));
        }
        Ok(self.nodes.sequence(parts))
    }

    fn number(&mut self, own: &[&'a Object], is_whole: bool) -> Result<Id> {
        let (mut least, mut most) = (None::<Limit>, None::<Limit>);
        let mut steps = Vec::new();
        for object in own {
            for (rule, is_least, is_open) in [
                ("minimum", true, false),
                ("exclusiveMinimum", true, true),
                ("maximum", false, false),
                ("exclusiveMaximum", false, true),
            ] {
                let Some(value) = object.get(rule) else {
                    continue;
                };
                let limit = value
                    .as_number()
                    .and_then(|number| Limit::new(number, is_open));
                let limit = limit.ok_or_else(|| self.unsupported(object, rule))?;
                let (side, stricter): (_, fn(Limit, Limit) -> Limit) = if is_least {
                    (&mut least, Limit::larger)
                } else {
                    (&mut most, Limit::smaller)
                };
                *side = Some(match side.take() {
                    Some(before) => stricter(before, limit),
                    None => limit,
                });
            }
            if let Some(value) = object.get("format") {
                let name = value.as_str().unwrap_or_default();
                if let Some((from, to)) = whole_range(name) {
                    let limit = |number: serde_json::Number| Limit::new(&number, false);
                    let (from, to) = (limit(from.into()), limit(to.into()));
                    least = least.into_iter().chain(from).reduce(Limit::larger);
                    most = most.into_iter().chain(to).reduce(Limit::smaller);
                } else if !is_number_format(name) && pattern::format(name).is_none() {
                    return Err(self.unsupported(object, "format"));
                }
            }
            if let Some(value) = object.get("multipleOf") {
                let step = value.as_number().and_then(step_of);
                steps.push(step.ok_or_else(|| self.unsupported(object, "multipleOf"))?);
            }
        }
        let mut number = number::between(self.nodes, is_whole, least.as_ref(), most.as_ref());
        for (step, decimals) in steps {
            let multiple = self.nodes.add(super::Node::Multiple { step, decimals });
            number = self.nodes.both(number, multiple);
        }
        Ok(number)
    }

    fn array(&mut self, own: &[&'a Object]) -> Result<Id> {
        let (mut least, mut most) = (0, None::<u32>);
        // For each schema: the first items, and all others
        let mut all = Vec::new();
        for object in own {
            least = least.max(self.count(object, "minItems")?.unwrap_or(0));
            most = most
                .into_iter()
                .chain(self.count(object, "maxItems")?)
                .min();
            if object
                .get("uniqueItems")
                .is_some_and(|value| *value != false)
            {
                return Err(self.unsupported(object, "uniqueItems"));
            }
            // Before 2020, `items` had both meanings.
            let (first, others) = match object.get("items") {
                Some(Value::Array(first)) => (&first[..], object.get("additionalItems")),
                others => {
                    let first = self.list(object, "prefixItems")?;
                    (first.map_or(&[][..], |first| first), others)
                }
            };
            all.push((first, others));
        }
        let first = all.iter().map(|(first, _)| first.len()).max().unwrap_or(0) as u32;
        let item = |at: u32| -> Vec<Item<'a>> {
            let of_each = all
                .iter()
                .filter_map(|(first, others)| first.get(at as usize).or(*others).map(Item::Whole));
            of_each.collect()
        };
        let comma = self.nodes.text(",");
        let comma = self.nodes.sequence([comma, self.spaces]);
        // From the last one to the first
        let others = self.rule(&item(first), None)?;
        let more = self.nodes.sequence([comma, others]);
        let left = |limit: Option<u32>, used: u32| limit.map(|limit| limit.saturating_sub(used));
        let mut rest = if first > 0 {
            self.nodes
                .repeat(more, least.saturating_sub(first), left(most, first))
        } else {
            let more = self
                .nodes
                .repeat(more, least.saturating_sub(1), left(most, 1));
            let some = self.nodes.sequence([others, more]);
            let some = if most == Some(0) {
                self.nodes.never()
            } else {
                some
            };
            if least == 0 {
                self.nodes.optional(some)
            } else {
                some
            }
        };
        for at in (0..first).rev() {
            let value = self.rule(&item(at), None)?;
            let some = match at {
                0 => self.nodes.sequence([value, rest]),
                _ => self.nodes.sequence([comma, value, rest]),
            };
            let is_allowed = most.is_none_or(|most| at < most);
            let some = if is_allowed { some } else { self.nodes.never() };
            rest = if at >= least {
                self.nodes.optional(some)
            } else {
                some
            };
        }
        let (start, end) = (self.nodes.text("["), self.nodes.text("]"));
        Ok(self
            .nodes
            .sequence([start, self.spaces, rest, self.spaces, end]))
    }

    fn object_value(&mut self, own: &[&'a Object]) -> Result<Id> {
        let properties = self.properties(own)?;
        let mut listed = Vec::new();
        for property in &properties.listed {
            let name = self.name(&property.name);
            let value = self.rule(&property.items, None)?;
            listed.push((self.nodes.sequence([name, value]), property.is_required));
        }
        let mut others = Vec::new();
        for (name, items) in self.other_names(&properties)? {
            let colon = self.nodes.text(":");
            let value = self.rule(&items, None)?;
            others.push(self.nodes.sequence([name, colon, self.spaces, value]));
        }
        let comma = self.nodes.text(",");
        let comma = self.nodes.sequence([comma, self.spaces]);
        let inside = self.in_order(&listed, others, comma);
        let (start, end) = (self.nodes.text("{"), self.nodes.text("}"));
        Ok(self
            .nodes
            .sequence([start, self.spaces, inside, self.spaces, end]))
    }

    /// The name of a property, with everything up to its value
    fn name(&mut self, name: &str) -> Id {
        let name = match self.style {
            // It can only be without marks if it is simple.
            Style::Marks(_) if is_word(name) => self.nodes.text(name),
            _ => self.quoted(name),
        };
        let colon = self.nodes.text(":");
        self.nodes.sequence([name, colon, self.spaces])
    }

    /// An object that is not in the usual form
    fn values(&mut self, items: &[Item<'a>], values: &Values) -> Result<Id> {
        let Some(flat) = self.flatten(items)? else {
            return Ok(self.nodes.never());
        };
        if let Some(cases) = split(&flat) {
            let cases = cases.iter().map(|case| self.values(case, values));
            let cases = cases.collect::<Result<Vec<_>>>()?;
            return Ok(self.nodes.choice(cases));
        }
        if self.types(&flat.own)? & OBJECT == 0 {
            return Err("the parameters of a tool have to be an object".into());
        }
        let properties = self.properties(&flat.own)?;
        let raw_end = values.is_raw.then_some(&values.end[..]);
        let mut listed = Vec::new();
        for property in &properties.listed {
            let name = self
                .nodes
                .text([&values.start, property.name.as_bytes()].concat());
            let middle = self.nodes.text(&values.middle);
            let other = &values.other_middle;
            let middle = if other.is_empty() || *other == values.middle {
                middle
            } else {
                let other = self.nodes.text(other);
                self.nodes.choice([middle, other])
            };
            let value = self.rule(&property.items, raw_end)?;
            let end = self
                .nodes
                .text(if values.is_raw { &[][..] } else { &values.end });
            listed.push((
                self.nodes.sequence([name, middle, value, end]),
                property.is_required,
            ));
        }
        // Other names could be mistaken for something else, and no tool needs them.
        let between = self.nodes.text(&values.between);
        Ok(self.in_order(&listed, Vec::new(), between))
    }

    /// Properties in the order of the schema, and then any number of others
    fn in_order(&mut self, listed: &[(Id, bool)], others: Vec<Id>, comma: Id) -> Id {
        let other = self.nodes.choice(others);
        let more = self.nodes.sequence([comma, other]);
        let more = self.nodes.repeat(more, 0, None);
        let some = self.nodes.sequence([other, more]);
        // What can follow if nothing was written so far, and if something was
        let (mut first, mut next) = (self.nodes.optional(some), more);
        for &(property, is_required) in listed.iter().rev() {
            let with_first = self.nodes.sequence([property, next]);
            let with_next = self.nodes.sequence([comma, property, next]);
            if is_required {
                (first, next) = (with_first, with_next);
            } else {
                first = self.nodes.choice([with_first, first]);
                next = self.nodes.choice([with_next, next]);
            }
        }
        first
    }

    fn properties(&self, own: &[&'a Object]) -> Result<Properties<'a>> {
        let mut found = Properties {
            listed: Vec::new(),
            patterns: Vec::new(),
            others: Vec::new(),
        };
        let mut required = Vec::new();
        let mut names: Vec<&'a str> = Vec::new();
        for object in own {
            for rule in ["minProperties", "maxProperties", "propertyNames"] {
                if object.contains_key(rule) {
                    let is_met = rule == "minProperties"
                        && self.count(object, rule)?.unwrap_or(0) as usize
                            <= self.list(object, "required")?.map_or(0, Vec::len);
                    if !is_met {
                        return Err(self.unsupported(object, rule));
                    }
                }
            }
            for name in self.list(object, "required")?.into_iter().flatten() {
                let name = name.as_str();
                let wrong = || self.wrong(object, "required", "has to be a list of names");
                required.push(name.ok_or_else(wrong)?);
            }
            let listed = self.object(object, "properties")?;
            names.extend(
                listed
                    .into_iter()
                    .flat_map(|listed| listed.keys())
                    .map(String::as_str),
            );
            let patterns = self.object(object, "patternProperties")?;
            let start = found.patterns.len();
            for (text, value) in patterns.into_iter().flatten() {
                let wrong = || self.unsupported(object, "patternProperties");
                pattern::pattern(&mut Nodes::default(), text, Quote::Raw).ok_or_else(wrong)?;
                found.patterns.push((text, value));
            }
            if found.patterns.len() > MOST_PATTERNS {
                return Err(self.unsupported(object, "patternProperties"));
            }
            let range = start..found.patterns.len();
            found
                .others
                .push((range, object.get("additionalProperties")));
        }
        names.extend(&required);
        let mut seen: Vec<&str> = Vec::new();
        for name in names {
            if seen.contains(&name) {
                continue;
            }
            seen.push(name);
            let mut items = Vec::new();
            let fits = |(text, _): &(&String, &Value)| fits(text, name);
            for (object, (range, others)) in own.iter().zip(&found.others) {
                let listed = self.object(object, "properties")?;
                let listed = listed.and_then(|listed| listed.get(name));
                let patterns = found.patterns[range.clone()].iter();
                let patterns: Vec<_> = patterns.filter(|pattern| fits(pattern)).collect();
                if listed.is_none() && patterns.is_empty() {
                    items.extend(others.map(Item::Whole));
                }
                items.extend(listed.map(Item::Whole));
                items.extend(patterns.iter().map(|(_, value)| Item::Whole(value)));
            }
            let is_required = required.contains(&name);
            found.listed.push(Property {
                name: name.to_owned(),
                items,
                is_required,
            });
        }
        if matches!(self.style, Style::Marks(_)) {
            // Their templates sort the names.
            let key = |property: &Property| property.name.to_lowercase();
            found.listed.sort_by_key(key);
        }
        Ok(found)
    }

    /// Names that are not listed, and what fits to them
    fn other_names(&mut self, properties: &Properties<'a>) -> Result<Vec<(Id, Vec<Item<'a>>)>> {
        let mut found = Vec::new();
        for chosen in 0..1usize << properties.patterns.len() {
            let is_chosen = |at: usize| chosen >> at & 1 == 1;
            let items = properties.items(is_chosen);
            if self.flatten(&items)?.is_none() {
                continue;
            }
            let marks = match self.style {
                // Names have no marks.
                Style::Marks(_) => vec![(Vec::new(), Quote::Raw)],
                Style::Json => vec![(b"\"".to_vec(), Quote::Escaped(b'"'))],
                Style::Python => QUOTES
                    .map(|mark| (vec![mark], Quote::Escaped(mark)))
                    .to_vec(),
            };
            let names: Vec<_> = marks
                .into_iter()
                .map(|(mark, quote)| {
                    let name = self.other_name(properties, is_chosen, quote);
                    let mark = self.nodes.text(mark);
                    self.nodes.sequence([mark, name, mark])
                })
                .collect();
            found.push((self.nodes.choice(names), items));
        }
        Ok(found)
    }

    /// Any name that is not listed, and fits only to the chosen patterns
    fn other_name(
        &mut self,
        properties: &Properties<'a>,
        is_chosen: impl Fn(usize) -> bool,
        quote: Quote,
    ) -> Id {
        // Each name in only one way, so that it can be compared.
        let mut name = if quote == Quote::Raw {
            let word = [(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')];
            let word = self.nodes.byte(&word);
            self.nodes.repeat(word, 1, None)
        } else {
            let any = quote.plain(self.nodes);
            self.nodes.repeat(any, 0, None)
        };
        if !properties.listed.is_empty() {
            let listed = properties.listed.iter();
            let listed = listed.map(|property| quote.text(self.nodes, &property.name));
            let listed: Vec<_> = listed.collect();
            let listed = self.nodes.choice(listed);
            name = self.nodes.except(name, listed);
        }
        for (at, (text, _)) in properties.patterns.iter().enumerate() {
            let Some(pattern) = pattern::pattern(self.nodes, text, quote) else {
                continue; // It was checked before.
            };
            name = if is_chosen(at) {
                self.nodes.both(name, pattern)
            } else {
                self.nodes.except(name, pattern)
            };
        }
        name
    }
}

/// What several schemas say about the properties of an object
struct Properties<'a> {
    listed: Vec<Property<'a>>,
    patterns: Vec<(&'a String, &'a Value)>,
    /// For each schema: its patterns, and what all other names have to fit to
    others: Vec<(std::ops::Range<usize>, Option<&'a Value>)>,
}

struct Property<'a> {
    name: String,
    items: Vec<Item<'a>>,
    is_required: bool,
}

impl<'a> Properties<'a> {
    /// What a name has to fit to that is not listed, but fits to these patterns
    fn items(&self, is_chosen: impl Fn(usize) -> bool) -> Vec<Item<'a>> {
        let chosen = self
            .patterns
            .iter()
            .enumerate()
            .filter(|(at, _)| is_chosen(*at));
        let mut items: Vec<_> = chosen.map(|(_, (_, value))| Item::Whole(value)).collect();
        for (range, others) in &self.others {
            if !range.clone().any(&is_chosen) {
                items.extend(others.map(Item::Whole));
            }
        }
        items
    }

    /// Whether there can be no other names.
    fn is_closed(&self, compiler: &Compiler<'a, '_>) -> Result<bool> {
        let is_closed = compiler.flatten(&self.items(|_| false))?.is_none();
        Ok(self.patterns.is_empty() && is_closed)
    }
}

/// The lists of items to choose from, if there is anything to choose
fn split<'a>(flat: &Flat<'a>) -> Option<Vec<Vec<Item<'a>>>> {
    let (first, others) = flat.any.split_first()?;
    let own = flat.own.iter().map(|object| Item::Own(object));
    let same: Vec<_> = own.chain(others.iter().map(|any| Item::Any(any))).collect();
    let cases = first.iter().map(|case| {
        let mut items = same.clone();
        items.push(Item::Whole(case));
        items
    });
    Some(cases.collect())
}

fn is_word(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|char| char.is_ascii_alphanumeric() || "_-".contains(char))
}

/// Whether a name fits to a pattern.
fn fits(text: &str, name: &str) -> bool {
    let mut nodes = Nodes::default();
    let Some(root) = pattern::pattern(&mut nodes, text, Quote::Raw) else {
        return false;
    };
    let mut machine = Machine::new(nodes, root);
    let state = machine.follow(machine.start(), name.as_bytes());
    state != DEAD && machine.can_end(state)
}

/// The names that generated schemas have for types of numbers
fn is_number_format(name: &str) -> bool {
    whole_range(name).is_some()
        || [
            "int", "uint", "int64", "uint64", "int128", "uint128", "float", "double",
        ]
        .contains(&name)
}

fn whole_range(name: &str) -> Option<(i64, u64)> {
    Some(match name {
        "int8" => (i8::MIN.into(), i8::MAX as u64),
        "int16" => (i16::MIN.into(), i16::MAX as u64),
        "int32" => (i32::MIN.into(), i32::MAX as u64),
        "int64" | "int" => (i64::MIN, i64::MAX as u64),
        "uint8" => (0, u8::MAX.into()),
        "uint16" => (0, u16::MAX.into()),
        "uint32" => (0, u32::MAX.into()),
        "uint64" | "uint" => (0, u64::MAX),
        _ => return None,
    })
}

/// Whole steps, or decimal ones such as 0.01: `(25, 2)` is 0.25.
fn step_of(number: &serde_json::Number) -> Option<(u32, u32)> {
    let text = number.as_f64().filter(|value| *value > 0.0)?.to_string();
    let (whole, fraction) = text.split_once('.').unwrap_or((&text, ""));
    let step = format!("{whole}{fraction}").parse().ok()?;
    // The remainder and the decimals share 32 bits.
    let is_small = u64::from(step) * (fraction.len() as u64 + 2) < 1 << 30;
    (step > 0 && fraction.len() <= 9 && is_small).then_some((step, fraction.len() as u32))
}

/// References are written as in addresses.
fn decoded(text: &str) -> Option<String> {
    let mut bytes = Vec::new();
    let mut rest = text.bytes();
    while let Some(byte) = rest.next() {
        if byte != b'%' {
            bytes.push(byte);
            continue;
        }
        let hex = [rest.next()?, rest.next()?];
        bytes.push(u8::from_str_radix(str::from_utf8(&hex).ok()?, 16).ok()?);
    }
    String::from_utf8(bytes).ok()
}
