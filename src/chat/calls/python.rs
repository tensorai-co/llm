//! Calls that look like Python: `get_weather(city='Paris', days=2)`

use serde_json::{Map, Value};

use super::Found;

/// Reads one call after the other. They can be in a list, or each on its own line.
pub(super) fn read(text: &str) -> Option<Vec<Found>> {
    let mut text = Reader(text);
    let is_list = text.skip("[");
    let mut found = Vec::new();
    loop {
        while text.skip(",") || text.skip(";") {}
        if text.0.trim_start().is_empty() || is_list && text.skip("]") {
            return (!found.is_empty()).then_some(found);
        }
        found.push(text.call()?);
    }
}

/// A value in Python, or in JSON.
pub(super) fn value(text: &str) -> Option<Value> {
    let mut text = Reader(text);
    let value = text.value()?;
    text.0.trim_start().is_empty().then_some(value)
}

/// What was not read yet
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    /// Skips spaces, and then this, if it is there.
    fn skip(&mut self, what: &str) -> bool {
        self.0 = self.0.trim_start();
        let rest = self.0.strip_prefix(what);
        self.0 = rest.unwrap_or(self.0);
        rest.is_some()
    }

    /// Everything until a character that is not part of a name or a number
    fn word(&mut self, others: &str) -> &'a str {
        self.0 = self.0.trim_start();
        let is_end = |char: char| !(char.is_alphanumeric() || others.contains(char));
        let end = self.0.find(is_end).unwrap_or(self.0.len());
        let (word, rest) = self.0.split_at(end);
        self.0 = rest;
        word
    }

    fn call(&mut self) -> Option<Found> {
        let name = self.word("_.-/:");
        if name.is_empty() || !self.skip("(") {
            return None;
        }
        let mut arguments = Map::new();
        while !self.skip(")") {
            let key = self.word("_-.$");
            if key.is_empty() || !self.skip("=") {
                return None;
            }
            arguments.insert(key.to_owned(), self.value()?);
            if !self.skip(",") && !self.0.trim_start().starts_with(')') {
                return None;
            }
        }
        Some(Found::new(name, arguments))
    }

    fn value(&mut self) -> Option<Value> {
        self.0 = self.0.trim_start();
        match self.0.chars().next()? {
            '[' | '(' => {
                let end = if self.0.starts_with('[') { "]" } else { ")" };
                self.0 = &self.0[1..];
                let mut values = Vec::new();
                while !self.skip(end) {
                    values.push(self.value()?);
                    if !self.skip(",") && !self.0.trim_start().starts_with(end) {
                        return None;
                    }
                }
                Some(values.into())
            }
            '{' => {
                self.0 = &self.0[1..];
                let mut values = Map::new();
                while !self.skip("}") {
                    let key = match self.value()? {
                        Value::String(key) => key,
                        key => key.to_string(),
                    };
                    if !self.skip(":") {
                        return None;
                    }
                    values.insert(key, self.value()?);
                    if !self.skip(",") && !self.0.trim_start().starts_with('}') {
                        return None;
                    }
                }
                Some(values.into())
            }
            '"' | '\'' => self.string().map(Value::String),
            _ => match self.word("_+-.") {
                "True" | "true" => Some(true.into()),
                "False" | "false" => Some(false.into()),
                "None" | "null" => Some(Value::Null),
                number => number_from(number),
            },
        }
    }

    /// A string. Templates do not escape quotes inside, so a quote only ends it if the rest
    /// looks like the end of a value.
    fn string(&mut self) -> Option<String> {
        let text = self.0;
        let quote = text.chars().next()?;
        let is_long = ["\"\"\"", "'''"].iter().any(|mark| text.starts_with(mark));
        let mark = &text[..if is_long { 3 } else { 1 }];
        let mut chars = text[mark.len()..].char_indices();
        let mut value = String::new();
        while let Some((at, char)) = chars.next() {
            let at = at + mark.len();
            if char == '\\' {
                let (_, next) = chars.next()?;
                match next {
                    'n' => value.push('\n'),
                    't' => value.push('\t'),
                    'r' => value.push('\r'),
                    'b' => value.push('\u{8}'),
                    'f' => value.push('\u{c}'),
                    '\n' => {}
                    'u' | 'x' => {
                        let count = if next == 'u' { 4 } else { 2 };
                        let first = hex(&mut chars, count)?;
                        value.push(match char::from_u32(first) {
                            Some(char) => char,
                            // The second half of a character follows, as in JSON.
                            None => {
                                let is_pair = chars.next()?.1 == '\\' && chars.next()?.1 == 'u';
                                let second = is_pair.then(|| hex(&mut chars, 4))??;
                                let units = [first as u16, second as u16];
                                char::decode_utf16(units).next()?.ok()?
                            }
                        });
                    }
                    '\\' | '\'' | '"' | '/' => value.push(next),
                    // As in Python, any other one stays as it is.
                    _ => value.extend(['\\', next]),
                }
                continue;
            }
            if char == quote && text[at..].starts_with(mark) {
                let rest = &text[at + mark.len()..];
                let after = rest.trim_start().chars().next();
                if is_long || after.is_none_or(|char| ",)]}:".contains(char)) {
                    self.0 = rest;
                    return Some(value);
                }
            }
            value.push(char);
        }
        None
    }
}

fn hex(chars: &mut std::str::CharIndices, count: usize) -> Option<u32> {
    let mut value = 0;
    for _ in 0..count {
        value = value * 16 + chars.next()?.1.to_digit(16)?;
    }
    Some(value)
}

fn number_from(text: &str) -> Option<Value> {
    let plain = text.replace('_', "");
    let plain = plain.strip_prefix('+').unwrap_or(&plain);
    if let Ok(number) = serde_json::from_str(plain) {
        return Some(number);
    }
    // `1.` and `.5`
    let number: f64 = plain.parse().ok()?;
    serde_json::Number::from_f64(number).map(Value::Number)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn reads_calls() {
        let text = "[a(x='1', y=2), b.c(), d(z=[1.5, None, {'k': True}],)]";
        let found = read(text).unwrap();
        let names: Vec<_> = found.iter().map(|call| &*call.name).collect();
        assert_eq!(names, ["a", "b.c", "d"]);
        assert_eq!(found[0].arguments, r#"{"x":"1","y":2}"#);
        assert_eq!(found[1].arguments, "{}");
        assert_eq!(found[2].arguments, r#"{"z":[1.5,null,{"k":true}]}"#);
        let found = read("a(x=\"1\")\nb(y=null)\n").unwrap();
        assert_eq!(found.len(), 2);
        for wrong in ["", "[]", "hello", "a(1)", "a(x=1", "a(x=)", "a(x=1) then"] {
            assert!(read(wrong).is_none(), "{wrong}");
        }
    }

    #[test]
    fn reads_strings() {
        for (text, expected) in [
            (r#"'it\'s'"#, "it's"),
            ("'it's'", "it's"),
            ("'say \"hi\"'", "say \"hi\""),
            (r#""a\nb\\c\u00e9\ud83d\ude00\d""#, "a\nb\\cé😀\\d"),
            ("'''one 'two'\nthree'''", "one 'two'\nthree"),
            ("''", ""),
            ("'नमस्ते'", "नमस्ते"),
        ] {
            assert_eq!(value(text), Some(json!(expected)), "{text}");
        }
        for wrong in ["'", "'a", r"'\u12'", r"'\ud83d'", "é", "(", "{'a'}"] {
            assert_eq!(value(wrong), None, "{wrong}");
        }
        assert_eq!(value("-1e3"), Some(json!(-1000.0)));
        assert_eq!(value(".5"), Some(json!(0.5)));
        assert_eq!(value("1_000"), Some(json!(1000)));
    }
}
