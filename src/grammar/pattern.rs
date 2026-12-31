//! Characters and regular expressions

use regex_syntax::{
    ParserBuilder,
    hir::{Class, Hir, HirKind, Look},
    utf8::Utf8Sequences,
};

use super::{Id, Nodes};

/// How a text is written
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Quote {
    /// Between these marks, with a `\` before special characters
    Escaped(u8),
    /// As it is
    Raw,
}

impl Quote {
    /// Any character of a text, in all ways to write it
    pub fn any(self, nodes: &mut Nodes) -> Id {
        let plain = self.range(nodes, '\0', char::MAX, false);
        let Self::Escaped(quote) = self else {
            return plain;
        };
        let mut short = b"\\/bfnrt".to_vec();
        short.push(quote);
        let short: Vec<_> = short.into_iter().map(|byte| (byte, byte)).collect();
        let short = nodes.byte(&short);
        let u = nodes.text("u");
        let hex = [(b'0', b'9'), (b'a', b'f'), (b'A', b'F')];
        let digit = nodes.byte(&hex);
        let d = nodes.byte(&[(b'd', b'd'), (b'D', b'D')]);
        // Everything but the halves of a pair
        let not_d = nodes.byte(&[
            (b'0', b'9'),
            (b'a', b'c'),
            (b'A', b'C'),
            (b'e', b'f'),
            (b'E', b'F'),
        ]);
        let low = nodes.byte(&[(b'0', b'7')]);
        let one = nodes.sequence([u, not_d, digit, digit, digit]);
        let other = nodes.sequence([u, d, low, digit, digit]);
        let first = nodes.byte(&[(b'8', b'9'), (b'a', b'b'), (b'A', b'B')]);
        let second = nodes.byte(&[(b'c', b'f'), (b'C', b'F')]);
        let next = nodes.text("\\u");
        let pair = nodes.sequence([u, d, first, digit, digit, next, d, second, digit, digit]);
        let escape = nodes.text("\\");
        let code = nodes.choice([short, one, other, pair]);
        let escaped = nodes.sequence([escape, code]);
        nodes.choice([plain, escaped])
    }

    /// Any character of a text, each in only one way
    pub fn plain(self, nodes: &mut Nodes) -> Id {
        self.range(nodes, '\0', char::MAX, true)
    }

    /// These characters, each in one way
    fn range(self, nodes: &mut Nodes, first: char, last: char, with_escapes: bool) -> Id {
        let mut parts = Vec::new();
        let mut start = u32::from(first);
        if let Self::Escaped(quote) = self {
            // All that have to be escaped are here.
            for char in ('\0'..='\u{7f}').filter(|char| (first..=last).contains(char)) {
                if char >= ' ' && char != '\\' && char != char::from(quote) {
                    continue;
                }
                parts.extend(utf8(nodes, start, u32::from(char)));
                start = u32::from(char) + 1;
                if with_escapes {
                    parts.push(nodes.text(self.escaped(char)));
                }
            }
        }
        parts.extend(utf8(nodes, start, u32::from(last) + 1));
        nodes.choice(parts)
    }

    fn escaped(self, char: char) -> String {
        let Self::Escaped(quote) = self else {
            return char.into();
        };
        match char {
            '\n' => "\\n".into(),
            '\r' => "\\r".into(),
            '\t' => "\\t".into(),
            '\u{8}' => "\\b".into(),
            '\u{c}' => "\\f".into(),
            char if char == '\\' || char == char::from(quote) => format!("\\{char}"),
            char if char < ' ' => format!("\\u{:04x}", u32::from(char)),
            char => char.into(),
        }
    }

    /// Exactly this text
    pub fn text(self, nodes: &mut Nodes, text: &str) -> Id {
        let text: String = text.chars().map(|char| self.escaped(char)).collect();
        nodes.text(text)
    }
}

/// The characters from `start` up to, but without, `end`
fn utf8(nodes: &mut Nodes, start: u32, end: u32) -> Vec<Id> {
    let from = (start..end).find_map(char::from_u32);
    let to = (start..end).rev().find_map(char::from_u32);
    let Some((from, to)) = from.zip(to) else {
        return Vec::new();
    };
    let sequences = Utf8Sequences::new(from, to);
    sequences
        .map(|sequence| {
            let bytes = sequence.as_slice().iter();
            let bytes: Vec<_> = bytes
                .map(|range| nodes.byte(&[(range.start, range.end)]))
                .collect();
            nodes.sequence(bytes)
        })
        .collect()
}

/// Turns a regular expression into rules. Returns nothing if it has something that they
/// cannot say.
pub(super) fn pattern(nodes: &mut Nodes, pattern: &str, quote: Quote) -> Option<Id> {
    let hir = ParserBuilder::new()
        .build()
        .parse(&as_in_javascript(pattern))
        .ok()?;
    let size = size(&hir);
    (size < 50_000).then(|| Pattern { nodes, quote }.whole(&hir))?
}

/// About how many rules there will be
fn size(hir: &Hir) -> usize {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => 1,
        HirKind::Literal(literal) => literal.0.len(),
        HirKind::Class(Class::Unicode(class)) => 4 * class.ranges().len(),
        HirKind::Class(Class::Bytes(class)) => class.ranges().len(),
        HirKind::Repetition(repetition) => size(&repetition.sub),
        HirKind::Capture(capture) => size(&capture.sub),
        HirKind::Concat(parts) | HirKind::Alternation(parts) => parts.iter().map(size).sum(),
    }
}

/// In JSON schemas, `\d`, `\w` and `\b` are only about ASCII.
fn as_in_javascript(pattern: &str) -> String {
    let mut text = String::new();
    let mut chars = pattern.chars();
    while let Some(char) = chars.next() {
        if char != '\\' {
            text.push(char);
            continue;
        }
        match chars.next() {
            Some('d') => text += "[0-9]",
            Some('D') => text += "[^0-9]",
            Some('w') => text += "[0-9A-Za-z_]",
            Some('W') => text += "[^0-9A-Za-z_]",
            Some(next) => text.extend(['\\', next]),
            None => text.push('\\'),
        }
    }
    text
}

struct Pattern<'a> {
    nodes: &'a mut Nodes,
    quote: Quote,
}

impl Pattern<'_> {
    /// It can fit anywhere in the text, unless it says where.
    fn whole(&mut self, hir: &Hir) -> Option<Id> {
        let parts = match hir.kind() {
            HirKind::Alternation(parts) => {
                let parts: Option<Vec<_>> = parts.iter().map(|part| self.whole(part)).collect();
                return Some(self.nodes.choice(parts?));
            }
            HirKind::Capture(capture) => return self.whole(&capture.sub),
            HirKind::Concat(parts) => &parts[..],
            _ => std::slice::from_ref(hir),
        };
        let is =
            |hir: Option<&Hir>, look| hir.is_some_and(|hir| *hir.kind() == HirKind::Look(look));
        let starts = is(parts.first(), Look::Start);
        let parts = &parts[usize::from(starts)..];
        let ends = is(parts.last(), Look::End);
        let parts = &parts[..parts.len() - usize::from(ends)];
        let mut all = Vec::new();
        for (at, part) in parts.iter().enumerate() {
            // `a{1,9}` followed by any text is the same as `a`, and much less to keep in mind.
            let is_open = at == 0 && !starts || at + 1 == parts.len() && !ends;
            all.push(match part.kind() {
                HirKind::Repetition(repetition) if is_open => {
                    let part = self.part(&repetition.sub)?;
                    let count = repetition.min;
                    self.nodes.repeat(part, count, Some(count))
                }
                _ => self.part(part)?,
            });
        }
        let any = self.quote.any(self.nodes);
        if !starts {
            all.insert(0, self.nodes.repeat(any, 0, None));
        }
        if !ends {
            let rest = self.nodes.repeat(any, 0, None);
            self.nodes.ends.push(rest);
            all.push(rest);
        }
        Some(self.nodes.sequence(all))
    }

    fn part(&mut self, hir: &Hir) -> Option<Id> {
        Some(match hir.kind() {
            HirKind::Empty => self.nodes.empty(),
            HirKind::Literal(literal) => {
                let text = str::from_utf8(&literal.0).ok()?;
                self.quote.text(self.nodes, text)
            }
            HirKind::Class(Class::Unicode(class)) => {
                let ranges = class.ranges().iter();
                let ranges = ranges.map(|r| self.quote.range(self.nodes, r.start(), r.end(), true));
                let ranges: Vec<_> = ranges.collect();
                self.nodes.choice(ranges)
            }
            HirKind::Class(Class::Bytes(_)) | HirKind::Look(_) => return None,
            HirKind::Repetition(repetition) => {
                let part = self.part(&repetition.sub)?;
                self.nodes.repeat(part, repetition.min, repetition.max)
            }
            HirKind::Capture(capture) => self.part(&capture.sub)?,
            HirKind::Concat(parts) => {
                let parts: Option<Vec<_>> = parts.iter().map(|part| self.part(part)).collect();
                self.nodes.sequence(parts?)
            }
            HirKind::Alternation(parts) => {
                let parts: Option<Vec<_>> = parts.iter().map(|part| self.part(part)).collect();
                self.nodes.choice(parts?)
            }
        })
    }
}

/// The names of formats in JSON schemas that can be checked, as regular expressions
pub(super) fn format(name: &str) -> Option<String> {
    const YEAR: &str = "[0-9]{4}";
    const TIME: &str = r"([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])";
    const BYTE: &str = "(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])";
    const LABEL: &str = "[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?";
    const REST: &str = "[!#-;=?-Z_a-z~]";
    let leap = "([0-9]{2}(0[48]|[2468][048]|[13579][26])|([02468][048]|[13579][26])00)-02-29";
    let date = format!(
        "({YEAR}-((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])|(0[469]|11)-(0[1-9]|[12][0-9]|30)\
         |02-(0[1-9]|1[0-9]|2[0-8]))|{leap})"
    );
    Some(match name {
        "date" => format!("^{date}$"),
        "time" => format!("^{TIME}$"),
        "date-time" => format!("^{date}T{TIME}$"),
        "duration" => "^P([0-9]+W|([0-9]+Y([0-9]+M([0-9]+D)?)?|[0-9]+M([0-9]+D)?|[0-9]+D)\
                       (T([0-9]+H([0-9]+M([0-9]+S)?)?|[0-9]+M([0-9]+S)?|[0-9]+S))?\
                       |T([0-9]+H([0-9]+M([0-9]+S)?)?|[0-9]+M([0-9]+S)?|[0-9]+S))$"
            .into(),
        "email" => format!(r"^[a-zA-Z0-9_%+-]+(\.[a-zA-Z0-9_%+-]+)*@({LABEL}\.)+[a-zA-Z]{{2,63}}$"),
        "hostname" => format!(r"^{LABEL}(\.{LABEL})*$"),
        "ipv4" => format!(r"^{BYTE}(\.{BYTE}){{3}}$"),
        "ipv6" => {
            let word = "[0-9a-fA-F]{1,4}";
            // `::` stands for at least one group of zeros.
            let short = (0..=7).map(|before| {
                let start = match before {
                    0 => String::new(),
                    before => format!("{word}(:{word}){{{}}}", before - 1),
                };
                match 7 - before {
                    0 => format!("{start}::"),
                    after => format!("{start}::({word}(:{word}){{0,{}}})?", after - 1),
                }
            });
            let short: Vec<_> = short.collect();
            format!("^({word}(:{word}){{7}}|{})$", short.join("|"))
        }
        "uuid" => {
            "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$".into()
        }
        "uri" => format!("^[a-zA-Z][a-zA-Z0-9+.-]*:({REST}|%[0-9a-fA-F]{{2}})+$"),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        super::state::{DEAD, Machine},
        *,
    };

    fn fits(pattern_text: &str, quote: Quote, texts: &[&str]) -> Vec<bool> {
        let mut nodes = Nodes::default();
        let root = pattern(&mut nodes, pattern_text, quote).unwrap();
        let mut machine = Machine::new(nodes, root);
        let fits = |text: &&str| {
            let state = machine.follow(machine.start(), text.as_bytes());
            state != DEAD && machine.can_end(state)
        };
        texts.iter().map(fits).collect()
    }

    #[test]
    fn patterns_fit_like_regular_expressions() {
        let texts = [
            "", "a", "ab", "b", "abc", "aab", "é", "aé", "北京", "x1", "1", "a1b2", "A", "_",
            "a b", "foo", "bar", "foobar", "xfoo",
        ];
        for text in [
            "a",
            "^a",
            "a$",
            "^a$",
            "^a*b?$",
            "^(foo|bar)$",
            "^foo$|b",
            "é",
            "^.$",
            "^[^a]+$",
            r"\d",
            r"^\w+$",
            r"^\W",
            "^[a-z]{2,3}$",
            "",
            "^$",
            r"^\p{Han}+$",
            "(ab)+",
        ] {
            let regex = as_in_javascript(text);
            let regex = fancy(&regex);
            let expected: Vec<_> = texts.iter().map(|text| regex.is_match(text)).collect();
            assert_eq!(fits(text, Quote::Raw, &texts), expected, "{text}");
            assert_eq!(fits(text, Quote::Escaped(b'"'), &texts), expected, "{text}");
        }
        assert_eq!(
            fits(
                "^\\n\"\\\\$",
                Quote::Escaped(b'"'),
                &[r#"\n\"\\"#, "\n\"\\"]
            ),
            [true, false]
        );
        let mut nodes = Nodes::default();
        for wrong in ["(?=a)b", "a(", r"\bfoo\b", "a^b"] {
            assert!(pattern(&mut nodes, wrong, Quote::Raw).is_none(), "{wrong}");
        }
    }

    fn fancy(pattern: &str) -> regex::Regex {
        regex::Regex::new(pattern).unwrap()
    }

    #[test]
    fn formats_are_checked() {
        for (name, right, wrong) in [
            (
                "date",
                &["2024-02-29", "2000-02-29", "2025-12-31"][..],
                &[
                    "2025-02-29",
                    "1900-02-29",
                    "2025-04-31",
                    "2025-13-01",
                    "25-01-01",
                ][..],
            ),
            (
                "time",
                &["23:59:59Z", "00:00:00.123+01:00"],
                &["24:00:00Z", "12:00:00", "12:00Z"],
            ),
            (
                "date-time",
                &["2025-01-31T10:00:00Z"],
                &["2025-01-31", "2025-01-31 10:00:00Z"],
            ),
            (
                "duration",
                &["P1D", "PT5M", "P1Y2M", "P2W", "P1DT1H"],
                &["P", "1D", "PT", "P1H"],
            ),
            (
                "email",
                &["a.b+c@example.co.uk"],
                &["a@b", "a b@example.com", "@example.com", "a..b@example.com"],
            ),
            (
                "ipv4",
                &["0.0.0.0", "255.10.1.99"],
                &["256.1.1.1", "1.1.1", "01.1.1.1"],
            ),
            (
                "ipv6",
                &[
                    "::",
                    "::1",
                    "1::",
                    "fe80::1:2",
                    "1:2:3:4:5:6:7:8",
                    "1:2:3:4:5:6:7::",
                ],
                &["1:2:3:4:5:6:7", "1::2::3", ":1", "1:2:3:4:5:6:7:8:9"],
            ),
            (
                "uuid",
                &["123e4567-e89b-12d3-a456-426614174000"],
                &["123e4567e89b12d3a456426614174000"],
            ),
            (
                "uri",
                &["https://example.com/a?b=c#d", "mailto:a@b"],
                &["example.com", "http://a b", "x:<"],
            ),
            (
                "hostname",
                &["a", "example.com", "a-b.c"],
                &["-a", "a.", ""],
            ),
        ] {
            let text = format(name).unwrap();
            assert!(
                fits(&text, Quote::Raw, right).iter().all(|fits| *fits),
                "{name}"
            );
            assert!(
                !fits(&text, Quote::Raw, wrong).iter().any(|fits| *fits),
                "{name}"
            );
        }
    }
}
