//! Numbers between two limits, digit by digit

use super::{Id, Nodes};

const DIGIT: (u8, u8) = (b'0', b'9');

/// One end of a range
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Limit {
    is_negative: bool,
    whole: u128,
    /// The digits after the point, without zeros at the end
    fraction: String,
    /// The number itself does not count.
    is_open: bool,
}

impl Limit {
    pub fn new(number: &serde_json::Number, is_open: bool) -> Option<Self> {
        let text = match number.as_f64() {
            // Rust writes these without an exponent.
            Some(value) if number.is_f64() => value.to_string(),
            _ => number.to_string(),
        };
        let (is_negative, digits) = match text.strip_prefix('-') {
            Some(digits) => (true, digits),
            None => (false, &*text),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        let whole = whole.parse().ok().filter(|whole| *whole < 10u128.pow(36))?;
        let fraction = fraction.trim_end_matches('0').to_owned();
        Some(Self {
            is_negative: is_negative && (whole > 0 || !fraction.is_empty()),
            whole,
            fraction,
            is_open,
        })
    }

    /// 0, which counts
    fn zero() -> Self {
        Self {
            is_negative: false,
            whole: 0,
            fraction: String::new(),
            is_open: false,
        }
    }

    fn is_zero(&self) -> bool {
        self.whole == 0 && self.fraction.is_empty()
    }

    fn negated(&self) -> Self {
        Self {
            is_negative: !self.is_negative && !self.is_zero(),
            ..self.clone()
        }
    }

    /// Whether this is more than another one.
    fn is_above(&self, other: &Self) -> bool {
        let size = |limit: &Self| (limit.whole, limit.fraction.clone());
        match (self.is_negative, other.is_negative) {
            (false, true) => true,
            (true, false) => false,
            (false, false) => size(self) > size(other),
            (true, true) => size(self) < size(other),
        }
    }

    /// The limit that excludes more, if both are the least.
    pub fn larger(self, other: Self) -> Self {
        let is_same = !self.is_above(&other) && !other.is_above(&self);
        if other.is_above(&self) || is_same && other.is_open {
            other
        } else {
            self
        }
    }

    /// The limit that excludes more, if both are the most.
    pub fn smaller(self, other: Self) -> Self {
        let is_same = !self.is_above(&other) && !other.is_above(&self);
        if self.is_above(&other) || is_same && other.is_open {
            other
        } else {
            self
        }
    }
}

/// Any number, or any whole number
pub(super) fn any(nodes: &mut Nodes, is_whole: bool) -> Id {
    let minus = nodes.text("-");
    let minus = nodes.optional(minus);
    let whole = from(nodes, 0);
    if is_whole {
        return nodes.sequence([minus, whole]);
    }
    let fraction = fraction(nodes);
    let e = nodes.byte(&[(b'e', b'e'), (b'E', b'E')]);
    let sign = nodes.byte(&[(b'+', b'+'), (b'-', b'-')]);
    let sign = nodes.optional(sign);
    // More would be too large for most programs.
    let digits = digits(nodes, 1, Some(2));
    let exponent = nodes.sequence([e, sign, digits]);
    let exponent = nodes.optional(exponent);
    nodes.sequence([minus, whole, fraction, exponent])
}

/// All numbers between two limits
pub(super) fn between(
    nodes: &mut Nodes,
    is_whole: bool,
    least: Option<&Limit>,
    most: Option<&Limit>,
) -> Id {
    if least.is_none() && most.is_none() {
        return any(nodes, is_whole);
    }
    let mut parts = Vec::new();
    // From 0 up
    if most.is_none_or(|most| !most.is_negative) {
        let least = least.filter(|least| !least.is_negative);
        let least = least.cloned().unwrap_or_else(Limit::zero);
        parts.push(positive(nodes, is_whole, &least, most));
    }
    // Below 0, the other way around
    if least.is_none_or(|least| least.is_negative) {
        let above = most.filter(|most| most.is_negative || most.is_zero());
        let above = above.map_or_else(Limit::zero, Limit::negated);
        let below = least.map(Limit::negated);
        let minus = nodes.text("-");
        let size = positive(nodes, is_whole, &above, below.as_ref());
        parts.push(nodes.sequence([minus, size]));
    }
    nodes.choice(parts)
}

fn positive(nodes: &mut Nodes, is_whole: bool, least: &Limit, most: Option<&Limit>) -> Id {
    if is_whole {
        let first = least.whole + u128::from(least.is_open || !least.fraction.is_empty());
        let Some(most) = most else {
            return from(nodes, first);
        };
        let last = match most.whole {
            whole if !most.is_open || !most.fraction.is_empty() => whole,
            0 => return nodes.never(),
            whole => whole - 1,
        };
        return range(nodes, first, last);
    }
    let first = nodes.text(least.whole.to_string());
    let from_first = at_least(nodes, &least.fraction, least.is_open);
    let Some(most) = most else {
        let first = nodes.sequence([first, from_first]);
        let more = from(nodes, least.whole + 1);
        let any = fraction(nodes);
        let more = nodes.sequence([more, any]);
        return nodes.choice([first, more]);
    };
    if least.whole > most.whole {
        return nodes.never();
    }
    let to_last = at_most(nodes, &most.fraction, most.is_open);
    if least.whole == most.whole {
        let fraction = nodes.both(from_first, to_last);
        return nodes.sequence([first, fraction]);
    }
    let first = nodes.sequence([first, from_first]);
    let last = nodes.text(most.whole.to_string());
    let last = nodes.sequence([last, to_last]);
    let mut parts = vec![first, last];
    if most.whole - least.whole > 1 {
        let whole = range(nodes, least.whole + 1, most.whole - 1);
        let any = fraction(nodes);
        parts.push(nodes.sequence([whole, any]));
    }
    nodes.choice(parts)
}

fn digits(nodes: &mut Nodes, least: u32, most: Option<u32>) -> Id {
    let digit = nodes.byte(&[DIGIT]);
    nodes.repeat(digit, least, most)
}

/// Nothing, or a point and digits
fn fraction(nodes: &mut Nodes) -> Id {
    let point = nodes.text(".");
    let digits = digits(nodes, 1, None);
    let fraction = nodes.sequence([point, digits]);
    nodes.optional(fraction)
}

/// Fractions that are not below these digits
fn at_least(nodes: &mut Nodes, limit: &str, is_open: bool) -> Id {
    if limit.is_empty() && !is_open {
        return fraction(nodes);
    }
    let any = digits(nodes, 0, None);
    let mut parts = Vec::new();
    for (at, digit) in limit.bytes().enumerate().filter(|(_, digit)| *digit < b'9') {
        let same = nodes.text(&limit[..at]);
        let above = nodes.byte(&[(digit + 1, b'9')]);
        parts.push(nodes.sequence([same, above, any]));
    }
    let same = nodes.text(limit);
    parts.push(if is_open {
        let above = nodes.byte(&[(b'1', b'9')]);
        nodes.sequence([same, any, above, any])
    } else {
        nodes.sequence([same, any])
    });
    let point = nodes.text(".");
    let parts = nodes.choice(parts);
    nodes.sequence([point, parts])
}

/// Fractions that are not above these digits
fn at_most(nodes: &mut Nodes, limit: &str, is_open: bool) -> Id {
    let zero = nodes.text("0");
    let zeros = nodes.repeat(zero, 0, None);
    if limit.is_empty() {
        if is_open {
            return nodes.never();
        }
        let point = nodes.text(".0");
        let fraction = nodes.sequence([point, zeros]);
        return nodes.optional(fraction);
    }
    let any = digits(nodes, 0, None);
    let mut parts = Vec::new();
    for (at, digit) in limit.bytes().enumerate() {
        let same = nodes.text(&limit[..at]);
        if digit > b'0' {
            let below = nodes.byte(&[(b'0', digit - 1)]);
            parts.push(nodes.sequence([same, below, any]));
        }
        // Fewer digits are less.
        if at > 0 {
            parts.push(same);
        }
    }
    if !is_open {
        let same = nodes.text(limit);
        parts.push(nodes.sequence([same, zeros]));
    }
    let point = nodes.text(".");
    let parts = nodes.choice(parts);
    let fraction = nodes.sequence([point, parts]);
    nodes.optional(fraction)
}

/// All whole numbers from this one up
fn from(nodes: &mut Nodes, first: u128) -> Id {
    let count = first.to_string().len() as u32;
    let same = range(nodes, first, 10u128.pow(count) - 1);
    let start = nodes.byte(&[(b'1', b'9')]);
    let rest = digits(nodes, count, None);
    let longer = nodes.sequence([start, rest]);
    nodes.choice([same, longer])
}

fn range(nodes: &mut Nodes, first: u128, last: u128) -> Id {
    let mut parts = Vec::new();
    let mut start = first;
    // One part for each number of digits
    while start <= last {
        let count = start.to_string().len() as u32;
        let end = last.min(10u128.pow(count) - 1);
        let (from, to) = (start.to_string(), end.to_string());
        parts.push(same_length(nodes, from.as_bytes(), to.as_bytes()));
        start = end + 1;
    }
    nodes.choice(parts)
}

fn same_length(nodes: &mut Nodes, first: &[u8], last: &[u8]) -> Id {
    let ([low, first @ ..], [high, last @ ..]) = (first, last) else {
        return nodes.empty();
    };
    let count = first.len() as u32;
    let is_all = first.iter().all(|&digit| digit == b'0') && last.iter().all(|&d| d == b'9');
    if is_all {
        let start = nodes.byte(&[(*low, *high)]);
        let rest = digits(nodes, count, Some(count));
        return nodes.sequence([start, rest]);
    }
    if low == high {
        let start = nodes.byte(&[(*low, *low)]);
        let rest = same_length(nodes, first, last);
        return nodes.sequence([start, rest]);
    }
    let (nines, zeros) = (vec![b'9'; first.len()], vec![b'0'; first.len()]);
    let start = nodes.byte(&[(*low, *low)]);
    let rest = same_length(nodes, first, &nines);
    let mut parts = vec![nodes.sequence([start, rest])];
    if high - low > 1 {
        let start = nodes.byte(&[(low + 1, high - 1)]);
        let rest = digits(nodes, count, Some(count));
        parts.push(nodes.sequence([start, rest]));
    }
    let start = nodes.byte(&[(*high, *high)]);
    let rest = same_length(nodes, &zeros, last);
    parts.push(nodes.sequence([start, rest]));
    nodes.choice(parts)
}

#[cfg(test)]
mod tests {
    use super::{
        super::state::{DEAD, Machine},
        *,
    };

    fn check(is_whole: bool, least: Option<(f64, bool)>, most: Option<(f64, bool)>, text: &str) {
        let limit = |limit: Option<(f64, bool)>| {
            limit.map(|(number, is_open)| {
                let number = serde_json::Number::from_f64(number).unwrap();
                Limit::new(&number, is_open).unwrap()
            })
        };
        let mut nodes = Nodes::default();
        let (first, last) = (limit(least), limit(most));
        let root = between(&mut nodes, is_whole, first.as_ref(), last.as_ref());
        let mut machine = Machine::new(nodes, root);
        let state = machine.follow(machine.start(), text.as_bytes());
        let number: f64 = text.parse().unwrap();
        let fits = least
            .is_none_or(|(least, is_open)| number > least || number == least && !is_open)
            && most.is_none_or(|(most, is_open)| number < most || number == most && !is_open)
            && (!is_whole || !text.contains('.'));
        let found = state != DEAD && machine.can_end(state);
        assert_eq!(
            found, fits,
            "{text} in {least:?} to {most:?}, whole: {is_whole}"
        );
    }

    #[test]
    fn numbers_stay_in_their_range() {
        let limits = [
            -120.0, -99.5, -10.0, -1.25, -1.0, -0.5, 0.0, 0.05, 0.5, 0.75, 1.0, 1.5, 9.0, 10.0,
            99.0, 100.0, 1234.0,
        ];
        let numbers = [
            "-1000", "-121", "-120", "-120.0", "-119.99", "-100", "-99.5", "-99", "-11", "-10",
            "-9.99", "-1.250", "-1.26", "-1.2", "-1", "-0.51", "-0.5", "-0.4", "0", "0.0", "0.04",
            "0.05", "0.050", "0.051", "0.1", "0.5", "0.49", "0.7", "0.75", "0.8", "0.9", "1",
            "1.0", "1.01", "1.5", "1.51", "2", "8", "9", "9.0", "9.1", "10", "11", "99", "100",
            "101", "999", "1000", "1233.9", "1234", "1235", "20000",
        ];
        for text in numbers {
            for is_whole in [true, false] {
                for (at, &least) in limits.iter().enumerate() {
                    for is_open in [true, false] {
                        let least = Some((least, is_open));
                        check(is_whole, least, None, text);
                        check(is_whole, None, least, text);
                        for &most in &limits[at..] {
                            check(is_whole, least, Some((most, false)), text);
                            check(is_whole, least, Some((most, true)), text);
                        }
                    }
                }
            }
        }
    }
}
