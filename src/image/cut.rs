//! Cuts pictures into the pieces that a model reads.

use std::sync::Arc;

use tokenizer::Tokenizer;

use super::{
    Image,
    resize::{Filter, resize},
};
use crate::{Error, Result};

/// How a model wants its pictures.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cut {
    /// The pixels on each side of a patch
    pub patch: usize,
    /// The patches on each side of a group. Each group takes the place of one token.
    pub group: usize,
    pub fit: Fit,
    pub filter: Filter,
    /// Whether positions count the rows and columns of a picture. Otherwise, they count its
    /// tokens one by one.
    pub is_spatial: bool,
    /// Whether all parts of a picture see each other in the decoder, also those that come later
    pub sees_ahead: bool,
}

/// How large pictures can be. All but the last one keep their shape, as far as whole groups
/// allow it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fit {
    /// Between two numbers of pixels
    Pixels { least: usize, most: usize },
    /// No side is longer than this.
    Side(usize),
    /// As large as possible, with at most this many groups
    Groups(usize),
    /// Always a square of this size, which changes the shape of most pictures
    Square(usize),
}

impl Cut {
    /// The width and height that a picture gets.
    fn size(&self, width: usize, height: usize) -> Result<[usize; 2]> {
        let step = self.patch * self.group;
        let sides = [width, height];
        let area = (width * height) as f64;
        let long = || {
            let message = format!("the picture is too long: {width} x {height} pixels");
            Error::Image(message)
        };
        match self.fit {
            Fit::Square(side) => Ok([side; 2]),
            Fit::Pixels { least, most } => {
                if width.max(height) > 200 * width.min(height) {
                    return Err(long());
                }
                let steps = sides.map(|side| (side as f64 / step as f64).round_ties_even());
                let size = steps.map(|steps| steps as usize * step);
                if size[0] * size[1] > most {
                    let scale = (area / most as f64).sqrt();
                    let fit = |side: usize| (side as f64 / scale / step as f64).floor() as usize;
                    return Ok(sides.map(|side| fit(side).max(1) * step));
                }
                if size[0] * size[1] < least {
                    let scale = (least as f64 / area).sqrt();
                    let fit = |side: usize| (side as f64 * scale / step as f64).ceil() as usize;
                    return Ok(sides.map(|side| fit(side) * step));
                }
                Ok(size)
            }
            Fit::Side(most) => {
                let scale = (width.max(height) as f64 / most as f64).max(1.0);
                let fit = |side: usize| (side as f64 / scale).floor() as usize;
                if sides.map(fit).contains(&0) {
                    return Err(long());
                }
                Ok(sides.map(|side| fit(side).next_multiple_of(step)))
            }
            Fit::Groups(most) => {
                let scale = ((most * step * step) as f64 / area).sqrt();
                let fit = |side: usize| (side as f64 * scale / step as f64).floor() as usize;
                Ok(match sides.map(fit) {
                    [0, 0] => return Err(long()),
                    [0, _] => [1, (height / width).min(most)],
                    [_, 0] => [(width / height).min(most), 1],
                    steps => steps,
                }
                .map(|steps| steps * step))
            }
        }
    }

    /// Resizes a picture and cuts it into patches.
    pub fn cut(&self, image: &Image) -> Result<Patches> {
        let from = [image.width, image.height];
        let size @ [width, height] = self.size(image.width, image.height)?;
        let pixels = resize(&image.pixels, from, size, self.filter);
        let Self { patch, group, .. } = *self;
        let mut patches = Patches {
            pixels: Vec::with_capacity(pixels.len()),
            group,
            rows: height / patch,
            columns: width / patch,
        };
        for [row, column] in patches.places() {
            for color in 0..3 {
                for y in row * patch..(row + 1) * patch {
                    let start = (y * width + column * patch) * 3 + color;
                    let line = pixels[start..].iter().step_by(3).take(patch);
                    patches.pixels.extend(line);
                }
            }
        }
        Ok(patches)
    }

    /// How many groups the largest picture has.
    pub fn most_groups(&self) -> usize {
        let step = self.patch * self.group;
        match self.fit {
            Fit::Pixels { most, .. } => most / (step * step),
            Fit::Side(most) | Fit::Square(most) => most.div_ceil(step).pow(2),
            Fit::Groups(most) => most,
        }
    }

    /// An empty picture with about this many groups.
    pub fn empty(&self, groups: usize) -> Patches {
        let side = groups.isqrt().max(1) * self.group;
        Patches {
            pixels: vec![0; (side * self.patch).pow(2) * 3],
            group: self.group,
            rows: side,
            columns: side,
        }
    }
}

/// A picture in pieces. Those of a group come one after the other.
#[derive(Debug)]
pub(crate) struct Patches {
    /// All red values of a patch, then green and blue
    pub pixels: Vec<u8>,
    pub group: usize,
    /// In patches
    pub rows: usize,
    pub columns: usize,
}

impl Patches {
    pub fn count(&self) -> usize {
        self.rows * self.columns
    }

    /// How many tokens stand for the picture
    pub fn groups(&self) -> usize {
        self.count() / (self.group * self.group)
    }

    /// The row and the column of each patch.
    pub fn places(&self) -> impl Iterator<Item = [usize; 2]> + use<> {
        let (group, columns) = (self.group, self.columns / self.group);
        (0..self.rows / group * columns).flat_map(move |index| {
            let (row, column) = (index / columns * group, index % columns * group);
            (0..group * group).map(move |at| [row + at / group, column + at % group])
        })
    }
}

/// The names of the tokens around and inside of a picture.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MarkNames {
    /// A mark in the template, and the text that takes its place. That one has `group`.
    pub text: Option<(&'static str, &'static str)>,
    /// What templates write for a picture, and what each group gets
    pub group: &'static str,
    /// Before the first group, if the template does not write it
    pub start: Option<&'static str>,
    /// Between two rows
    pub line: Option<&'static str>,
    pub end: Option<&'static str>,
}

/// The same as numbers
#[derive(Debug, Clone, Copy)]
pub(crate) struct Marks {
    pub(super) text: Option<(&'static str, &'static str)>,
    pub(super) group: u32,
    pub(super) start: Option<u32>,
    pub(super) line: Option<u32>,
    pub(super) end: Option<u32>,
}

impl Marks {
    /// Nothing if the tokenizer does not have them.
    pub fn find(names: &MarkNames, tokenizer: &Tokenizer) -> Option<Self> {
        let find = |name: &str| {
            let id = tokenizer.token_to_id(name)?;
            tokenizer.is_control(id).then_some(id)
        };
        let find_all = |name: Option<&str>| match name {
            Some(name) => find(name).map(Some),
            None => Some(None),
        };
        Some(Self {
            text: names.text,
            group: find(names.group)?,
            start: find_all(names.start)?,
            line: find_all(names.line)?,
            end: find_all(names.end)?,
        })
    }

    /// What the template wrote, with other texts for pictures if the model needs them.
    pub fn in_text(&self, prompt: String) -> String {
        match self.text {
            Some((mark, text)) => prompt.replace(mark, text),
            None => prompt,
        }
    }

    /// Replaces the one mark that a template writes for each picture by all of its tokens.
    pub fn place(
        &self,
        prompt: &[u32],
        cut: &Cut,
        pictures: Vec<Patches>,
    ) -> Result<(Vec<u32>, Vec<Placed>)> {
        let count = prompt.iter().filter(|&&token| token == self.group).count();
        if count != pictures.len() {
            let message = format!(
                "the messages have {} pictures, but {count} of them are in the prompt",
                pictures.len()
            );
            return Err(Error::Template(message));
        }
        let (mut tokens, mut placed) = (Vec::new(), Vec::new());
        let mut pictures = pictures.into_iter();
        for &token in prompt {
            if token != self.group {
                tokens.push(token);
                continue;
            }
            let Some(patches) = pictures.next() else {
                break; // They were counted above.
            };
            tokens.extend(self.start);
            let picture = Placed {
                start: tokens.len(),
                rows: patches.rows / patches.group,
                columns: patches.columns / patches.group,
                gap: self.line.iter().len(),
                is_spatial: cut.is_spatial,
                sees_ahead: cut.sees_ahead,
                patches: Arc::new(patches),
            };
            for row in 0..picture.rows {
                if row > 0 {
                    tokens.extend(self.line);
                }
                tokens.resize(tokens.len() + picture.columns, self.group);
            }
            tokens.extend(self.end);
            placed.push(picture);
        }
        Ok((tokens, placed))
    }
}

/// A picture in a prompt.
#[derive(Debug, Clone)]
pub(crate) struct Placed {
    /// The place of its first group in the prompt
    pub start: usize,
    /// In groups
    pub rows: usize,
    pub columns: usize,
    /// How many tokens are between two rows
    gap: usize,
    pub is_spatial: bool,
    pub sees_ahead: bool,
    pub patches: Arc<Patches>,
}

impl Placed {
    /// A made-up picture in one row, whose parts see each other.
    #[cfg(test)]
    pub fn sees_ahead(start: usize, columns: usize) -> Self {
        let patches = Patches {
            pixels: vec![0; 3 * columns],
            group: 1,
            rows: 1,
            columns,
        };
        Self {
            start,
            rows: 1,
            columns,
            gap: 0,
            is_spatial: false,
            sees_ahead: true,
            patches: Arc::new(patches),
        }
    }

    /// How many groups it has
    pub fn count(&self) -> usize {
        self.rows * self.columns
    }

    /// The place after its last group
    pub fn end(&self) -> usize {
        self.start + self.count() + (self.rows - 1) * self.gap
    }

    /// The row and the column of the group at this place in the prompt.
    pub fn group(&self, place: usize) -> Option<[usize; 2]> {
        let at = place.checked_sub(self.start)?;
        let width = self.columns + self.gap;
        let (row, column) = (at / width, at % width);
        (row < self.rows && column < self.columns).then_some([row, column])
    }
}

/// The position of a token in time, and in the rows and columns of a picture. Text has the
/// same number three times.
pub(crate) fn position(pictures: &[Placed], place: usize) -> [usize; 3] {
    let mut saved = 0;
    for picture in pictures.iter().filter(|picture| picture.is_spatial) {
        if place < picture.start {
            break;
        }
        if place < picture.end() {
            let first = picture.start - saved;
            let [row, column] = picture.group(place).unwrap_or_default();
            return [first, first + row, first + column];
        }
        // The text goes on after the longest side.
        saved += picture.count() - picture.rows.max(picture.columns);
    }
    [place - saved; 3]
}
