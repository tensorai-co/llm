//! Pictures: opening them, and getting them ready for a model.

mod cut;
mod resize;
#[cfg(test)]
mod tests;

use std::{fmt, fs, io::Cursor, path::Path, sync::Arc};

use image::{DynamicImage, ImageDecoder, ImageReader, Limits};

pub(crate) use self::cut::{Cut, Fit, MarkNames, Marks, Patches, Placed, position};
pub(crate) use self::resize::Filter;
use crate::{Error, Result};

/// The largest file, in bytes
const MOST_BYTES: usize = 50_000_000;
/// The most pixels. A small file can unpack into gigabytes.
const MOST_PIXELS: u64 = 100_000_000;

/// A picture for a [`Message`](crate::Message).
///
/// ```no_run
/// use llm::{Image, Message, Model};
///
/// # fn main() -> llm::Result<()> {
/// let model = Model::open("qwen3.5:4b")?;
/// let photo = Image::open("cat.jpg")?;
/// let reply = model.chat(Message::user("What is this?").image(photo)).wait()?;
/// # Ok(())
/// # }
/// ```
///
/// Clones share the same memory.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    /// Red, green and blue of each pixel, one row after the other
    pixels: Arc<Vec<u8>>,
}

impl Image {
    /// Opens a JPEG, PNG, WebP or GIF file. Only the first picture of an animation counts.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let error = |source| Error::Io {
            path: path.to_owned(),
            source,
        };
        let size = fs::metadata(path).map_err(error)?.len();
        check_bytes(usize::try_from(size).unwrap_or(usize::MAX))?;
        Self::from_bytes(&fs::read(path).map_err(error)?)
    }

    /// The same for the contents of a file. Large ones with more than 50 MB or 100 million
    /// pixels are an error.
    ///
    /// Whatever is transparent becomes white.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        check_bytes(bytes.len())?;
        let wrong = |error: image::ImageError| match error {
            image::ImageError::Unsupported(_) => Error::Image(ONLY.into()),
            error => Error::Image(format!("cannot open the picture: {error}")),
        };
        let mut reader = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|error| wrong(error.into()))?;
        if reader.format().is_none() {
            return Err(Error::Image(ONLY.into()));
        }
        let mut limits = Limits::default();
        limits.max_alloc = Some(MOST_PIXELS * 8);
        reader.limits(limits);
        let mut decoder = reader.into_decoder().map_err(wrong)?;
        let (width, height) = decoder.dimensions();
        if u64::from(width) * u64::from(height) > MOST_PIXELS {
            return Err(Error::Image(format!(
                "the picture has {width} x {height} pixels, but 100 million are the limit"
            )));
        }
        // Cameras write down how they were held.
        let orientation = decoder.orientation().map_err(wrong)?;
        let mut picture = DynamicImage::from_decoder(decoder).map_err(wrong)?;
        picture.apply_orientation(orientation);
        Self::from_rgb(
            picture.width() as usize,
            picture.height() as usize,
            on_white(picture),
        )
    }

    /// A picture from red, green and blue of each pixel, one row after the other.
    pub fn from_rgb(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let count = width.checked_mul(height).and_then(|it| it.checked_mul(3));
        if pixels.is_empty() || count != Some(pixels.len()) {
            return Err(Error::Image(format!(
                "{width} x {height} pixels do not have {} bytes",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels: Arc::new(pixels),
        })
    }

    /// In pixels
    pub fn width(&self) -> usize {
        self.width
    }

    /// In pixels
    pub fn height(&self) -> usize {
        self.height
    }
}

const ONLY: &str = "the picture is not a JPEG, PNG, WebP or GIF file";

fn check_bytes(size: usize) -> Result<()> {
    if size <= MOST_BYTES {
        return Ok(());
    }
    let size = size / 1_000_000;
    let message = format!("the picture has {size} MB, but 50 MB are the limit");
    Err(Error::Image(message))
}

/// Red, green and blue in front of a white wall
fn on_white(picture: DynamicImage) -> Vec<u8> {
    if !picture.color().has_alpha() {
        return picture.into_rgb8().into_raw();
    }
    let picture = picture.into_rgba8();
    let on_white = |&[red, green, blue, alpha]: &[u8; 4]| {
        let alpha = u32::from(alpha);
        let mix = |value: u8| ((u32::from(value) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
        [red, green, blue].map(mix)
    };
    let pixels = picture.as_raw().as_chunks::<4>().0;
    pixels.iter().flat_map(on_white).collect()
}

/// The pixels are too many to show.
impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { width, height, .. } = self;
        write!(f, "Image({width} x {height})")
    }
}
