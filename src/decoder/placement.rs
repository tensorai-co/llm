//! Which layer is on which device.

use std::ops::Range;

/// A device that nobody knows the memory of, such as the CPU, has enough for everything.
pub(crate) const PLENTY: usize = 1 << 50;

/// Gives each layer the number of a device. The layers stay in order, so that one step goes from
/// each device to the next only once.
///
/// `sizes` are the bytes of the layers, and `free` those that each device has for layers and for
/// the cache. All devices need the same number of cache pages, so this looks for the way that
/// leaves the most room for each layer. Layers in `together` get the same device. Returns `None`
/// if there is not enough memory.
pub(crate) fn place(
    sizes: &[usize],
    together: Option<&Range<usize>>,
    free: &[usize],
) -> Option<Vec<usize>> {
    let (mut least, mut most) = (0, free.iter().copied().max()?);
    let mut best = fill(sizes, together, free, 0)?;
    while least < most {
        let room = most - (most - least) / 2;
        match fill(sizes, together, free, room) {
            Some(places) => (best, least) = (places, room),
            None => most = room - 1,
        }
    }
    Some(best)
}

/// Fills one device after the other, where each layer needs `room` bytes more.
fn fill(
    sizes: &[usize],
    together: Option<&Range<usize>>,
    free: &[usize],
    room: usize,
) -> Option<Vec<usize>> {
    let mut places = Vec::with_capacity(sizes.len());
    let (mut device, mut left) = (0, *free.first()?);
    while places.len() < sizes.len() {
        let first = places.len();
        let end = match together {
            Some(group) if group.contains(&first) => group.end.min(sizes.len()),
            _ => first + 1,
        };
        let needs = |size: &usize| size.saturating_add(room);
        let needed = sizes[first..end].iter().map(needs);
        let needed = needed.fold(0, usize::saturating_add);
        while needed > left {
            device += 1;
            left = *free.get(device)?;
        }
        left -= needed;
        places.resize(end, device);
    }
    Some(places)
}

/// Layers next to each other that are on the same device
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Run {
    pub device: usize,
    pub layers: Range<usize>,
}

pub(super) fn runs(places: &[usize]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (index, &device) in places.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if run.device == device => run.layers.end = index + 1,
            _ => runs.push(Run {
                device,
                layers: index..index + 1,
            }),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_get_equal_parts() {
        let place = |count, free: &[usize]| place(&vec![10; count], None, free);
        assert_eq!(place(4, &[1000, 1000]).unwrap(), [0, 0, 1, 1]);
        assert_eq!(place(2, &[PLENTY, PLENTY]).unwrap(), [0, 1]);
        assert_eq!(place(3, &[1000, 1000, 1000]).unwrap(), [0, 1, 2]);
        assert_eq!(place(1, &[1000, 1000]).unwrap(), [0]);
        assert_eq!(place(0, &[1000, 1000]).unwrap(), [0; 0]);
        // One that is twice as large has twice as many.
        assert_eq!(place(6, &[2000, 1000]).unwrap(), [0, 0, 0, 0, 1, 1]);
        // The first one is nearly full.
        assert_eq!(place(4, &[5, 1000]).unwrap(), [1; 4]);
        assert_eq!(place(4, &[20, 19]), None);
        assert_eq!(place(4, &[20, 20]).unwrap(), [0, 0, 1, 1]);
    }

    #[test]
    fn layers_that_share_something_stay_together() {
        let group = 2..6;
        let places = place(&[10; 7], Some(&group), &[1000, 1000]).unwrap();
        assert!(places[2..6].iter().all(|&device| device == places[2]));
        assert!(places.is_sorted());
        // There is no place for all four.
        assert_eq!(place(&[10; 7], Some(&group), &[39, 39]), None);
    }

    #[test]
    fn finds_runs() {
        let run = |device, layers| Run { device, layers };
        assert_eq!(
            runs(&[0, 0, 1, 0]),
            [run(0, 0..2), run(1, 2..3), run(0, 3..4)]
        );
    }
}
