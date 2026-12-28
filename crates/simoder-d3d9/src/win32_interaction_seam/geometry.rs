#![forbid(unsafe_code)]

//! Screen-coordinate conversion and drag sampling for the v1 native interaction seam.
//!
//! The game's app-mode mouse handlers and screen-to-ray helper consume client-pixel coordinates
//! inside the game viewport. Admission carries normalized `0..=1` gesture coordinates, so the seam
//! maps them through the engine's own viewport rectangle (the `[camera + 0x2A4]` viewport
//! structure) before calling the handlers. Pure, bounded math lives here so it is unit-testable
//! without the game.

/// Largest accepted viewport right/bottom edge in client pixels.
///
/// The engine stores viewport bounds as 16-bit words; values above this are treated as an
/// uninitialised or corrupted viewport rather than a legitimate geometry.
const MAX_VIEWPORT_EDGE: u32 = 8192;

/// Maximum number of intermediate move/pick calls one drag may issue.
///
/// The wire admits up to 256 steps; the native seam bounds its owning-thread work to 64 move/pick
/// calls and refuses larger requests explicitly instead of silently truncating them.
pub(crate) const MAX_DRAG_SAMPLES: u16 = 64;

/// Pixel tolerance when comparing a position recorded by the engine with the requested coordinate.
const POSITION_TOLERANCE: f32 = 0.05;

/// One validated game viewport in client pixels.
///
/// Mirrors the four `u16` fields read from the viewport structure at `[camera + 0x2A4]`:
/// `+0x78` left, `+0x7C` top, `+0x80` width and `+0x84` height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewportRect {
    /// Left edge in client pixels.
    pub(crate) left: u16,
    /// Top edge in client pixels.
    pub(crate) top: u16,
    /// Viewport width in pixels.
    pub(crate) width: u16,
    /// Viewport height in pixels.
    pub(crate) height: u16,
}

impl ViewportRect {
    /// Validate raw viewport words, returning `None` for a zero or oversized geometry.
    pub(crate) fn new(left: u16, top: u16, width: u16, height: u16) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let right = u32::from(left).checked_add(u32::from(width))?;
        let bottom = u32::from(top).checked_add(u32::from(height))?;
        if right > MAX_VIEWPORT_EDGE || bottom > MAX_VIEWPORT_EDGE {
            return None;
        }
        Some(Self {
            left,
            top,
            width,
            height,
        })
    }

    /// Map one normalized `0..=1` point to client pixels inside this viewport.
    ///
    /// `(0, 0)` maps to the top-left corner and `(1, 1)` to the opposite viewport edge, matching the
    /// engine's normalized unprojection in `0x438230`. Returns `None` for non-finite or
    /// out-of-range input so a malformed gesture never reaches a native handler.
    pub(crate) fn normalized_to_pixels(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        let in_unit = |value: f64| value.is_finite() && (0.0..=1.0).contains(&value);
        if !in_unit(x) || !in_unit(y) {
            return None;
        }
        let px = f64::from(self.left) + x * f64::from(self.width);
        let py = f64::from(self.top) + y * f64::from(self.height);
        if !px.is_finite() || !py.is_finite() {
            return None;
        }
        Some((px as f32, py as f32))
    }
}

/// Whether an engine-recorded coordinate matches the coordinate the seam sent.
pub(crate) fn position_matches(actual: f32, expected: f32) -> bool {
    actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= POSITION_TOLERANCE
}

/// Sample `steps` points strictly between `start` and `end` along a straight normalized path.
///
/// A click passes `steps == 0` and receives an empty vector. Dragging admits `1..=64` steps; the
/// returned points use `t = (i + 1) / (steps + 1)` so the endpoints themselves are delivered by the
/// mouse-down and mouse-up handlers rather than duplicated move calls. Returns `None` for a step
/// count outside the seam's bound.
pub(crate) fn intermediate_samples(
    start: (f64, f64),
    end: (f64, f64),
    steps: u16,
) -> Option<Vec<(f64, f64)>> {
    if steps > MAX_DRAG_SAMPLES {
        return None;
    }
    if steps == 0 {
        return Some(Vec::new());
    }
    let denominator = f64::from(steps) + 1.0;
    let mut samples = Vec::with_capacity(usize::from(steps));
    for index in 1..=steps {
        let t = f64::from(index) / denominator;
        let x = start.0 + (end.0 - start.0) * t;
        let y = start.1 + (end.1 - start.1) * t;
        samples.push((x, y));
    }
    Some(samples)
}
