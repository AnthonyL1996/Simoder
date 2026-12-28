#![forbid(unsafe_code)]

//! Bounded pixel sampling and wire encoding for a renderer-owned frame.

use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::json;

use crate::game_operation_state::{CaptureLedger, OperationScope};

/// Bound the three-channel PNG and its base64 wrapper to the host ABI response size.
const WIRE_EDGE_WIDTH: u32 = 1280;
const WIRE_EDGE_HEIGHT: u32 = 720;
const MAX_PNG_BYTES: usize = 3_000_000;
/// Longest age at which the last fresh frame may be served as an explicitly stale fallback while
/// the game window is minimized (`5 minutes`). Older frames report `no_frame` instead.
pub(crate) const MAX_STALE_FRAME_AGE: Duration = Duration::from_secs(300);

/// A sampled RGB image, with both its wire extent and corresponding back-buffer extent.
pub(crate) struct RendererFrame {
    native_width: u32,
    native_height: u32,
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

impl RendererFrame {
    /// Sample the full back buffer without upscaling or distorting its aspect ratio.
    ///
    /// Pixel lookups receive bounded source coordinates. Large buffers are reduced before
    /// allocating a wire-sized RGB image.
    pub(crate) fn sample(
        native_width: u32,
        native_height: u32,
        mut pixel: impl FnMut(u32, u32) -> [u8; 3],
    ) -> Option<Self> {
        if native_width == 0 || native_height == 0 {
            return None;
        }
        let reduction = (f64::from(native_width) / f64::from(WIRE_EDGE_WIDTH))
            .max(f64::from(native_height) / f64::from(WIRE_EDGE_HEIGHT))
            .max(1.0);
        let width = ((f64::from(native_width) / reduction) as u32).max(1);
        let height = ((f64::from(native_height) / reduction) as u32).max(1);
        let mut rgb = Vec::new();
        rgb.try_reserve_exact((width * height * 3) as usize).ok()?;
        for y in 0..height {
            let source_y = sample_coordinate(y, height, native_height);
            for x in 0..width {
                let source_x = sample_coordinate(x, width, native_width);
                rgb.extend(pixel(source_x, source_y));
            }
        }
        Some(Self {
            native_width,
            native_height,
            width,
            height,
            rgb,
        })
    }

    /// Encode the image on the requesting thread after releasing the native surface.
    ///
    /// The returned metadata marks the frame `fresh: true`; a stale fallback uses
    /// [`Self::reply_stale`] instead and never claims freshness.
    pub(crate) fn reply(&self, id: u64, captured_at_unix_ms: u64) -> Option<String> {
        let png_bytes = self.encode_png()?;
        Some(
            json!({
                "ok": true,
                "result": {
                    "metadata": {
                        "captureId": format!("{id:016x}"),
                        "capturedAtUnixMs": captured_at_unix_ms,
                        "fresh": true,
                        "width": self.width,
                        "height": self.height,
                        "frameWidth": self.native_width,
                        "frameHeight": self.native_height,
                        "source": "d3d9_back_buffer"
                    },
                    "pngBase64": base64::engine::general_purpose::STANDARD.encode(png_bytes)
                }
            })
            .to_string(),
        )
    }

    /// Encode the last fresh image as an explicitly stale fallback for a minimized game window.
    ///
    /// `captured_at_unix_ms` is the original capture time, `age_ms` is how old that capture is now,
    /// and the new renderer identifier is not in the capture-receipt ledger: a stale image can
    /// never satisfy `capture-status` or bind a gesture. The metadata always carries
    /// `fresh: false`, `stale: true` and `staleReason: "minimized"`.
    pub(crate) fn reply_stale(
        &self,
        id: u64,
        captured_at_unix_ms: u64,
        age_ms: u64,
    ) -> Option<String> {
        let png_bytes = self.encode_png()?;
        Some(
            json!({
                "ok": true,
                "result": {
                    "metadata": {
                        "captureId": format!("{id:016x}"),
                        "capturedAtUnixMs": captured_at_unix_ms,
                        "ageMs": age_ms,
                        "fresh": false,
                        "stale": true,
                        "staleReason": "minimized",
                        "width": self.width,
                        "height": self.height,
                        "frameWidth": self.native_width,
                        "frameHeight": self.native_height,
                        "source": "d3d9_back_buffer"
                    },
                    "pngBase64": base64::engine::general_purpose::STANDARD.encode(png_bytes)
                }
            })
            .to_string(),
        )
    }

    /// Encode the sampled RGB buffer as a bounded PNG.
    fn encode_png(&self) -> Option<Vec<u8>> {
        let mut png_bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut png_bytes, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fastest);
        let mut writer = encoder.write_header().ok()?;
        writer.write_image_data(&self.rgb).ok()?;
        writer.finish().ok()?;
        (png_bytes.len() <= MAX_PNG_BYTES).then_some(png_bytes)
    }
}

/// Whether the last fresh frame may be served as a stale fallback for a minimized window.
///
/// The frame must belong to the same window binding and be no older than
/// [`MAX_STALE_FRAME_AGE`]. The geometry revision may differ because minimizing changes the
/// client rect; the frame reports its own dimensions and `fresh: false`.
pub(crate) fn stale_frame_allowed(now: Instant, presented_at: Instant, same_window: bool) -> bool {
    same_window && now.saturating_duration_since(presented_at) <= MAX_STALE_FRAME_AGE
}

/// Record a capture receipt only when the capture presented a fresh frame.
///
/// Explicitly stale captures (`!fresh`) are rejected unconditionally so a minimized fallback can
/// never enter the receipt ledger regardless of caller checks.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn issue_capture_receipt_if_fresh<Context: PartialEq>(
    ledger: &mut CaptureLedger<Context>,
    fresh: bool,
    id: u64,
    scope: OperationScope,
    context: Context,
    presented_at: Instant,
) {
    if !fresh {
        return;
    }
    ledger.issue(id, scope, context, presented_at);
}

/// Use the center of each destination pixel in the unscaled buffer.
fn sample_coordinate(position: u32, output_extent: u32, source_extent: u32) -> u32 {
    (((2 * u64::from(position) + 1) * u64::from(source_extent)) / (2 * u64::from(output_extent)))
        as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_reply_keeps_identity_dimensions_and_pixel_channels() {
        let frame = RendererFrame::sample(
            2,
            1,
            |x, _| if x == 0 { [12, 34, 56] } else { [78, 90, 123] },
        )
        .unwrap();
        let body: serde_json::Value = serde_json::from_str(&frame.reply(41, 12).unwrap()).unwrap();
        let result = &body["result"];
        assert_eq!(result["metadata"]["captureId"], "0000000000000029");
        assert_eq!(result["metadata"]["width"], 2);
        assert_eq!(result["metadata"]["fresh"], true);
        let png = base64::engine::general_purpose::STANDARD
            .decode(result["pngBase64"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
            .read_info()
            .unwrap();
        let mut decoded = [0; 6];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, [12, 34, 56, 78, 90, 123]);
    }

    #[test]
    fn samples_inside_wide_and_tall_buffers() {
        let wide = RendererFrame::sample(7680, 1440, |x, y| {
            assert!(x < 7680 && y < 1440);
            [0; 3]
        })
        .unwrap();
        assert_eq!((wide.width, wide.height), (1280, 240));
        let tall = RendererFrame::sample(1080, 2160, |x, y| {
            assert!(x < 1080 && y < 2160);
            [0; 3]
        })
        .unwrap();
        assert_eq!((tall.width, tall.height), (360, 720));
        assert!(RendererFrame::sample(0, 1, |_, _| unreachable!()).is_none());
    }

    #[test]
    fn stale_reply_is_marked_stale_with_the_original_capture_time() {
        let frame =
            RendererFrame::sample(2, 1, |x, _| if x == 0 { [1, 2, 3] } else { [4, 5, 6] }).unwrap();
        let body: serde_json::Value =
            serde_json::from_str(&frame.reply_stale(7, 12, 4500).unwrap()).unwrap();
        let metadata = &body["result"]["metadata"];
        assert_eq!(metadata["captureId"], "0000000000000007");
        assert_eq!(metadata["capturedAtUnixMs"], 12);
        assert_eq!(metadata["ageMs"], 4500);
        assert_eq!(metadata["fresh"], false);
        assert_eq!(metadata["stale"], true);
        assert_eq!(metadata["staleReason"], "minimized");
        assert_eq!(metadata["source"], "d3d9_back_buffer");
        let png = base64::engine::general_purpose::STANDARD
            .decode(body["result"]["pngBase64"].as_str().unwrap())
            .unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
            .read_info()
            .unwrap();
        let mut decoded = [0; 6];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn stale_fallback_is_bounded_by_window_binding_and_age() {
        let now = Instant::now();
        assert!(stale_frame_allowed(now, now, true));
        assert!(stale_frame_allowed(now, now - MAX_STALE_FRAME_AGE, true));
        assert!(!stale_frame_allowed(
            now,
            now - MAX_STALE_FRAME_AGE - Duration::from_millis(1),
            true
        ));
        assert!(!stale_frame_allowed(now, now, false));
    }

    #[test]
    fn stale_capture_never_enters_receipt_ledger() {
        let mut ledger = CaptureLedger::new();
        let scope = OperationScope {
            owner: simoder_mods::SdHandle {
                slot: 1,
                generation: 1,
            },
            session: 7,
        };
        let now = Instant::now();
        issue_capture_receipt_if_fresh(&mut ledger, false, 11, scope, 42u32, now);
        assert!(
            !ledger.contains(11, scope, &42u32, now),
            "stale captures must never enter the receipt ledger"
        );
        issue_capture_receipt_if_fresh(&mut ledger, true, 12, scope, 42u32, now);
        assert!(
            ledger.contains(12, scope, &42u32, now),
            "fresh captures must enter the receipt ledger"
        );
    }
}
