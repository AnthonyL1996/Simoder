#![forbid(unsafe_code)]

//! Read and surgically patch uniform plot scale on region-view `0x8C9C3F0F` anchor records.
//!
//! The native region view (`SC::cToolRegion::CreateRegionUnitBorderEffects`) builds every city's
//! plot border and pick box from the retail 2 km `PlayArea` transformed by the plot anchor's world
//! transform. Freshly synthesized region states carry the city's real footprint on the anchor's
//! uniform scale (`max(box_half_x, box_half_y) / 1024.0`, with `UNIT_FLAG_SCALE = 0x0001`).
//! Pre-fix saved `128`-side region site-0 states keep the retail `scale = 1.0` (`flags = 14`);
//! [`patch_region_plot_anchor_scales`] updates only those anchor scale fields while preserving
//! every other byte (maps, ticks, deposits, auxiliaries, connections, and EcoPathSet tail).

use std::collections::HashMap;

use super::resize::{
    MAX_RESIZED_STATE_BYTES, MAX_STATE_UNIT_SLOTS, MAX_STATE_UNITS, MAX_UNIT_BINS,
    UNIT_TABLE_VERSION, read_halfword, read_word, signed_words, walk_state_maps,
};
use super::CityStateError;

/// Shared-plot region-view anchor unit type id (`0x8C9C3F0F`).
pub const SHARED_PLOT_ANCHOR_ID: u32 = 0x8C9C_3F0F;

/// Serialized unit transform flag indicating that one big-endian `f32` scale field is present.
pub const UNIT_FLAG_SCALE: u16 = 0x0001;

/// Uniform region-view plot scale associated with one city plot anchor (`0x8C9C3F0F`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionPlotAnchorScale {
    /// City site UID carried by the anchor unit record.
    pub city_uid: u32,
    /// Target uniform scale relative to the retail 2 km plot (`4.0` for 8 km, `2.0` for 4 km).
    pub scale: f32,
}

/// Byte splice replacing a unit record's flags halfword and optional scale float.
struct AnchorScaleEdit {
    flags_offset: usize,
    old_flags: u16,
    new_flags: u16,
    new_scale: f32,
}

/// Collect the `(city_uid, scale)` of every `0x8C9C3F0F` plot anchor in a decompressed state.
///
/// Anchors without [`UNIT_FLAG_SCALE`] report `scale = 1.0`.
///
/// # Errors
///
/// Returns [`CityStateError`] when `state` exceeds [`MAX_RESIZED_STATE_BYTES`] or fails the
/// structural map/unit/path-set validation performed by `walk_state_maps`.
pub fn region_plot_anchor_scales(
    state: &[u8],
) -> Result<Vec<RegionPlotAnchorScale>, CityStateError> {
    let mut anchors = Vec::new();
    visit_unit_records(state, |unit_id, city_uid, _flags_offset, flags, scale| {
        if unit_id == SHARED_PLOT_ANCHOR_ID {
            anchors.push(RegionPlotAnchorScale { city_uid, scale });
            let _ = flags;
        }
    })?;
    Ok(anchors)
}

/// Update `0x8C9C3F0F` plot-anchor scales inside a decompressed regional site-0 state.
///
/// Only anchors whose `city_uid` appears in `targets`, whose target scale is finite and strictly
/// greater than `1.0 + 1e-4`, and whose current serialized scale differs by more than `1e-4` are
/// patched. Every other byte of the state (maps, header, non-anchor units, bins, connections, and
/// path-set tail) is preserved verbatim.
///
/// Returns `Ok(None)` when no anchor needs updating (zero allocations for the patched buffer).
///
/// # Errors
///
/// Returns [`CityStateError`] when `state` exceeds [`MAX_RESIZED_STATE_BYTES`], fails structural
/// validation before or after patching, or the patched state would exceed
/// [`MAX_RESIZED_STATE_BYTES`].
pub fn patch_region_plot_anchor_scales(
    state: &[u8],
    targets: &[RegionPlotAnchorScale],
) -> Result<Option<Vec<u8>>, CityStateError> {
    let mut desired = HashMap::with_capacity(targets.len());
    for target in targets {
        if target.scale.is_finite() && target.scale > 1.0 + 1e-4 {
            desired.insert(target.city_uid, target.scale);
        }
    }
    if desired.is_empty() {
        return Ok(None);
    }

    let mut edits = Vec::new();
    visit_unit_records(state, |unit_id, city_uid, flags_offset, flags, scale| {
        if unit_id != SHARED_PLOT_ANCHOR_ID {
            return;
        }
        let Some(&target_scale) = desired.get(&city_uid) else {
            return;
        };
        if (scale - target_scale).abs() <= 1e-4 && (flags & UNIT_FLAG_SCALE != 0) {
            return;
        }
        edits.push(AnchorScaleEdit {
            flags_offset,
            old_flags: flags,
            new_flags: flags | UNIT_FLAG_SCALE,
            new_scale: target_scale,
        });
    })?;

    if edits.is_empty() {
        return Ok(None);
    }

    let inserted_bytes = edits
        .iter()
        .filter(|edit| edit.old_flags & UNIT_FLAG_SCALE == 0)
        .count()
        .saturating_mul(4);
    let new_len = state
        .len()
        .checked_add(inserted_bytes)
        .ok_or(CityStateError::StateTooLarge {
            bytes: usize::MAX,
            limit: MAX_RESIZED_STATE_BYTES,
        })?;
    if new_len > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: new_len,
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }

    let mut out = Vec::with_capacity(new_len);
    let mut cursor = 0usize;
    for edit in edits {
        out.extend_from_slice(&state[cursor..edit.flags_offset]);
        out.extend_from_slice(&edit.new_flags.to_be_bytes());
        out.extend_from_slice(&edit.new_scale.to_be_bytes());
        cursor = if edit.old_flags & UNIT_FLAG_SCALE != 0 {
            // Replace existing halfword flags + f32 scale.
            edit.flags_offset + 6
        } else {
            // Insert f32 scale immediately after the flags halfword.
            edit.flags_offset + 2
        };
    }
    out.extend_from_slice(&state[cursor..]);

    // Fail closed: re-walk the patched state to prove framing, checksums, units and path set.
    walk_state_maps(&out)?;
    Ok(Some(out))
}

/// Validate `state` via `walk_state_maps` and invoke `visit` for every serialized unit record.
fn visit_unit_records(
    state: &[u8],
    mut visit: impl FnMut(u32, u32, usize, u16, f32),
) -> Result<(), CityStateError> {
    if state.len() > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: state.len(),
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }
    let walk = walk_state_maps(state)?;
    let mut cursor = walk.maps_end;
    let units =
        read_word(state, cursor).ok_or(CityStateError::TruncatedState { offset: cursor })?;
    let max_slots =
        read_word(state, cursor + 4).ok_or(CityStateError::TruncatedState { offset: cursor })?;
    let unit_version =
        read_word(state, cursor + 8).ok_or(CityStateError::TruncatedState { offset: cursor })?;
    if units > MAX_STATE_UNITS || max_slots > MAX_STATE_UNIT_SLOTS || units > max_slots {
        return Err(CityStateError::InvalidStateTable { offset: cursor });
    }
    if unit_version != UNIT_TABLE_VERSION {
        return Err(CityStateError::UnsupportedUnitTable {
            version: unit_version,
        });
    }
    cursor += 12;
    for _ in 0..units {
        let record = cursor;
        let unit_id = read_word(state, record + 4)
            .ok_or(CityStateError::TruncatedState { offset: record + 4 })?;
        let city_uid = read_word(state, record + 8)
            .ok_or(CityStateError::TruncatedState { offset: record + 8 })?;
        let flags_offset = record
            .checked_add(28)
            .ok_or(CityStateError::TruncatedState { offset: record })?;
        let flags = read_halfword(state, flags_offset).ok_or(CityStateError::TruncatedState {
            offset: flags_offset,
        })?;
        let scale = if flags & UNIT_FLAG_SCALE != 0 {
            let bits = read_word(state, flags_offset + 2).ok_or(CityStateError::TruncatedState {
                offset: flags_offset + 2,
            })?;
            f32::from_bits(bits)
        } else {
            1.0
        };
        visit(unit_id, city_uid, flags_offset, flags, scale);

        let floats = signed_words(flags & 1 != 0)
            + signed_words(flags & 2 != 0) * 9
            + signed_words(flags & 4 != 0) * 3;
        cursor = flags_offset
            .checked_add(2)
            .and_then(|c| c.checked_add(floats * 4))
            .and_then(|c| c.checked_add(16))
            .ok_or(CityStateError::TruncatedState {
                offset: flags_offset,
            })?;
        let bins =
            read_word(state, cursor).ok_or(CityStateError::TruncatedState { offset: cursor })?;
        if bins > MAX_UNIT_BINS {
            return Err(CityStateError::InvalidStateTable { offset: cursor });
        }
        cursor = cursor
            .checked_add(4)
            .and_then(|c| c.checked_add(usize::try_from(bins).ok()? * 8))
            .ok_or(CityStateError::TruncatedState { offset: cursor })?;
        let connected =
            read_word(state, cursor).ok_or(CityStateError::TruncatedState { offset: cursor })?;
        if connected > max_slots {
            return Err(CityStateError::InvalidStateTable { offset: cursor });
        }
        cursor = cursor
            .checked_add(4)
            .and_then(|c| c.checked_add(usize::try_from(connected).ok()? * 4))
            .ok_or(CityStateError::TruncatedState { offset: cursor })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_word(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn push_zeros(bytes: &mut Vec<u8>, words: usize) {
        for _ in 0..words {
            push_word(bytes, 0);
        }
    }

    /// Build a minimal `128`-side state containing two plot anchors and one non-anchor unit.
    fn state_with_anchors(anchor_a: (u32, Option<f32>), anchor_b: (u32, Option<f32>)) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_word(&mut bytes, 20); // version
        push_word(&mut bytes, 0x622B_9CD7); // game id
        push_word(&mut bytes, 0x1123_389E); // scripts v20
        push_word(&mut bytes, 0); // addons
        push_word(&mut bytes, 0xD6DF_3270); // environment
        for anchor in [1, 0xFD8D_1022, 0x0F57_16BC] {
            push_word(&mut bytes, anchor);
        }
        push_word(&mut bytes, 0); // ticks
        push_word(&mut bytes, 0); // next UID
        push_word(&mut bytes, 1); // map count
        push_word(&mut bytes, 4); // map version
        push_word(&mut bytes, 0xD779_C976);
        push_word(&mut bytes, 128 * 128);
        push_zeros(&mut bytes, 128 * 128);
        bytes.extend_from_slice(&0u64.to_be_bytes());

        // Unit table: 3 units (2 anchors + 1 controller).
        push_word(&mut bytes, 3);
        push_word(&mut bytes, 3);
        push_word(&mut bytes, UNIT_TABLE_VERSION);
        for (slot, (unit_id, uid, scale)) in [
            (SHARED_PLOT_ANCHOR_ID, anchor_a.0, anchor_a.1),
            (SHARED_PLOT_ANCHOR_ID, anchor_b.0, anchor_b.1),
            (0xE970_8DA6u32, 9999u32, None),
        ]
        .into_iter()
        .enumerate()
        {
            push_word(&mut bytes, slot as u32);
            push_word(&mut bytes, unit_id);
            push_word(&mut bytes, uid);
            push_word(&mut bytes, 0); // graphics group
            push_word(&mut bytes, 0); // graphics state
            push_word(&mut bytes, 0); // map x
            push_word(&mut bytes, 0); // map y
            let flags = if scale.is_some() { 0x0009u16 } else { 0x0008u16 };
            bytes.extend_from_slice(&flags.to_be_bytes());
            if let Some(s) = scale {
                bytes.extend_from_slice(&s.to_be_bytes());
            }
            push_zeros(&mut bytes, 4); // control16
            push_word(&mut bytes, 0); // bins
            push_word(&mut bytes, 0); // connections
        }
        // Empty EcoPathSet v6.
        push_word(&mut bytes, 6);
        push_zeros(&mut bytes, 11);
        bytes
    }

    #[test]
    fn inserts_and_updates_only_requested_plot_anchors() {
        let raw = state_with_anchors((16386, None), (16385, Some(1.5)));
        let targets = [
            RegionPlotAnchorScale {
                city_uid: 16386,
                scale: 4.0,
            },
            RegionPlotAnchorScale {
                city_uid: 16385,
                scale: 2.0,
            },
        ];

        let patched = patch_region_plot_anchor_scales(&raw, &targets)
            .expect("patch succeeds")
            .expect("anchors changed");
        assert_eq!(patched.len(), raw.len() + 4, "only anchor 16386 grew by 4 B");

        let scales = region_plot_anchor_scales(&patched).expect("read patched scales");
        assert_eq!(scales, targets);

        // Idempotent: second pass returns None (no write).
        assert_eq!(
            patch_region_plot_anchor_scales(&patched, &targets).expect("idempotent check"),
            None
        );
    }

    #[test]
    fn skips_unit_scale_one_targets_and_returns_none_when_already_matching() {
        let raw = state_with_anchors((16384, None), (16386, Some(4.0)));
        let targets = [
            RegionPlotAnchorScale {
                city_uid: 16384,
                scale: 1.0,
            },
            RegionPlotAnchorScale {
                city_uid: 16386,
                scale: 4.0,
            },
        ];
        assert_eq!(
            patch_region_plot_anchor_scales(&raw, &targets).expect("no-op check"),
            None
        );
    }
}
