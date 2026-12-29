//! Non-destructive EcoGame state upgrade primitives and sidecar migration ledger.
//!
//! This module provides pure, fail-closed helpers used by the region upgrade planner to compare
//! and patch saved `state_file_*.egb` payloads without disturbing player roads, zones, buildings,
//! or `EcoPathSet` bytes:
//!
//! - [`state_unit_summaries`], [`extract_raw_unit_records`], and [`state_next_uid`] inspect the
//!   unit table via the shared [`super::resize::walk_state_maps`] frame walker.
//! - [`append_unit_records`] appends missing raw unit records (re-numbering their slot words
//!   sequentially above `max_slots` and advancing header `next_uid`) while copying all existing
//!   maps, units, and the entire `EcoPathSet`/zones tail byte-for-byte.
//! - [`patch_deposit_maps`] replaces selected EcoMap records (such as the four resource deposit
//!   layers in [`DEPOSIT_MAP_IDS`]) with matching-side maps from a synthesized baseline and
//!   recomputes their checksums.
//! - [`RegionUpgradeLedger`] tracks the last synthesized revision applied to a saved region
//!   directory in [`REGION_UPGRADE_LEDGER_FILE`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::FormatError;
use crate::persist::{load_strict_toon, write_atomic};
use crate::toon::toon_to_string;

use super::resize::{StateUnitSummary, read_word, sum_width, walk_state_maps, write_sum};
use super::{CityStateError, MAX_RESIZED_STATE_BYTES};

/// Native EcoMap property IDs for city resource deposit layers (coal, ore, oil, water).
pub const DEPOSIT_MAP_IDS: [u32; 4] = [
    0xD779_C976, // coal
    0xD74A_F22B, // ore
    0x76D1_0FF2, // oil
    0x0F92_DC56, // water
];

/// Sidecar migration ledger filename stored inside `<region_dir>/`.
pub const REGION_UPGRADE_LEDGER_FILE: &str = "simoder-region-state.toon";

/// Current schema version of [`RegionUpgradeLedger`].
pub const REGION_UPGRADE_LEDGER_VERSION: u32 = 1;

/// One raw serialized unit record extracted from an EcoGame state's unit table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitRecordSlice {
    /// Serialized slot index inside the source unit table.
    pub slot: u32,
    /// Unit property id (for example `0x4109A3CD`).
    pub id: u32,
    /// Unique unit identifier inside the source state.
    pub uid: u32,
    /// Raw big-endian unit record bytes (starting with the 4-byte slot word).
    pub raw: Vec<u8>,
}

/// Output of [`append_unit_records`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdditiveUnitPatchResult {
    /// Re-validated decompressed state bytes containing the appended records.
    pub bytes: Vec<u8>,
    /// Number of unit records appended to the unit table.
    pub appended_count: usize,
    /// Resulting `next_uid` header word written into the state.
    pub new_next_uid: u32,
}

/// Output of [`patch_deposit_maps`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepositPatchResult {
    /// Re-validated decompressed state bytes with the selected maps replaced.
    pub bytes: Vec<u8>,
    /// Map property IDs that were overwritten from the baseline.
    pub replaced_map_ids: Vec<u32>,
}

/// Per-city state recorded inside [`RegionUpgradeLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionCityLedgerEntry {
    /// City site UID inside the saved region directory.
    pub site_uid: u32,
    /// City environment group ID.
    pub environment: u32,
    /// City EcoMap side length (e.g. `128`, `256`, `512`).
    pub eco_side: u32,
    /// Whether deposit masks were applied during the last upgrade or creation.
    pub deposit_masks_applied: bool,
}

/// Per-region sidecar migration ledger persisted as `<region_dir>/simoder-region-state.toon`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionUpgradeLedger {
    /// Schema version ([`REGION_UPGRADE_LEDGER_VERSION`]).
    pub version: u32,
    /// Owning mod identifier.
    pub mod_id: String,
    /// Region directory/template name within the mod.
    pub region_name: String,
    /// Monotonic synthesis revision written by the region synthesizer.
    pub synthesis_version: u32,
    /// Hex SHA-256 digest of the validated mod source tree.
    pub source_digest: String,
    /// Schema 4 contract identifier string.
    pub schema_contract: String,
    /// Unix timestamp in milliseconds of the last applied upgrade.
    pub updated_unix_ms: u64,
    /// Per-city records sorted by `site_uid`.
    pub cities: Vec<RegionCityLedgerEntry>,
}

/// Load `<region_dir>/simoder-region-state.toon` strictly, returning `None` when absent.
///
/// Rejects symlinks, Windows reparse points, and unknown fields.
///
/// # Errors
///
/// Returns [`FormatError`] on I/O, symlink/reparse, byte-limit, or TOON schema errors.
pub fn load_region_upgrade_ledger(region_dir: &Path) -> Result<Option<RegionUpgradeLedger>, FormatError> {
    load_strict_toon(&region_dir.join(REGION_UPGRADE_LEDGER_FILE))
}

/// Persist `<region_dir>/simoder-region-state.toon` atomically using TOON encoding.
///
/// # Errors
///
/// Returns [`FormatError`] if serialization or atomic file replacement fails.
pub fn save_region_upgrade_ledger(
    region_dir: &Path,
    ledger: &RegionUpgradeLedger,
) -> Result<(), FormatError> {
    let encoded = toon_to_string(ledger)?;
    write_atomic(&region_dir.join(REGION_UPGRADE_LEDGER_FILE), encoded.as_bytes())?;
    Ok(())
}

/// Read the header `next_uid` word from a validated decompressed EcoGame state.
///
/// # Errors
///
/// Returns [`CityStateError`] if the state framing, map table, or tail fails validation.
pub fn state_next_uid(state: &[u8]) -> Result<u32, CityStateError> {
    let walk = walk_state_maps(state)?;
    read_word(state, walk.next_uid_offset)
        .ok_or(CityStateError::TruncatedState { offset: walk.next_uid_offset })
}

/// List every unit record summary in a validated decompressed EcoGame state.
///
/// # Errors
///
/// Returns [`CityStateError`] if the state framing, map table, or tail fails validation.
pub fn state_unit_summaries(state: &[u8]) -> Result<Vec<StateUnitSummary>, CityStateError> {
    Ok(walk_state_maps(state)?.units)
}

/// Extract raw big-endian unit record slices from a validated decompressed EcoGame state.
///
/// # Errors
///
/// Returns [`CityStateError`] if the state framing, map table, or tail fails validation.
pub fn extract_raw_unit_records(state: &[u8]) -> Result<Vec<UnitRecordSlice>, CityStateError> {
    let walk = walk_state_maps(state)?;
    Ok(walk
        .units
        .into_iter()
        .map(|summary| UnitRecordSlice {
            slot: summary.slot,
            id: summary.id,
            uid: summary.uid,
            raw: state[summary.start..summary.end].to_vec(),
        })
        .collect())
}

/// Append raw serialized unit records to an existing EcoGame state's unit table.
///
/// Existing maps, unit records, and the entire `EcoPathSet`/zones tail are preserved byte-for-byte.
/// Each appended record's leading 4-byte `slot` word is rewritten to `max_slots + index` so it
/// never collides with occupied or freed slots, its `connections[]` slot list is remapped through
/// `existing_slot_remap` plus the newly assigned `(old_slot -> new_slot)` entries (dropping any
/// unmapped slot index instead of leaving a dangling foreign reference), and the header `next_uid`
/// word is raised to cover `min_next_uid` and every appended record's UID (`uid + 1`).
///
/// # Errors
///
/// Returns [`CityStateError`] if the input state fails validation, any appended record is shorter
/// than a unit header (12 bytes), the resulting state exceeds [`MAX_RESIZED_STATE_BYTES`], or the
/// output fails structural re-validation.
pub fn append_unit_records(
    target_state: &[u8],
    new_records: &[Vec<u8>],
    min_next_uid: Option<u32>,
) -> Result<AdditiveUnitPatchResult, CityStateError> {
    append_unit_records_with_remap(target_state, new_records, min_next_uid, &BTreeMap::new())
}

/// Variant of [`append_unit_records`] accepting an explicit `existing_slot_remap` mapping source
/// baseline slot indices to their matching occupied slot indices in `target_state`.
///
/// # Errors
///
/// Same as [`append_unit_records`].
pub fn append_unit_records_with_remap(
    target_state: &[u8],
    new_records: &[Vec<u8>],
    min_next_uid: Option<u32>,
    existing_slot_remap: &BTreeMap<u32, u32>,
) -> Result<AdditiveUnitPatchResult, CityStateError> {
    if target_state.len() > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: target_state.len(),
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }
    let walk = walk_state_maps(target_state)?;
    let current_next_uid = read_word(target_state, walk.next_uid_offset).ok_or(
        CityStateError::TruncatedState {
            offset: walk.next_uid_offset,
        },
    )?;
    if new_records.is_empty() {
        return Ok(AdditiveUnitPatchResult {
            bytes: target_state.to_vec(),
            appended_count: 0,
            new_next_uid: current_next_uid,
        });
    }

    // Build combined baseline-slot -> target-slot map covering both existing and appended units.
    let mut slot_remap = existing_slot_remap.clone();
    for (idx, record) in new_records.iter().enumerate() {
        if record.len() < 12 {
            return Err(CityStateError::TruncatedState {
                offset: walk.unit_table_end,
            });
        }
        let old_slot = read_word(record, 0).ok_or(CityStateError::TruncatedState {
            offset: walk.unit_table_end,
        })?;
        let new_slot = walk
            .unit_max_slots
            .checked_add(idx as u32)
            .ok_or(CityStateError::InvalidStateTable { offset: walk.maps_end })?;
        slot_remap.insert(old_slot, new_slot);
    }

    let mut remapped_records = Vec::with_capacity(new_records.len());
    for (idx, record) in new_records.iter().enumerate() {
        let new_slot = walk
            .unit_max_slots
            .checked_add(idx as u32)
            .ok_or(CityStateError::InvalidStateTable { offset: walk.maps_end })?;
        remapped_records.push(remap_unit_record_connections(record, new_slot, &slot_remap)?);
    }

    let appended_len = remapped_records
        .iter()
        .try_fold(0usize, |acc, rec| acc.checked_add(rec.len()))
        .ok_or(CityStateError::StateTooLarge {
            bytes: usize::MAX,
            limit: MAX_RESIZED_STATE_BYTES,
        })?;
    let out_len = target_state
        .len()
        .checked_add(appended_len)
        .ok_or(CityStateError::StateTooLarge {
            bytes: usize::MAX,
            limit: MAX_RESIZED_STATE_BYTES,
        })?;
    if out_len > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: out_len,
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }

    let extra_u32 = u32::try_from(remapped_records.len())
        .map_err(|_| CityStateError::InvalidStateTable { offset: walk.maps_end })?;
    let new_unit_count = walk
        .unit_count
        .checked_add(extra_u32)
        .ok_or(CityStateError::InvalidStateTable { offset: walk.maps_end })?;
    let new_max_slots = walk
        .unit_max_slots
        .checked_add(extra_u32)
        .ok_or(CityStateError::InvalidStateTable { offset: walk.maps_end })?;

    let mut new_next_uid = current_next_uid.max(min_next_uid.unwrap_or(0));
    let mut out = Vec::with_capacity(out_len);
    out.extend_from_slice(&target_state[..walk.unit_table_end]);
    for record in &remapped_records {
        let uid = read_word(record, 8).ok_or(CityStateError::TruncatedState {
            offset: walk.unit_table_end,
        })?;
        new_next_uid = new_next_uid.max(uid.saturating_add(1));
        out.extend_from_slice(record);
    }
    out.extend_from_slice(&target_state[walk.unit_table_end..]);

    // Patch unit-table header (`count`, `max_slots`) and header `next_uid`.
    out[walk.maps_end..walk.maps_end + 4].copy_from_slice(&new_unit_count.to_be_bytes());
    out[walk.maps_end + 4..walk.maps_end + 8].copy_from_slice(&new_max_slots.to_be_bytes());
    out[walk.next_uid_offset..walk.next_uid_offset + 4]
        .copy_from_slice(&new_next_uid.to_be_bytes());

    // Prove structural validity and untouched EcoPathSet tail.
    let check = walk_state_maps(&out)?;
    if check.unit_count != new_unit_count
        || check.unit_max_slots != new_max_slots
        || out[check.unit_table_end..] != target_state[walk.unit_table_end..]
    {
        return Err(CityStateError::ResizeVerification);
    }

    Ok(AdditiveUnitPatchResult {
        bytes: out,
        appended_count: remapped_records.len(),
        new_next_uid,
    })
}

/// Add connection slots to existing unit records: `additions` maps an occupied slot to the slots
/// appended at the end of its `connections[]`. Slots the unit already lists are skipped; every
/// other byte of the state is preserved.
///
/// # Errors
///
/// Returns [`CityStateError`] if the state exceeds [`MAX_RESIZED_STATE_BYTES`], if an owning or
/// target slot in `additions` does not exist in the unit table, or if the state or a changed
/// record fails validation.
pub fn append_unit_connections(
    state: &[u8],
    additions: &BTreeMap<u32, Vec<u32>>,
) -> Result<Vec<u8>, CityStateError> {
    if state.len() > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: state.len(),
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }
    if additions.is_empty() {
        return Ok(state.to_vec());
    }
    let walk = walk_state_maps(state)?;
    let occupied: BTreeSet<u32> = walk.units.iter().map(|unit| unit.slot).collect();
    for (&owner, slots) in additions {
        if !occupied.contains(&owner) || slots.iter().any(|slot| !occupied.contains(slot)) {
            return Err(CityStateError::InvalidStateTable {
                offset: walk.maps_end,
            });
        }
    }
    let mut out = Vec::with_capacity(state.len());
    let mut copied = 0usize;
    for unit in &walk.units {
        let Some(slots) = additions.get(&unit.slot) else {
            continue;
        };
        let record = &state[unit.start..unit.end];
        let (count_offset, end) = connection_list_span(record)?;
        let mut words = connected_slots(record)?;
        let original_len = words.len();
        for slot in slots {
            if !words.contains(slot) {
                words.push(*slot);
            }
        }
        let added_bytes = words.len().saturating_sub(original_len).checked_mul(4);
        let projected_len = added_bytes.and_then(|bytes| out.len().checked_add(bytes));
        if projected_len.is_none_or(|len| len > MAX_RESIZED_STATE_BYTES) {
            return Err(CityStateError::StateTooLarge {
                bytes: projected_len.unwrap_or(usize::MAX),
                limit: MAX_RESIZED_STATE_BYTES,
            });
        }
        let word_count = u32::try_from(words.len())
            .map_err(|_| CityStateError::InvalidStateTable {
                offset: unit.start + count_offset,
            })?;
        out.extend_from_slice(&state[copied..unit.start + count_offset]);
        out.extend_from_slice(&word_count.to_be_bytes());
        for word in words {
            out.extend_from_slice(&word.to_be_bytes());
        }
        copied = unit.start + end;
    }
    let remaining = state.len() - copied;
    let final_len = out.len().checked_add(remaining).ok_or(CityStateError::StateTooLarge {
        bytes: usize::MAX,
        limit: MAX_RESIZED_STATE_BYTES,
    })?;
    if final_len > MAX_RESIZED_STATE_BYTES {
        return Err(CityStateError::StateTooLarge {
            bytes: final_len,
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }
    out.extend_from_slice(&state[copied..]);
    let check = walk_state_maps(&out)?;
    if check.unit_count != walk.unit_count
        || out[check.unit_table_end..] != state[walk.unit_table_end..]
    {
        return Err(CityStateError::ResizeVerification);
    }
    Ok(out)
}

/// Slots listed in one raw unit record's `connections[]`.
///
/// # Errors
///
/// Returns [`CityStateError`] if the record is truncated or has trailing bytes.
pub fn connected_slots(record: &[u8]) -> Result<Vec<u32>, CityStateError> {
    let (count_offset, end) = connection_list_span(record)?;
    Ok((count_offset + 4..end)
        .step_by(4)
        .filter_map(|offset| read_word(record, offset))
        .collect())
}

/// Byte span `(count offset, end)` of the `connections[]` list in one raw unit record.
///
/// Requires `end == record.len()` so callers never drop or shift trailing bytes.
fn connection_list_span(record: &[u8]) -> Result<(usize, usize), CityStateError> {
    let truncated = |offset| CityStateError::TruncatedState { offset };
    if record.len() < 30 {
        return Err(truncated(0));
    }
    let flags = u16::from_be_bytes([record[28], record[29]]);
    let floats = usize::from(flags & 1 != 0)
        + usize::from(flags & 2 != 0) * 9
        + usize::from(flags & 4 != 0) * 3;
    let bins = 30usize
        .checked_add(floats * 4)
        .and_then(|value| value.checked_add(16))
        .ok_or_else(|| truncated(30))?;
    let bin_count = read_word(record, bins).ok_or_else(|| truncated(bins))? as usize;
    let count_offset = bin_count
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(bins + 4))
        .ok_or_else(|| truncated(bins))?;
    let count = read_word(record, count_offset).ok_or_else(|| truncated(count_offset))? as usize;
    let end = count
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(count_offset + 4))
        .ok_or_else(|| truncated(count_offset))?;
    if end != record.len() {
        return Err(CityStateError::InvalidStateTable {
            offset: count_offset,
        });
    }
    Ok((count_offset, end))
}

/// Rewrite one raw unit record's slot word and remap its trailing `connections[]` indices.
fn remap_unit_record_connections(
    record: &[u8],
    new_slot: u32,
    slot_remap: &BTreeMap<u32, u32>,
) -> Result<Vec<u8>, CityStateError> {
    let (conn_count_off, conn_end) = connection_list_span(record)?;
    let remapped_conns: Vec<u32> = (conn_count_off + 4..conn_end)
        .step_by(4)
        .filter_map(|offset| read_word(record, offset))
        .filter_map(|old_conn| slot_remap.get(&old_conn).copied())
        .collect();
    let remapped_count = u32::try_from(remapped_conns.len()).map_err(|_| {
        CityStateError::InvalidStateTable {
            offset: conn_count_off,
        }
    })?;

    let mut out = Vec::with_capacity(conn_count_off + 4 + remapped_conns.len() * 4);
    out.extend_from_slice(&new_slot.to_be_bytes());
    out.extend_from_slice(&record[4..conn_count_off]);
    out.extend_from_slice(&remapped_count.to_be_bytes());
    for conn in remapped_conns {
        out.extend_from_slice(&conn.to_be_bytes());
    }
    Ok(out)
}

/// Overwrite selected EcoMap records in `target_state` with matching-side maps from `baseline_state`.
///
/// Only the cell values and checksum words of maps whose IDs appear in `map_ids` (and exist in
/// both states) are modified. Fails closed if a selected map has a different square side between
/// `target_state` and `baseline_state`.
///
/// # Errors
///
/// Returns [`CityStateError`] when either state fails validation, when a matching map's side
/// differs, when a recomputed checksum overflows the target map version width, or when the patched
/// buffer fails structural re-validation.
pub fn patch_deposit_maps(
    target_state: &[u8],
    baseline_state: &[u8],
    map_ids: &[u32],
) -> Result<DepositPatchResult, CityStateError> {
    let target_walk = walk_state_maps(target_state)?;
    let baseline_walk = walk_state_maps(baseline_state)?;
    let baseline_by_id: BTreeMap<u32, _> = baseline_walk
        .maps
        .iter()
        .map(|record| (record.id, *record))
        .collect();

    let mut out = target_state.to_vec();
    let mut replaced_map_ids = Vec::new();
    let sum_bytes = sum_width(target_walk.map_version);

    for target_map in &target_walk.maps {
        if !map_ids.contains(&target_map.id) {
            continue;
        }
        let Some(base_map) = baseline_by_id.get(&target_map.id) else {
            continue;
        };
        if base_map.side != target_map.side {
            return Err(CityStateError::InvalidMapCellCount {
                count: base_map.side.saturating_mul(base_map.side),
            });
        }
        let byte_len = usize::try_from(u64::from(target_map.side) * u64::from(target_map.side) * 4)
            .map_err(|_| CityStateError::InvalidMapCellCount {
                count: target_map.side,
            })?;
        let src = &baseline_state[base_map.cells..base_map.cells + byte_len];
        let dst = &mut out[target_map.cells..target_map.cells + byte_len];
        if dst == src {
            continue;
        }
        dst.copy_from_slice(src);
        let mut encoded_sum = Vec::with_capacity(sum_bytes);
        write_sum(&mut encoded_sum, target_walk.map_version, target_map.id, base_map.sum)?;
        let sum_start = target_map.cells + byte_len;
        out[sum_start..sum_start + sum_bytes].copy_from_slice(&encoded_sum);
        replaced_map_ids.push(target_map.id);
    }

    if !replaced_map_ids.is_empty() {
        let check = walk_state_maps(&out)?;
        if check.maps.len() != target_walk.maps.len()
            || out[check.maps_end..] != target_state[target_walk.maps_end..]
        {
            return Err(CityStateError::ResizeVerification);
        }
    }

    Ok(DepositPatchResult {
        bytes: out,
        replaced_map_ids,
    })
}
