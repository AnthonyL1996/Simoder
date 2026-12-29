#![forbid(unsafe_code)]

//! Numbers that follow from a map's text id (`region.toml` `mapId`), so that every PC gives the
//! cities of that map the same ones.
//!
//! A value is the first eight bytes (big-endian) of the SHA-256 of
//! `simoder-map-id-v1/<mapId>/<item>`, modulo the size of its range, plus the start of the range.
//! `<item>` is `region`, `city/<name>` or `great-work/<index>`. When two items of one map get the
//! same uid, the later one takes the next; cities by name come first, then the Great Works.
//! Changing any of this renumbers every map with an id.

use simoder_core::{Digest, Sha256};

use super::*;

/// Lowest region slot that follows from a map id. Maps without one count up from 15.
pub const MAP_ID_REGION_SLOT_BASE: u32 = 16_384;

/// Lowest city or Great Work uid that follows from a map id. Maps without one count up from 1026.
pub const MAP_ID_UID_BASE: u32 = 100_000;

/// A city's environment is this value plus its uid, which stays below `0x0010_0000`.
pub const MAP_ID_ENVIRONMENT_BASE: u32 = 0x5350_0000;

/// Start of the city part of a Great Work's uid pin (`"<region>/great-work.<index>"`).
pub(in crate::schema4) const GREAT_WORK_PIN_PREFIX: &str = "great-work.";

/// Uid-pin key of the Great Work at `index`.
pub(super) fn great_work_key(region: &str, index: usize) -> String {
    format!("{region}/{GREAT_WORK_PIN_PREFIX}{index}")
}

/// Numbers that follow from the id of one map.
pub(super) struct MapIdNumbers {
    pub(super) region_slot: u32,
    /// City uids by uid-pin key.
    pub(super) city_uids: BTreeMap<String, u32>,
    pub(super) great_work_uids: Vec<u32>,
}

impl MapIdNumbers {
    /// Numbers of `request`, or `None` when the map has no id or this PC numbered it before without
    /// one; such a map keeps its numbers.
    pub(super) fn of(request: &RegionAllocationRequest, state: &AllocationState) -> Option<Self> {
        let map_id = request.map_id.as_deref()?;
        let hash = |item: &str, base: u32, end: u32| {
            let digest = Sha256::digest(format!("simoder-map-id-v1/{map_id}/{item}").as_bytes());
            let head = digest.iter().take(8);
            let value = head.fold(0u64, |value, &byte| value << 8 | u64::from(byte));
            base + (value % u64::from(end - base)) as u32
        };
        let mut used = Vec::new();
        let mut uid = |item: String| {
            let mut uid = hash(&item, MAP_ID_UID_BASE, REGION_VIEW_BOX_UID_LIMIT);
            while used.contains(&uid) {
                uid += 1;
                if uid == REGION_VIEW_BOX_UID_LIMIT {
                    uid = MAP_ID_UID_BASE;
                }
            }
            used.push(uid);
            uid
        };
        let mut names: Vec<&str> = request.cities.iter().map(|city| &*city.city).collect();
        names.sort_unstable();
        let city_uids: BTreeMap<String, u32> = names
            .into_iter()
            .map(|name| {
                let key = format!("{}/{name}", request.region);
                (key, uid(format!("city/{name}")))
            })
            .collect();
        let great_work_uids = (0..request.great_work_count)
            .map(|index| uid(format!("great-work/{index}")))
            .collect();
        let region_slot = hash(
            "region",
            MAP_ID_REGION_SLOT_BASE,
            MAX_CUSTOM_REGION_SLOT + 1,
        );
        let keeps = |pinned: Option<&u32>, value: u32| pinned.is_none_or(|&pin| pin == value);
        let same = keeps(state.region_slots.get(&request.region), region_slot)
            && city_uids
                .iter()
                .all(|(key, &uid)| keeps(state.city_uids.get(key), uid));
        same.then_some(Self {
            region_slot,
            city_uids,
            great_work_uids,
        })
    }
}

/// Refusal of a map with an id when a number it still needs belongs to another map.
pub(super) fn map_id_conflict(
    claimant: &Claimant,
    map_id: &str,
    space: AllocationSpace,
    value: u32,
    state: &AllocationState,
) -> Box<AllocationConflict> {
    let pins = match space {
        AllocationSpace::RegionSlot => &state.region_slots,
        AllocationSpace::Environment => &state.environments,
        AllocationSpace::BoxSlot => &state.box_slots,
        AllocationSpace::CityUid => &state.city_uids,
    };
    let holder = pins
        .iter()
        .find(|&(_, &pinned)| pinned == value)
        .map_or("another new map", |(key, _)| key);
    Box::new(AllocationConflict {
        kind: ConflictKind::MapId {
            map_id: map_id.to_owned(),
            space,
            value,
        },
        winner: None,
        loser: claimant.clone(),
        resolution: format!(
            "'{}' was not loaded: its id '{map_id}' gives {space} {value}, which '{holder}' \
             already has on this PC. Nothing was changed. Two maps can't share an id, and in \
             rare cases two different ids give the same number; the maker of a map that isn't \
             released yet can choose another id",
            claimant.region
        ),
    })
}
