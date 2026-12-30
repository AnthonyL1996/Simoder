//! Integration tests for non-destructive EcoGame state upgrade primitives and migration ledger.

use simoder_formats::region_city_state::{
    CityStateError, DEPOSIT_MAP_IDS, MAX_RESIZED_STATE_BYTES, REGION_UPGRADE_LEDGER_FILE,
    REGION_UPGRADE_LEDGER_VERSION, RegionCityLedgerEntry, RegionUpgradeLedger,
    append_unit_connections, append_unit_records, append_unit_records_with_remap, connected_slots,
    extract_raw_unit_records, load_region_upgrade_ledger, patch_deposit_maps,
    save_region_upgrade_ledger, state_map_sides, state_next_uid, state_unit_summaries,
};
use tempfile::tempdir;

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn encode_unit(slot: u32, id: u32, uid: u32, bins: &[(u32, i32)]) -> Vec<u8> {
    let mut rec = Vec::new();
    push_u32(&mut rec, slot);
    push_u32(&mut rec, id);
    push_u32(&mut rec, uid);
    push_u32(&mut rec, 0); // graphics_group
    push_u32(&mut rec, 0); // graphics_state
    rec.extend_from_slice(&0.5f32.to_be_bytes());
    rec.extend_from_slice(&0.5f32.to_be_bytes());
    push_u16(&mut rec, 0x0008); // reserved8 only, 0 transform floats
    for _ in 0..4 {
        push_u32(&mut rec, 0); // control16
    }
    push_u32(&mut rec, bins.len() as u32);
    for &(k, v) in bins {
        push_u32(&mut rec, k);
        rec.extend_from_slice(&v.to_be_bytes());
    }
    push_u32(&mut rec, 0); // connected count
    rec
}

fn build_synthetic_state(side: u32, deposit_fill: i32, next_uid: u32, units: &[Vec<u8>]) -> Vec<u8> {
    let mut buf = Vec::new();
    // Header (v20, no addon records)
    push_u32(&mut buf, 20);
    push_u32(&mut buf, 0x622B_9CD7);
    push_u32(&mut buf, 0x1123_389E);
    push_u32(&mut buf, 0); // addon count
    push_u32(&mut buf, 0x8000_0001); // environment
    // Skill anchor
    push_u32(&mut buf, 1);
    push_u32(&mut buf, 0xFD8D_1022);
    push_u32(&mut buf, 0x0F57_16BC);
    // ticks + next_uid
    push_u32(&mut buf, 42);
    push_u32(&mut buf, next_uid);

    // Map table: 2 maps (coal deposit + one unrelated map), version 4
    let cells = (side * side) as usize;
    push_u32(&mut buf, 2);
    push_u32(&mut buf, 4);
    for (id, fill) in [(DEPOSIT_MAP_IDS[0], deposit_fill), (0x1111_2222, 7)] {
        push_u32(&mut buf, id);
        push_u32(&mut buf, cells as u32);
        let mut sum = 0i64;
        for _ in 0..cells {
            buf.extend_from_slice(&fill.to_be_bytes());
            sum += i64::from(fill);
        }
        buf.extend_from_slice(&sum.to_be_bytes());
    }

    // Unit table (version 13)
    push_u32(&mut buf, units.len() as u32);
    push_u32(&mut buf, units.len() as u32);
    push_u32(&mut buf, 13);
    for unit in units {
        buf.extend_from_slice(unit);
    }

    // Empty EcoPathSet v6
    push_u32(&mut buf, 6);
    for _ in 0..5 {
        push_u32(&mut buf, 0); // count
        push_u32(&mut buf, 0); // free
    }
    push_u32(&mut buf, 0); // point_data
    buf
}

#[test]
fn append_unit_records_preserves_existing_state_and_advances_next_uid() {
    let base_unit = encode_unit(0, 0x4109_A3CD, 100, &[(0x29BF_E583, 1026)]);
    let state = build_synthetic_state(64, 3, 105, &[base_unit]);

    let link_a = encode_unit(0, 0x4109_A3CE, 150, &[(0x29BF_E583, 1027)]);
    let link_b = encode_unit(1, 0x4109_A3CF, 151, &[(0x29BF_E583, 1028)]);
    let result = append_unit_records(&state, &[link_a, link_b], Some(140)).expect("append");

    assert_eq!(result.appended_count, 2);
    assert_eq!(result.new_next_uid, 152);
    assert_eq!(state_next_uid(&result.bytes).expect("next_uid"), 152);

    let summaries = state_unit_summaries(&result.bytes).expect("summaries");
    assert_eq!(summaries.len(), 3);
    assert_eq!((summaries[0].slot, summaries[0].id, summaries[0].uid), (0, 0x4109_A3CD, 100));
    assert_eq!((summaries[1].slot, summaries[1].id, summaries[1].uid), (1, 0x4109_A3CE, 150));
    assert_eq!((summaries[2].slot, summaries[2].id, summaries[2].uid), (2, 0x4109_A3CF, 151));

    let raw = extract_raw_unit_records(&result.bytes).expect("extract");
    assert_eq!(raw.len(), 3);
    assert_eq!(state_map_sides(&result.bytes).expect("sides"), vec![64, 64]);

    let noop = append_unit_records(&result.bytes, &[], None).expect("noop");
    assert_eq!(noop.appended_count, 0);
    assert_eq!(noop.bytes, result.bytes);
}

#[test]
fn patch_deposit_maps_replaces_matching_side_and_rejects_mismatch() {
    let target = build_synthetic_state(64, 1, 10, &[]);
    let baseline = build_synthetic_state(64, 9, 10, &[]);
    let patched = patch_deposit_maps(&target, &baseline, &DEPOSIT_MAP_IDS).expect("patch");
    assert_eq!(patched.replaced_map_ids, vec![DEPOSIT_MAP_IDS[0]]);

    // Second patch is a no-op because values already match.
    let second = patch_deposit_maps(&patched.bytes, &baseline, &DEPOSIT_MAP_IDS).expect("noop");
    assert!(second.replaced_map_ids.is_empty());

    // Dimension mismatch fails closed.
    let wrong_side = build_synthetic_state(128, 9, 10, &[]);
    let err = patch_deposit_maps(&target, &wrong_side, &DEPOSIT_MAP_IDS).expect_err("mismatch");
    assert!(matches!(err, CityStateError::InvalidMapCellCount { count: 16384 }));
}

#[test]
fn region_upgrade_ledger_round_trips_and_rejects_unknown_fields() {
    let dir = tempdir().expect("tempdir");
    assert!(load_region_upgrade_ledger(dir.path()).expect("absent").is_none());

    let ledger = RegionUpgradeLedger {
        version: REGION_UPGRADE_LEDGER_VERSION,
        mod_id: "example.poznan".to_owned(),
        region_name: "poznan".to_owned(),
        synthesis_version: 2,
        source_digest: "abcd".repeat(16),
        schema_contract: "schema4.v1".to_owned(),
        updated_unix_ms: 1_700_000_000_000,
        cities: vec![RegionCityLedgerEntry {
            site_uid: 1026,
            environment: 0x8000_0001,
            eco_side: 256,
            deposit_masks_applied: true,
        }],
    };
    save_region_upgrade_ledger(dir.path(), &ledger).expect("save");
    let loaded = load_region_upgrade_ledger(dir.path())
        .expect("load")
        .expect("present");
    assert_eq!(loaded, ledger);

    let ledger_path = dir.path().join(REGION_UPGRADE_LEDGER_FILE);
    let mut text = std::fs::read_to_string(&ledger_path).expect("read");
    text.push_str("\nunexpected_field: true\n");
    std::fs::write(&ledger_path, text).expect("write");
    assert!(load_region_upgrade_ledger(dir.path()).is_err());
}

fn encode_unit_with_conns(slot: u32, id: u32, uid: u32, conns: &[u32]) -> Vec<u8> {
    let mut rec = Vec::new();
    push_u32(&mut rec, slot);
    push_u32(&mut rec, id);
    push_u32(&mut rec, uid);
    push_u32(&mut rec, 0);
    push_u32(&mut rec, 0);
    rec.extend_from_slice(&0.5f32.to_be_bytes());
    rec.extend_from_slice(&0.5f32.to_be_bytes());
    push_u16(&mut rec, 0x0008);
    for _ in 0..4 {
        push_u32(&mut rec, 0);
    }
    push_u32(&mut rec, 0); // bin count
    push_u32(&mut rec, conns.len() as u32);
    for &c in conns {
        push_u32(&mut rec, c);
    }
    rec
}

#[test]
fn append_unit_records_remaps_connections_and_drops_unmapped() {
    use std::collections::BTreeMap;
    // Target save has one existing unit at slot 0.
    let existing = encode_unit_with_conns(0, 0x4109_A3CD, 100, &[]);
    let state = build_synthetic_state(64, 3, 105, &[existing]);

    // Baseline unit 10 connects to baseline slot 5 (mapped -> 0), baseline slot 11 (appended -> 2),
    // and baseline slot 99 (unmapped -> dropped).
    let rec_a = encode_unit_with_conns(10, 0x4109_A3CE, 150, &[5, 11, 99]);
    let rec_b = encode_unit_with_conns(11, 0x4109_A3CF, 151, &[10]);

    let mut existing_remap = BTreeMap::new();
    existing_remap.insert(5, 0);

    let res = append_unit_records_with_remap(&state, &[rec_a, rec_b], None, &existing_remap)
        .expect("append with remap");
    assert_eq!(res.appended_count, 2);

    let raw = extract_raw_unit_records(&res.bytes).expect("extract");
    assert_eq!(raw.len(), 3);
    // Verify rec_a (now slot 1) has remapped connections [0, 2] (count = 2, slot 99 dropped).
    let a = &raw[1].raw;
    assert_eq!(u32::from_be_bytes([a[0], a[1], a[2], a[3]]), 1);
    let conn_off = 30 + 16 + 4;
    assert_eq!(u32::from_be_bytes([a[conn_off], a[conn_off + 1], a[conn_off + 2], a[conn_off + 3]]), 2);
    assert_eq!(u32::from_be_bytes([a[conn_off + 4], a[conn_off + 5], a[conn_off + 6], a[conn_off + 7]]), 0);
    assert_eq!(u32::from_be_bytes([a[conn_off + 8], a[conn_off + 9], a[conn_off + 10], a[conn_off + 11]]), 2);

    // Verify rec_b (now slot 2) connects to slot 1 (was 10).
    let b = &raw[2].raw;
    assert_eq!(u32::from_be_bytes([b[0], b[1], b[2], b[3]]), 2);
    assert_eq!(u32::from_be_bytes([b[conn_off], b[conn_off + 1], b[conn_off + 2], b[conn_off + 3]]), 1);
    assert_eq!(u32::from_be_bytes([b[conn_off + 4], b[conn_off + 5], b[conn_off + 6], b[conn_off + 7]]), 1);
}

#[test]
fn connected_slots_reads_connections_and_rejects_malformed_records() {
    let rec = encode_unit_with_conns(0, 0x4109_A3CD, 100, &[2, 5, 9]);
    assert_eq!(connected_slots(&rec).expect("slots"), vec![2, 5, 9]);

    let truncated = &rec[..20];
    assert!(matches!(
        connected_slots(truncated),
        Err(CityStateError::TruncatedState { offset: 0 })
    ));

    let mut trailing = rec.clone();
    trailing.extend_from_slice(&0u32.to_be_bytes());
    assert!(matches!(
        connected_slots(&trailing),
        Err(CityStateError::InvalidStateTable { .. })
    ));
}

#[test]
fn append_unit_connections_appends_dedups_and_validates_slots() {
    use std::collections::BTreeMap;

    let u0 = encode_unit_with_conns(0, 0x4109_A3CD, 100, &[1]);
    let u1 = encode_unit_with_conns(1, 0x4109_A3CE, 101, &[]);
    let u2 = encode_unit_with_conns(2, 0x4109_A3CF, 102, &[0]);
    let state = build_synthetic_state(64, 3, 105, &[u0, u1, u2]);

    // Empty additions returns the input unchanged without failing.
    assert_eq!(
        append_unit_connections(&state, &BTreeMap::new()).expect("noop"),
        state
    );

    // Appends new slots and skips duplicates already present.
    let additions = BTreeMap::from([(0, vec![1, 2, 2]), (1, vec![0, 2])]);
    let updated = append_unit_connections(&state, &additions).expect("append connections");
    let raw = extract_raw_unit_records(&updated).expect("extract");
    assert_eq!(connected_slots(&raw[0].raw).expect("u0"), vec![1, 2]);
    assert_eq!(connected_slots(&raw[1].raw).expect("u1"), vec![0, 2]);
    assert_eq!(connected_slots(&raw[2].raw).expect("u2"), vec![0]);

    // Rejects unknown owner slot.
    let bad_owner = BTreeMap::from([(99, vec![0])]);
    assert!(matches!(
        append_unit_connections(&state, &bad_owner),
        Err(CityStateError::InvalidStateTable { .. })
    ));

    // Rejects unknown target slot.
    let bad_target = BTreeMap::from([(0, vec![99])]);
    assert!(matches!(
        append_unit_connections(&state, &bad_target),
        Err(CityStateError::InvalidStateTable { .. })
    ));

    // Rejects oversized state buffer upfront.
    let oversized = vec![0u8; MAX_RESIZED_STATE_BYTES + 1];
    assert!(matches!(
        append_unit_connections(&oversized, &BTreeMap::new()),
        Err(CityStateError::StateTooLarge { .. })
    ));
}
