//! Integration tests for Schema 4 non-destructive region upgrade & full reset (#191).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use simoder_formats::region_city_state::{
    DEPOSIT_MAP_IDS, connected_slots, extract_raw_unit_records, load_region_upgrade_ledger,
    state_unit_summaries,
};
use simoder_mods::schema4::region_upgrade::{
    ChangeSeverity, FullResetConsent, REGION_UPGRADE_BACKUP_DIR,
    REGION_UPGRADE_SYNTHESIS_VERSION, RegionUpgradeError, RegionUpgradeOptions,
    apply_region_full_reset, apply_region_upgrade, plan_region_upgrade,
};
use tempfile::tempdir;

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn encode_unit(slot: u32, id: u32, uid: u32, site_uid: i32) -> Vec<u8> {
    encode_unit_at(slot, id, uid, [0.5, 0.5], Some(site_uid), &[])
}

fn encode_unit_at(
    slot: u32,
    id: u32,
    uid: u32,
    map: [f32; 2],
    site_uid: Option<i32>,
    connections: &[u32],
) -> Vec<u8> {
    let mut rec = Vec::new();
    push_u32(&mut rec, slot);
    push_u32(&mut rec, id);
    push_u32(&mut rec, uid);
    push_u32(&mut rec, 0);
    push_u32(&mut rec, 0);
    rec.extend_from_slice(&map[0].to_be_bytes());
    rec.extend_from_slice(&map[1].to_be_bytes());
    push_u16(&mut rec, 0x0008);
    for _ in 0..4 {
        push_u32(&mut rec, 0);
    }
    push_u32(&mut rec, u32::from(site_uid.is_some()));
    if let Some(site_uid) = site_uid {
        push_u32(&mut rec, 0x29BF_E583);
        rec.extend_from_slice(&site_uid.to_be_bytes());
    }
    push_u32(&mut rec, connections.len() as u32);
    for &slot in connections {
        push_u32(&mut rec, slot);
    }
    rec
}

fn build_state(side: u32, ticks: u32, deposit_fill: i32, units: &[Vec<u8>]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_u32(&mut buf, 20);
    push_u32(&mut buf, 0x622B_9CD7);
    push_u32(&mut buf, 0x1123_389E);
    push_u32(&mut buf, 0);
    push_u32(&mut buf, 0x8000_0001);
    push_u32(&mut buf, 1);
    push_u32(&mut buf, 0xFD8D_1022);
    push_u32(&mut buf, 0x0F57_16BC);
    push_u32(&mut buf, ticks);
    push_u32(&mut buf, 500);

    let cells = (side * side) as usize;
    push_u32(&mut buf, 1);
    push_u32(&mut buf, 4);
    push_u32(&mut buf, DEPOSIT_MAP_IDS[0]);
    push_u32(&mut buf, cells as u32);
    let mut sum = 0i64;
    for _ in 0..cells {
        buf.extend_from_slice(&deposit_fill.to_be_bytes());
        sum += i64::from(deposit_fill);
    }
    buf.extend_from_slice(&sum.to_be_bytes());

    push_u32(&mut buf, units.len() as u32);
    push_u32(&mut buf, units.len() as u32);
    push_u32(&mut buf, 13);
    for u in units {
        buf.extend_from_slice(u);
    }
    push_u32(&mut buf, 6);
    for _ in 0..5 {
        push_u32(&mut buf, 0);
        push_u32(&mut buf, 0);
    }
    push_u32(&mut buf, 0);
    buf
}

fn write_gz(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(bytes).expect("write");
    fs::write(path, enc.finish().expect("finish")).expect("fs::write");
}

fn read_gz(path: &Path) -> Vec<u8> {
    use std::io::Read as _;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(fs::File::open(path).expect("open"))
        .read_to_end(&mut out)
        .expect("decode");
    out
}

#[test]
fn upgrade_appends_missing_trade_links_creates_backup_and_writes_ledger() {
    let dir = tempdir().expect("tempdir");
    let saved_units = vec![encode_unit(0, 0x4109_A3CD, 100, 1027)];
    let saved_state = build_state(64, 50, 1, &saved_units);
    let save_path = dir.path().join("1026").join("state_file_50_1000.egb");
    write_gz(&save_path, &saved_state);

    let baseline_units = vec![
        encode_unit(0, 0x4109_A3CD, 100, 1027),
        encode_unit(1, 0x4109_A3CE, 101, 1028),
        encode_unit(2, 0x4109_A3CF, 102, 1029),
    ];
    let baseline_state = build_state(64, 0, 9, &baseline_units);
    let mut baseline = BTreeMap::new();
    baseline.insert(1026, ("Poznan".to_owned(), baseline_state));

    let plan = plan_region_upgrade(dir.path(), "example.poznan", "poznan", "digest-v2", &baseline)
        .expect("plan");
    assert!(plan.is_stale);
    assert!(plan.blocking_changes.is_empty());
    assert_eq!(plan.cities[0].missing_unit_ids, vec![0x4109_A3CE, 0x4109_A3CF]);
    assert_eq!(plan.cities[0].deposit_maps_differ, vec![DEPOSIT_MAP_IDS[0]]);

    let res = apply_region_upgrade(
        dir.path(),
        &plan,
        &baseline,
        &RegionUpgradeOptions {
            apply_deposit_masks: Some(false),
        },
    )
    .expect("apply");
    assert_eq!(res.patched_cities, vec![1026]);
    assert_eq!(res.appended_units_total, 2);
    assert_eq!(res.replaced_deposit_maps_total, 0);

    // Verify backup exists
    let backup_file = dir
        .path()
        .join(REGION_UPGRADE_BACKUP_DIR)
        .join(&res.backup_dir)
        .join("1026")
        .join("state_file_50_1000.egb");
    assert!(backup_file.is_file());

    // Verify live save now has all 3 units
    let upgraded = read_gz(&save_path);
    let units = state_unit_summaries(&upgraded).expect("summaries");
    assert_eq!(units.len(), 3);

    // Verify ledger persisted
    let ledger = load_region_upgrade_ledger(dir.path())
        .expect("load ledger")
        .expect("present");
    assert_eq!(ledger.source_digest, "digest-v2");
}

#[test]
fn dimension_mismatch_blocks_non_destructive_upgrade_and_full_reset_requires_consent() {
    let dir = tempdir().expect("tempdir");
    let save_path = dir.path().join("1026").join("state_file_10_1000.egb");
    write_gz(&save_path, &build_state(64, 10, 1, &[]));

    let mut baseline = BTreeMap::new();
    baseline.insert(1026, ("Poznan".to_owned(), build_state(128, 0, 9, &[])));

    let plan = plan_region_upgrade(dir.path(), "example.poznan", "poznan", "digest-v2", &baseline)
        .expect("plan");
    assert_eq!(plan.blocking_changes.len(), 1);
    assert_eq!(plan.blocking_changes[0].severity, ChangeSeverity::Blocking);

    let err = apply_region_upgrade(dir.path(), &plan, &baseline, &RegionUpgradeOptions::default())
        .expect_err("must block");
    assert!(matches!(err, RegionUpgradeError::Blocked { count: 1 }));

    let consent_err = apply_region_full_reset(
        dir.path(),
        "example.poznan",
        "poznan",
        "digest-v2",
        &baseline,
        &FullResetConsent {
            confirmed: false,
            reason: "test".to_owned(),
        },
    )
    .expect_err("consent required");
    assert!(matches!(consent_err, RegionUpgradeError::ConsentRequired));

    let reset_ok = apply_region_full_reset(
        dir.path(),
        "example.poznan",
        "poznan",
        "digest-v2",
        &baseline,
        &FullResetConsent {
            confirmed: true,
            reason: "user confirmed".to_owned(),
        },
    )
    .expect("full reset");
    assert_eq!(reset_ok.patched_cities, vec![1026]);
}

#[test]
fn upgrade_keeps_older_trade_links_and_adds_no_junction() {
    let dir = tempdir().expect("tempdir");
    let state = |units: &[(u32, i32)]| {
        let raw: Vec<Vec<u8>> = units
            .iter()
            .zip(0u32..)
            .map(|(&(id, site), slot)| encode_unit(slot, id, 100 + slot, site))
            .collect();
        build_state(64, 50, 1, &raw)
    };
    // City 1026 already trades under other ids, 1027 has no links yet, 1028 has a junction. One
    // clash keeps the links of the whole region, so that no pair ends up with two different ids.
    let saved = [
        (0, state(&[(0x8C9C_3F0F, 0)])),
        (1026, state(&[(0x4109_A3CD, 1028), (0x4109_A3CE, 1027)])),
        (1027, state(&[])),
        (1028, state(&[(0xCDC2_9DB0, 7)])),
    ];
    for (site, bytes) in &saved {
        let name = "state_file_50_1000.egb";
        write_gz(&dir.path().join(site.to_string()).join(name), bytes);
    }
    let junction = (0xCDC2_9DB0, 0);
    let baseline = BTreeMap::from([
        (0, state(&[(0x8C9C_3F0F, 0), (0x9822_2E3C, 0)])),
        (1026, state(&[(0x4109_A3CD, 1027), (0x4109_A3CE, 1028), junction])),
        (1027, state(&[(0x4109_A3CD, 1026), (0x4109_A3CF, 1028), junction])),
        (1028, state(&[junction])),
    ])
    .into_iter()
    .map(|(site, bytes)| (site, (format!("site {site}"), bytes)))
    .collect();

    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    let missing: Vec<_> = plan
        .cities
        .iter()
        .map(|city| (city.site_uid, city.missing_unit_ids.clone()))
        .collect();
    assert_eq!(
        missing,
        vec![
            (0, vec![]),
            (1026, vec![]),
            (1027, vec![]),
            (1028, vec![]),
        ]
    );

    let options = RegionUpgradeOptions {
        apply_deposit_masks: Some(false),
    };
    let result = apply_region_upgrade(dir.path(), &plan, &baseline, &options).expect("apply");
    assert_eq!(result.appended_units_total, 0);
    let ids = |site: u32| -> Vec<u32> {
        let bytes = read_gz(&dir.path().join(site.to_string()).join("state_file_50_1000.egb"));
        let units = state_unit_summaries(&bytes).expect("summaries");
        units.iter().map(|unit| unit.id).collect()
    };
    assert_eq!(ids(0), vec![0x8C9C_3F0F]);
    assert_eq!(ids(1026), vec![0x4109_A3CD, 0x4109_A3CE]);
    assert_eq!(ids(1028), vec![0xCDC2_9DB0]);
}

#[test]
fn upgrade_of_a_played_save_keeps_uids_unique_and_links_anchors() {
    let dir = tempdir().expect("tempdir");
    let (left, right) = ([0.2, 0.5], [0.8, 0.5]);
    let anchor = |slot, uid, at, connections: &[u32]| {
        encode_unit_at(slot, 0x8C9C_3F0F, uid, at, None, connections)
    };
    let marker = |slot, uid, at, connections: &[u32]| {
        encode_unit_at(slot, 0x9822_2E3C, uid, at, None, connections)
    };
    let boat = |slot, uid, at, site| encode_unit_at(slot, 0xB942_6ECA, uid, at, Some(site), &[]);
    let road = |slot, uid, at, connections: &[u32]| {
        encode_unit_at(slot, 0xA70F_D2CA, uid, at, None, connections)
    };
    let link = |slot, uid, connections: &[u32]| {
        encode_unit_at(slot, 0x4109_A3CD, uid, [0.5, 0.5], Some(1027), connections)
    };
    let built = |slot, uid| encode_unit_at(slot, 0x1234_5678, uid, [0.4, 0.4], None, &[]);
    // Play used the baseline's internal uids for its own units and rewrote the portal's site bin.
    let saved = [
        (
            0,
            vec![
                anchor(0, 1026, left, &[]),
                anchor(1, 1027, right, &[]),
                built(2, 300),
                built(3, 301),
            ],
        ),
        (1026, vec![boat(0, 299, left, 1027), built(1, 300), road(2, 298, [0.5, 1.0], &[])]),
    ];
    let baseline = [
        (
            0,
            vec![
                anchor(0, 1026, left, &[2]),
                anchor(1, 1027, right, &[3]),
                marker(2, 300, [0.26, 0.5], &[0, 3]),
                marker(3, 301, [0.74, 0.5], &[1, 2]),
            ],
        ),
        (1026, vec![boat(0, 299, left, 0), link(1, 300, &[2]), road(2, 301, [0.5, 1.4], &[1])]),
    ];
    let path = |site: u32| dir.path().join(site.to_string()).join("state_file_50_1000.egb");
    for (site, units) in &saved {
        write_gz(&path(*site), &build_state(64, 50, 1, units));
    }
    let baseline: BTreeMap<_, _> = baseline
        .iter()
        .map(|(site, units)| (*site, (format!("site {site}"), build_state(64, 0, 1, units))))
        .collect();
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    assert_eq!(plan.cities[0].missing_unit_ids, vec![0x9822_2E3C, 0x9822_2E3C]);
    assert_eq!(
        plan.cities[1].missing_unit_ids,
        vec![0x4109_A3CD],
        "the portals are not doubled, not even the road portal that now stands elsewhere"
    );
    apply_region_upgrade(dir.path(), &plan, &baseline, &RegionUpgradeOptions::default())
        .expect("apply");
    for site in [0, 1026] {
        let units = extract_raw_unit_records(&read_gz(&path(site))).expect("units");
        let mut uids: Vec<u32> = units.iter().map(|unit| unit.uid).collect();
        uids.sort_unstable();
        uids.dedup();
        assert_eq!(uids.len(), units.len(), "site {site}: unit uids are unique");
    }
    let region = extract_raw_unit_records(&read_gz(&path(0))).expect("units");
    let connections: Vec<Vec<u32>> = region
        .iter()
        .map(|unit| connected_slots(&unit.raw).expect("connections"))
        .collect();
    assert_eq!(
        connections,
        vec![vec![4], vec![5], vec![], vec![], vec![0, 5], vec![1, 4]]
    );
    let city = extract_raw_unit_records(&read_gz(&path(1026))).expect("units");
    let slots = |index: usize| connected_slots(&city[index].raw).expect("connections");
    assert_eq!((slots(2), slots(3)), (vec![3], vec![2]), "the link joins the saved road portal");
    let again = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("second plan");
    assert!(!again.is_stale, "a second upgrade finds nothing to add");
}

#[test]
fn upgrade_after_a_city_moved_adds_no_second_proxies_or_markers() {
    let dir = tempdir().expect("tempdir");
    let region = |x: f32| {
        build_state(
            64,
            50,
            1,
            &[
                encode_unit_at(0, 0x8C9C_3F0F, 1026, [0.2, 0.5], None, &[2]),
                encode_unit_at(1, 0x8C9C_3F0F, 1027, [x, 0.5], None, &[3]),
                encode_unit_at(2, 0x9822_2E3C, 300, [0.2 + x / 10.0, 0.5], None, &[0, 3]),
                encode_unit_at(3, 0x9822_2E3C, 301, [x - 0.06, 0.5], None, &[1, 2]),
            ],
        )
    };
    let city = |x: f32| {
        build_state(
            64,
            50,
            1,
            &[
                encode_unit_at(0, 0x4109_A3CE, 300, [0.5, 0.5], Some(1027), &[1, 2]),
                encode_unit_at(1, 0xB942_6ECA, 301, [x, 0.5], Some(0), &[0]),
                encode_unit_at(2, 0xC069_767C, 302, [x, 0.5], Some(0), &[0]),
            ],
        )
    };
    let mut baseline = BTreeMap::new();
    for (site, saved, moved) in [
        (0, region(0.8), region(0.7)),
        (1026, city(1.8), city(1.7)),
    ] {
        let name = "state_file_50_1000.egb";
        write_gz(&dir.path().join(site.to_string()).join(name), &saved);
        baseline.insert(site, (format!("site {site}"), moved));
    }
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    for city in &plan.cities {
        assert!(city.missing_unit_ids.is_empty(), "site {}", city.site_uid);
    }
}

#[test]
fn a_played_city_without_a_junction_keeps_its_deposit_maps() {
    let dir = tempdir().expect("tempdir");
    let link = encode_unit_at(0, 0x4109_A3CD, 300, [0.5, 0.5], Some(1027), &[]);
    let built = encode_unit_at(1, 0x1234_5678, 301, [0.4, 0.4], None, &[]);
    let junction = encode_unit_at(1, 0xCDC2_9DB0, 301, [0.5, 1.0], None, &[]);
    let marker = encode_unit_at(2, 0x22DD_0345, 302, [0.5, 0.9], None, &[]);
    let saved = build_state(64, 50, 1, &[link.clone(), built]);
    write_gz(&dir.path().join("1026").join("state_file_50_1000.egb"), &saved);
    let baseline = build_state(64, 0, 9, &[link, junction, marker]);
    let baseline = BTreeMap::from([(1026, ("city".to_owned(), baseline))]);
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    assert!(!plan.cities[0].deposit_maps_differ.is_empty());
    assert!(!plan.cities[0].is_fresh, "one unit was built during play");
    assert!(!plan.cities[0].default_apply_deposits);
    assert!(
        plan.safe_changes
            .iter()
            .any(|change| change.kind == "highway-junction-requires-full-reset"),
        "missing highway junction must be surfaced in the plan"
    );
}

#[test]
fn upgrade_appends_missing_road_and_rail_portals_to_existing_tier_c2_link() {
    let dir = tempdir().expect("tempdir");
    let saved_units = vec![
        encode_unit_at(0, 0x4109_A3CD, 100, [0.5, 0.5], Some(1027), &[1, 2, 3, 4]),
        encode_unit_at(1, 0xA70F_D2CA, 101, [0.6, 0.5], Some(0), &[0]),
        encode_unit_at(2, 0xA30B_4F58, 102, [0.7, 0.5], Some(0), &[0]),
        encode_unit_at(3, 0xB942_6ECA, 103, [0.8, 0.5], Some(0), &[0]),
        encode_unit_at(4, 0xC069_767C, 104, [0.9, 0.5], Some(0), &[0]),
        encode_unit_at(5, 0x4109_A3CE, 105, [0.3, 0.3], Some(1028), &[6, 7]),
        encode_unit_at(6, 0xB942_6ECA, 106, [1.5, 0.5], Some(0), &[5]),
        encode_unit_at(7, 0xC069_767C, 107, [1.5, 0.6], Some(0), &[5]),
    ];
    let saved = build_state(64, 10, 1, &saved_units);
    write_gz(
        &dir.path().join("1026").join("state_file_10_1000.egb"),
        &saved,
    );

    let baseline_units = vec![
        encode_unit_at(0, 0x4109_A3CD, 100, [0.5, 0.5], Some(1027), &[1, 2, 3, 4]),
        // Primary hub road portal moved in a newer baseline; must reuse slot 1, not duplicate.
        encode_unit_at(1, 0xA70F_D2CA, 101, [0.65, 0.5], Some(0), &[0]),
        encode_unit_at(2, 0xA30B_4F58, 102, [0.7, 0.5], Some(0), &[0]),
        encode_unit_at(3, 0xB942_6ECA, 103, [0.8, 0.5], Some(0), &[0]),
        encode_unit_at(4, 0xC069_767C, 104, [0.9, 0.5], Some(0), &[0]),
        encode_unit_at(5, 0x4109_A3CE, 105, [0.3, 0.3], Some(1028), &[6, 7, 8, 9]),
        encode_unit_at(6, 0xA70F_D2CA, 106, [1.5, 0.3], Some(0), &[5]),
        encode_unit_at(7, 0xA30B_4F58, 107, [1.5, 0.4], Some(0), &[5]),
        encode_unit_at(8, 0xB942_6ECA, 108, [1.5, 0.5], Some(0), &[5]),
        encode_unit_at(9, 0xC069_767C, 109, [1.5, 0.6], Some(0), &[5]),
    ];
    let baseline = BTreeMap::from([(1026, ("city".to_owned(), build_state(64, 0, 1, &baseline_units)))]);

    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    assert_eq!(
        plan.cities[0].missing_unit_ids,
        vec![0xA70F_D2CA, 0xA30B_4F58]
    );

    let result = apply_region_upgrade(dir.path(), &plan, &baseline, &RegionUpgradeOptions::default())
        .expect("apply");
    assert_eq!(result.appended_units_total, 2);

    let patched = read_gz(&dir.path().join("1026").join("state_file_10_1000.egb"));
    let units = extract_raw_unit_records(&patched).expect("units");
    assert_eq!(units.len(), 10);
    assert_eq!(
        connected_slots(&units[0].raw).expect("primary hub conns"),
        vec![1, 2, 3, 4],
        "primary hub must keep its original portals"
    );
    assert_eq!(
        connected_slots(&units[5].raw).expect("tier c2 conns"),
        vec![6, 7, 8, 9],
        "Tier C2 link must gain back-links to appended RoadPortal and RailPortal"
    );
    assert_eq!(units[8].id, 0xA70F_D2CA);
    assert_eq!(connected_slots(&units[8].raw).expect("road conns"), vec![5]);
    assert_eq!(units[9].id, 0xA30B_4F58);
    assert_eq!(connected_slots(&units[9].raw).expect("rail conns"), vec![5]);
}

#[test]
fn upgrade_emits_advisory_and_assigns_uids_even_above_i32_max() {
    let dir = tempdir().expect("tempdir");
    let saved_units = vec![
        encode_unit_at(0, 0x4109_A3CD, 100, [0.5, 0.5], Some(1027), &[]),
        encode_unit_at(1, 0x1234_5678, 101, [0.4, 0.4], None, &[]),
    ];
    let baseline_units = vec![
        encode_unit_at(0, 0x4109_A3CD, 100, [0.5, 0.5], Some(1027), &[]),
        // Non-site unit whose uid exceeds i32::MAX must still receive a fresh free uid.
        encode_unit_at(1, 0xEAD3_8A03, i32::MAX as u32 + 5, [0.5, 0.5], None, &[]),
        // Pair marker in region save tested separately below.
    ];
    let path = dir.path().join("1026").join("state_file_50_1000.egb");
    write_gz(&path, &build_state(64, 50, 1, &saved_units));
    let baseline = BTreeMap::from([(1026, ("city".to_owned(), build_state(64, 0, 9, &baseline_units)))]);
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    assert_eq!(plan.cities[0].missing_unit_ids, vec![0xEAD3_8A03]);
    apply_region_upgrade(dir.path(), &plan, &baseline, &RegionUpgradeOptions::default())
        .expect("apply");
    let updated = extract_raw_unit_records(&read_gz(&path)).expect("units");
    let added = updated
        .iter()
        .find(|unit| unit.id == 0xEAD3_8A03)
        .expect("added CityBox");
    assert!(
        added.uid < i32::MAX as u32,
        "uid above i32::MAX without site bin must be reassigned, got {}",
        added.uid
    );
}

#[test]
fn upgrade_matches_pair_marker_when_twin_precedes_anchor_in_connections() {
    let dir = tempdir().expect("tempdir");
    let saved = build_state(
        64,
        50,
        1,
        &[
            encode_unit_at(0, 0x8C9C_3F0F, 1026, [0.2, 0.5], None, &[2]),
            encode_unit_at(1, 0x8C9C_3F0F, 1027, [0.8, 0.5], None, &[3]),
            // Twin marker listed before anchor in connections[].
            encode_unit_at(2, 0x9822_2E3C, 300, [0.26, 0.5], None, &[3, 0]),
            encode_unit_at(3, 0x9822_2E3C, 301, [0.74, 0.5], None, &[2, 1]),
        ],
    );
    let baseline = build_state(
        64,
        0,
        1,
        &[
            encode_unit_at(0, 0x8C9C_3F0F, 1026, [0.2, 0.5], None, &[2]),
            encode_unit_at(1, 0x8C9C_3F0F, 1027, [0.8, 0.5], None, &[3]),
            encode_unit_at(2, 0x9822_2E3C, 300, [0.30, 0.5], None, &[0, 3]),
            encode_unit_at(3, 0x9822_2E3C, 301, [0.70, 0.5], None, &[1, 2]),
        ],
    );
    write_gz(&dir.path().join("0").join("state_file_50_1000.egb"), &saved);
    let baseline = BTreeMap::from([(0, ("region".to_owned(), baseline))]);
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    assert!(
        plan.cities[0].missing_unit_ids.is_empty(),
        "reordered connections[] must still match existing pair markers"
    );
}

#[test]
fn a_city_linked_to_other_great_works_keeps_them_and_is_told_to_reset() {
    for saved_works in [vec![1034, 1035], vec![1034]] {
        check_great_work_links_stay(&saved_works);
    }
}

/// Upgrade a played city linked to `saved_works` with a baseline that links it to 1035 only.
fn check_great_work_links_stay(saved_works: &[i32]) {
    let dir = tempdir().expect("tempdir");
    let link = |slot: u32, site: i32| {
        encode_unit_at(slot, 0x8C21_4A11, 300 + slot, [0.5, 0.5], Some(site), &[])
    };
    let saved = build_state(
        64,
        50,
        1,
        &(0..).zip(saved_works).map(|(slot, &site)| link(slot, site)).collect::<Vec<_>>(),
    );
    let path = dir.path().join("1026").join("state_file_50_1000.egb");
    write_gz(&path, &saved);
    let extra = encode_unit_at(1, 0x4109_A3CE, 301, [0.5, 0.5], Some(1027), &[]);
    let baseline = build_state(64, 0, 1, &[link(0, 1035), extra]);
    let baseline = BTreeMap::from([(1026, ("city".to_owned(), baseline))]);
    let plan = plan_region_upgrade(dir.path(), "example.map", "map", "digest", &baseline)
        .expect("plan");
    let told = |kind: &str| plan.safe_changes.iter().any(|change| change.kind == kind);
    assert!(told("great-works-links-require-full-reset"));

    apply_region_upgrade(
        dir.path(),
        &plan,
        &baseline,
        &RegionUpgradeOptions {
            apply_deposit_masks: Some(false),
        },
    )
    .expect("apply");
    let links: Vec<_> = state_unit_summaries(&read_gz(&path))
        .expect("summaries")
        .iter()
        .filter(|unit| unit.id == 0x8C21_4A11)
        .map(|unit| unit.uid)
        .collect();
    let expected: Vec<u32> = (300..).take(saved_works.len()).collect();
    assert_eq!(links, expected, "played links stay and none is added");
    let ledger = load_region_upgrade_ledger(dir.path())
        .expect("load ledger")
        .expect("present");
    assert!(
        ledger.synthesis_version < REGION_UPGRADE_SYNTHESIS_VERSION,
        "the region stays known as not fully upgraded"
    );
}
