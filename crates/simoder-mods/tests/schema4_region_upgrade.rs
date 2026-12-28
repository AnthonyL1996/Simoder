//! Integration tests for Schema 4 non-destructive region upgrade & full reset (#191).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use simoder_formats::region_city_state::{
    DEPOSIT_MAP_IDS, load_region_upgrade_ledger, state_unit_summaries,
};
use simoder_mods::schema4::region_upgrade::{
    ChangeSeverity, FullResetConsent, REGION_UPGRADE_BACKUP_DIR, RegionUpgradeError,
    RegionUpgradeOptions, apply_region_full_reset, apply_region_upgrade, plan_region_upgrade,
};
use tempfile::tempdir;

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn encode_unit(slot: u32, id: u32, uid: u32, site_uid: i32) -> Vec<u8> {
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
    push_u32(&mut rec, 1);
    push_u32(&mut rec, 0x29BF_E583);
    rec.extend_from_slice(&site_uid.to_be_bytes());
    push_u32(&mut rec, 0);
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
fn upgrade_keeps_older_trade_links_and_adds_one_junction() {
    let dir = tempdir().expect("tempdir");
    let state = |units: &[(u32, i32)]| {
        let raw: Vec<Vec<u8>> = units
            .iter()
            .zip(0u32..)
            .map(|(&(id, site), slot)| encode_unit(slot, id, 100 + slot, site))
            .collect();
        build_state(64, 50, 1, &raw)
    };
    // City 1026 already trades under other ids, 1027 has no links yet, 1028 has a junction.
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
            (1026, vec![0xCDC2_9DB0]),
            (1027, vec![0x4109_A3CD, 0x4109_A3CF, 0xCDC2_9DB0]),
            (1028, vec![]),
        ]
    );

    let options = RegionUpgradeOptions {
        apply_deposit_masks: Some(false),
    };
    let result = apply_region_upgrade(dir.path(), &plan, &baseline, &options).expect("apply");
    assert_eq!(result.appended_units_total, 4);
    let ids = |site: u32| -> Vec<u32> {
        let bytes = read_gz(&dir.path().join(site.to_string()).join("state_file_50_1000.egb"));
        let units = state_unit_summaries(&bytes).expect("summaries");
        units.iter().map(|unit| unit.id).collect()
    };
    assert_eq!(ids(0), vec![0x8C9C_3F0F]);
    assert_eq!(ids(1026), vec![0x4109_A3CD, 0x4109_A3CE, 0xCDC2_9DB0]);
    assert_eq!(ids(1028), vec![0xCDC2_9DB0]);
}
