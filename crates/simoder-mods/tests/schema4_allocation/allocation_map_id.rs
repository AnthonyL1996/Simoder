//! Thematic Schema 4 allocation tests: maps whose numbers follow from their text id.

use super::*;

/// Slot and uids that `poznan` gives, calculated outside this code.
const SLOT: u32 = 108_986;
const UIDS: [u32; 4] = [711_683, 537_079, 255_780, 662_191];

/// Map with two cities and two Great Works, numbered by `map_id`.
fn with_id(region: &str, map_id: &str) -> RegionAllocationRequest {
    let cities = [("a", 2048), ("b", 4096)];
    let mut request = request_with_works(&format!("mod.{region}"), region, &cities, 2);
    request.map_id = Some(map_id.to_string());
    request
}

fn plain(region: &str) -> RegionAllocationRequest {
    let mut request = with_id(region, "");
    request.map_id = None;
    request
}

fn get<'a>(report: &'a RegionFrameworkReport, region: &str) -> &'a AllocatedRegion {
    by_claim(report, &format!("mod.{region}"), region)
}

fn uids(region: &AllocatedRegion) -> Vec<u32> {
    let cities = region.cities.iter().map(|city| city.city_uid);
    cities.chain(region.great_work_uids.clone()).collect()
}

/// One run: allocate and store.
fn run(requests: &[RegionAllocationRequest], state: &mut AllocationState) -> RegionFrameworkReport {
    let report = allocate_regions(requests, state);
    *state = state.apply(&report);
    report
}

#[test]
fn an_id_gives_the_same_numbers_on_every_pc() {
    // Other maps, their order and the folder name of the mod make no difference. The numbers are
    // written out here because changing the calculation would renumber every map with an id.
    let mut renamed = with_id("map", "poznan");
    renamed.mod_id = "mod.map (1)".to_string();
    for requests in [
        vec![with_id("map", "poznan")],
        vec![plain("other"), with_id("map", "poznan")],
        vec![with_id("map", "poznan"), plain("other")],
        vec![plain("other"), renamed],
    ] {
        let mut state = AllocationState::default();
        for _ in 0..2 {
            let report = run(&requests, &mut state);
            assert!(report.conflicts.is_empty(), "{:?}", report.conflicts);
            let map = report.regions.iter().find(|map| map.region == "map");
            let map = map.expect("map");
            assert_eq!(map.region_slot, Some(SLOT));
            assert_eq!(uids(map), UIDS);
            for city in &map.cities {
                assert_eq!(city.environment, MAP_ID_ENVIRONMENT_BASE + city.city_uid);
            }
            if requests.len() == 2 {
                // Maps without an id are numbered as if this one weren't there.
                let other = get(&report, "other");
                assert_eq!(other.region_slot, Some(FIRST_CUSTOM_REGION_SLOT));
                assert_eq!(uids(other), [1026, 1027, 1028, 1029]);
            }
        }
    }
}

#[test]
fn a_map_that_people_play_keeps_its_numbers_when_it_gets_or_loses_an_id() {
    for (before, after) in [
        (plain("map"), with_id("map", "poznan")),
        (with_id("map", "poznan"), with_id("map", "other-id")),
        (with_id("map", "poznan"), plain("map")),
    ] {
        let mut state = AllocationState::default();
        let first = run(&[before], &mut state);
        for _ in 0..2 {
            let report = run(std::slice::from_ref(&after), &mut state);
            let (old, new) = (get(&first, "map"), get(&report, "map"));
            assert_eq!(old.region_slot, new.region_slot);
            assert_eq!(old.cities, new.cities);
            assert_eq!(old.great_work_uids, new.great_work_uids);
        }
    }
}

#[test]
fn a_city_added_later_also_follows_from_the_id() {
    let mut state = AllocationState::default();
    let mut small = with_id("map", "poznan");
    small.cities.pop();
    run(&[small], &mut state);
    let report = run(&[with_id("map", "poznan")], &mut state);
    assert_eq!(uids(get(&report, "map")), UIDS);
}

#[test]
fn a_new_map_with_a_number_of_another_map_is_refused_and_changes_nothing() {
    // The same id in two maps gives the same numbers. The other map may be switched off.
    let mut state = AllocationState::default();
    run(&[with_id("map", "poznan")], &mut state);
    for requests in [
        vec![with_id("copy", "poznan")],
        vec![with_id("copy", "poznan"), with_id("map", "poznan")],
    ] {
        let report = allocate_regions(&requests, &state);
        let conflict = failure(&report, get(&report, "copy"));
        assert_eq!(conflict.id(), "map-id");
        assert!(conflict.resolution.contains("which 'map' already has"));
        assert_eq!(state.apply(&report), state);
        if requests.len() == 2 {
            assert_eq!(uids(get(&report, "map")), UIDS);
        }
    }
    // Every single number counts, also a Great Work's.
    for uid in UIDS {
        let state = AllocationState {
            city_uids: BTreeMap::from([("x/y".to_string(), uid)]),
            ..AllocationState::default()
        };
        let report = allocate_regions(&[with_id("map", "poznan")], &state);
        match &failure(&report, get(&report, "map")).kind {
            ConflictKind::MapId { value, .. } => assert_eq!(*value, uid),
            kind => panic!("{kind:?}"),
        }
    }
}
