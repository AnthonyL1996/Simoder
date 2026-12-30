//! Thematic Schema 4 allocation tests: numbers that follow from the names of a map.

use super::*;

/// Slot and uids of the region `map`, calculated outside this code.
const SLOT: u32 = 19_276;
const UIDS: [u32; 4] = [167_022, 476_365, 168_909, 952_534];

/// Map with two cities and two Great Works.
fn map(region: &str) -> RegionAllocationRequest {
    let cities = [("a", 2048), ("b", 4096)];
    request_with_works(&format!("mod.{region}"), region, &cities, 2)
}

fn get<'a>(report: &'a RegionFrameworkReport, region: &str) -> &'a AllocatedRegion {
    let mut found = report.regions.iter().filter(|map| map.region == region);
    let map = found.next().expect("map");
    assert!(map.active && found.next().is_none());
    map
}

fn uids(region: &AllocatedRegion) -> Vec<u32> {
    let cities = region.cities.iter().map(|city| city.city_uid);
    cities.chain(region.great_work_uids.clone()).collect()
}

/// One run: allocate and store.
fn run(requests: &[RegionAllocationRequest], state: &mut AllocationState) -> RegionFrameworkReport {
    let report = allocate_regions(requests, state);
    assert!(report.conflicts.is_empty(), "{:?}", report.conflicts);
    *state = state.apply(&report);
    report
}

/// Whether `map` has the numbers that its name gives.
fn assert_by_name(map: &AllocatedRegion) {
    assert!(map.numbered_by_name);
    assert_eq!(map.region_slot, Some(SLOT));
    assert_eq!(uids(map), UIDS);
    for city in &map.cities {
        assert_eq!(city.environment, NAME_ENVIRONMENT_BASE + city.city_uid);
        assert_eq!(city.box_slot, city.city_uid);
    }
}

#[test]
fn a_map_gets_the_same_numbers_on_every_pc() {
    // Other maps, their order and the folder name of the mod make no difference. The numbers are
    // written out here because changing the calculation would renumber every map.
    let mut renamed = map("map");
    renamed.mod_id = "mod.map (1)".to_string();
    for requests in [
        vec![map("map")],
        vec![map("other"), map("map")],
        vec![map("map"), map("other")],
        vec![map("other"), renamed],
    ] {
        let mut state = AllocationState::default();
        for _ in 0..2 {
            assert_by_name(get(&run(&requests, &mut state), "map"));
        }
    }
}

#[test]
fn a_city_added_later_also_follows_from_the_names() {
    for index in 0..2 {
        let mut state = AllocationState::default();
        let mut small = map("map");
        small.cities.remove(index);
        run(&[small], &mut state);
        assert_by_name(get(&run(&[map("map")], &mut state), "map"));
    }
}

#[test]
fn a_map_that_was_numbered_locally_keeps_its_numbers() {
    let mut state = AllocationState {
        region_slots: BTreeMap::from([("map".to_string(), 15)]),
        environments: BTreeMap::from([("map/a".to_string(), SIMODER_ENVIRONMENT_BASE)]),
        city_uids: BTreeMap::from([("map/a".to_string(), 1026)]),
        box_slots: BTreeMap::from([("map/a".to_string(), FIRST_CUSTOM_BOX_SLOT)]),
    };
    for _ in 0..2 {
        // City b is new and joins the local numbers.
        let report = run(&[map("map")], &mut state);
        let map = get(&report, "map");
        assert!(!map.numbered_by_name);
        assert_eq!(map.region_slot, Some(15));
        assert_eq!(uids(map), [1026, 1027, 1028, 1029]);
    }
}

#[test]
fn a_new_map_gets_local_numbers_when_one_of_its_own_is_in_use() {
    let used = |uid: u32| BTreeMap::from([("x/y".to_string(), uid)]);
    let mut states: Vec<AllocationState> = UIDS
        .iter()
        .map(|&uid| AllocationState {
            city_uids: used(uid),
            ..AllocationState::default()
        })
        .collect();
    states.push(AllocationState {
        region_slots: BTreeMap::from([("x".to_string(), SLOT)]),
        ..AllocationState::default()
    });
    states.push(AllocationState {
        environments: used(NAME_ENVIRONMENT_BASE + UIDS[0]),
        ..AllocationState::default()
    });
    for mut state in states {
        let before = state.clone();
        let first = run(&[map("map")], &mut state);
        assert!(!get(&first, "map").numbered_by_name);
        assert_eq!(uids(get(&first, "map")), [1026, 1027, 1028, 1029]);
        assert_eq!(get(&first, "map").region_slot, Some(15));
        // It keeps them, also when the other map is forgotten.
        for (pins, old) in [
            (&mut state.region_slots, &before.region_slots),
            (&mut state.environments, &before.environments),
            (&mut state.city_uids, &before.city_uids),
        ] {
            pins.retain(|key, _| !old.contains_key(key));
        }
        assert_eq!(run(&[map("map")], &mut state).regions, first.regions);
    }
}

#[test]
fn a_city_named_like_a_great_work_pin_gets_local_numbers() {
    let request = request_with_works("mod.map", "map", &[("great-work.0", 2048)], 1);
    let mut state = AllocationState::default();
    for _ in 0..2 {
        let report = run(std::slice::from_ref(&request), &mut state);
        assert!(!get(&report, "map").numbered_by_name);
        assert_eq!(uids(get(&report, "map")), [1026, 1027]);
    }
}
