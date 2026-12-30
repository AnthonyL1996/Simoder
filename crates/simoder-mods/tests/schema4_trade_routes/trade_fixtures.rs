//! Thematic trade routing table tests: trade fixtures.

use super::*;
use common::symbols::property_id;
use flate2::read::GzDecoder;
use simoder_mods::schema4::{
    RegionCityPlacement, SHARED_PLOT_ANCHOR_ID, SparseUnitTable, UnitGraphInput, UnitOptions,
    decode_state_prefix, is_pair_marker_id, region_unit_table, route_unit_uids_from_unit_table,
};
use std::io::Read as _;

/// Decompress `region.state` from a synthesis plan and return its parsed unit table and encoded
/// unit-table tail slice.
fn plan_region_unit_table(plan: &simoder_mods::schema4::SynthesisPlan) -> (SparseUnitTable, Vec<u8>) {
    let entry = plan
        .entries
        .iter()
        .find(|entry| entry.role() == "region.state")
        .expect("region.state entry");
    let mut raw = Vec::new();
    GzDecoder::new(entry.data.as_slice())
        .read_to_end(&mut raw)
        .expect("decompress region.state");
    let (_, _, offset) = decode_state_prefix(&raw).expect("decode region.state prefix");
    let (sparse, consumed) =
        SparseUnitTable::parse_prefix(&raw[offset..]).expect("parse region unit table");
    (sparse, raw[offset..offset + consumed].to_vec())
}

/// Build `marker_uid -> (target_city_uid, partner_city_uid)` from a region unit table for strict
/// direction verification in trade-route tests.
fn marker_endpoints(sparse: &SparseUnitTable) -> BTreeMap<u32, (u32, u32)> {
    let by_slot: BTreeMap<u32, &simoder_mods::schema4::UnitRecord> = sparse
        .slots
        .iter()
        .copied()
        .zip(sparse.table.units.iter())
        .collect();
    let anchor_of = |record: &simoder_mods::schema4::UnitRecord| -> u32 {
        record
            .connections
            .iter()
            .find_map(|slot| {
                let unit = by_slot.get(slot)?;
                (unit.id == SHARED_PLOT_ANCHOR_ID).then_some(unit.uid)
            })
            .expect("marker connected to plot anchor")
    };
    let mut out = BTreeMap::new();
    for record in &sparse.table.units {
        if !is_pair_marker_id(record.id) {
            continue;
        }
        let target = anchor_of(record);
        let partner = record
            .connections
            .iter()
            .find_map(|slot| {
                let twin = by_slot.get(slot)?;
                (twin.id == record.id && twin.uid != record.uid).then(|| anchor_of(twin))
            })
            .expect("marker connected to twin");
        assert!(out.insert(record.uid, (target, partner)).is_none());
    }
    out
}

#[test]
fn fixture_a1_all_pairs_routes_match_caspiar_shape_and_decode_from_package() {
    let routes_key = property_id("prop.binding.routes");
    let dir = fixture_a_mod("[trade]\nmode = \"auto\"\npairScope = \"all\"\n");
    let region = only_region(dir.path());
    let spec = region.trade_routes.as_ref().expect("trade spec");
    assert_eq!(spec.mode, TradeMode::Auto);
    assert_eq!(spec.pair_scope, PairScope::All);
    let (routes_tgi, bytes, table, plan) = routed_plan(&dir);
    let retail = RetailTemplate::for_region(REGION);
    assert_eq!(routes_tgi, retail.routes());

    // The `prop.binding.routes` property still points at the same routes TGI.
    let binding_bytes = plan
        .entries
        .iter()
        .find(|entry| entry.role() == "region.template-binding")
        .expect("binding entry")
        .data
        .clone();
    let binding = simoder_formats::PropertyFile::parse(&binding_bytes).expect("binding parse");
    let Some(simoder_formats::Kind::Scalar(simoder_formats::Value::Key(key))) =
        binding.get(routes_key).map(|property| &property.kind)
    else {
        panic!("prop.binding.routes binding key");
    };
    assert_eq!(
        Tgi {
            type_id: key.type_id,
            group: key.group,
            instance: key.instance,
        },
        routes_tgi,
        "prop.binding.routes must resolve to the region.routes TGI"
    );

    // Decode the routes entry from the built DBPF package bytes too: same table, big-endian.
    let built_package = plan.package_bytes().expect("package bytes");
    let package = MemoryPackage::parse(&built_package).expect("package parse");
    let package_entry = package
        .entries()
        .iter()
        .find(|entry| {
            entry.id.type_id == routes_tgi.type_id
                && entry.id.group == routes_tgi.group
                && entry.id.instance == routes_tgi.instance
        })
        .expect("routes entry in package");
    let package_bytes = package.read_raw(package_entry).expect("routes payload");
    assert_eq!(package_bytes, bytes.as_slice());
    assert_eq!(
        decode_trade_routes(package_bytes).expect("package routes decode"),
        table
    );

    // Caspiar-shaped counts: 50 first rows / 56 second rows; length 12 + 50*16 + 56*20 = 1932.
    assert_eq!(table.first.len(), 50);
    assert_eq!(table.second.len(), 56);
    assert_eq!(bytes.len(), 12 + 50 * 16 + 56 * 20);
    assert_eq!(&bytes[..8], &[0, 0, 0, 0, 0, 0, 0, 50]);

    let names = ["a1", "a2", "b1", "b2", "c1", "c2"];
    let uids = city_uids(&names);
    let uid = |name: &str| uids[name];
    let gw1 = great_work_site_uid(REGION_VIEW_BOX_UID_BASE, 6, 0).expect("default GW1 uid");
    let gw2 = great_work_site_uid(REGION_VIEW_BOX_UID_BASE, 6, 1).expect("default GW2 uid");
    let start = REGION_VIEW_BOX_UID_BASE + 6 + 2; // first city uid + cities + GWs = Caspiar 1034

    // First rows: self (city order).
    for (index, name) in names.iter().enumerate() {
        assert_eq!(
            table.first[index],
            [uid(name), uid(name), TRADE_SELF_ID, uid(name)],
            "self row {name}"
        );
    }
    // D rows: GW order, road-connected cities ascending (b1,b2 -> GW1; c1,c2 -> GW2).
    assert_eq!(
        &table.first[6..10],
        &[
            [gw1, gw1, TRADE_GREAT_WORK_ID, uid("b1")],
            [gw1, gw1, TRADE_GREAT_WORK_ID, uid("b2")],
            [gw2, gw2, TRADE_GREAT_WORK_ID, uid("c1")],
            [gw2, gw2, TRADE_GREAT_WORK_ID, uid("c2")],
        ]
    );
    let (_, unit_table_bytes) = plan_region_unit_table(&plan);
    let route_uids = route_unit_uids_from_unit_table(&unit_table_bytes);
    let pair_marker_uids = &route_uids.pair_markers;
    let mut reserved: BTreeSet<u32> = pair_marker_uids.values().copied().collect();
    reserved.extend(route_uids.route_controllers.values().copied());
    reserved.extend(route_uids.region_group_aux.values().copied());
    assert_eq!(pair_marker_uids.len(), 6, "3 connected cluster pairs x 2 markers");
    let mut next_alloc = start;
    let mut alloc = || {
        while reserved.contains(&next_alloc) {
            next_alloc += 1;
        }
        let uid = next_alloc;
        next_alloc += 1;
        uid
    };
    // A rows: one per city, using route controllers when present or sequential allocator UIDs.
    let expected_a: Vec<u32> = names
        .iter()
        .map(|name| {
            route_uids
                .route_controllers
                .get(&uid(name))
                .copied()
                .unwrap_or_else(&mut alloc)
        })
        .collect();
    for (index, name) in names.iter().enumerate() {
        let row = expected_a[index];
        assert_eq!(
            table.first[10 + index],
            [row, row, TRADE_REGION_LINK_ID, uid(name)],
            "A row {name}"
        );
    }
    // B rows: rounds ascending; within a round pairs in city-index order; 2 rows per pair.
    // Connected pairs bind real region pair-marker UIDs; disconnected pairs fall back to the
    // sequential allocator (skipping reserved pair-marker UIDs).
    let mut expected_b: Vec<[u32; 4]> = Vec::new();
    let mut expected_b_pairs: Vec<(u32, usize, usize, u32, u32)> = Vec::new();
    for round in 1..=8_u32 {
        let trade_id = trade_pair_id(round).unwrap();
        for first in 0..6_usize {
            for second in first + 1..6_usize {
                if trade_pair_round(first, second) != round {
                    continue;
                }
                let first_uid = uid(names[first]);
                let second_uid = uid(names[second]);
                let row_first = pair_marker_uids
                    .get(&(first_uid, second_uid))
                    .copied()
                    .unwrap_or_else(&mut alloc);
                let row_second = pair_marker_uids
                    .get(&(second_uid, first_uid))
                    .copied()
                    .unwrap_or_else(&mut alloc);
                expected_b.push([row_first, row_first, trade_id, first_uid]);
                expected_b_pairs.push((trade_id, first, second, row_first, row_second));
                expected_b.push([row_second, row_second, trade_id, second_uid]);
            }
        }
    }
    assert_eq!(expected_b.len(), 30);
    assert_eq!(&table.first[16..46], expected_b.as_slice());
    // Caspiar grouping: B1 = the three within-cluster pairs; B2..B7 = the cross pairs.
    let b1_pairs: Vec<(usize, usize)> = expected_b_pairs
        .iter()
        .filter(|(trade, ..)| *trade == TRADE_PAIR_IDS[0])
        .map(|(_, first, second, ..)| (*first, *second))
        .collect();
    assert_eq!(b1_pairs, vec![(0, 1), (2, 3), (4, 5)]);
    let mut b2_pairs: Vec<(usize, usize)> = expected_b_pairs
        .iter()
        .filter(|(trade, ..)| *trade == TRADE_PAIR_IDS[1])
        .map(|(_, first, second, ..)| (*first, *second))
        .collect();
    b2_pairs.sort_unstable();
    assert_eq!(b2_pairs, vec![(0, 2), (1, 3)]);
    let pair_trade: BTreeMap<(u32, u32), u32> = expected_b_pairs
        .iter()
        .flat_map(|(trade, first, second, row_first, row_second)| {
            [
                ((uid(names[*first]), uid(names[*second])), *trade),
                ((uid(names[*second]), uid(names[*first])), *trade),
            ]
            .into_iter()
            .chain(std::iter::once(((*row_first, *row_second), *trade)))
        })
        .collect();
    let _ = pair_trade;
    // E rows: over the cities connected to at least one GW (b1,b2,c1,c2).
    let expected_e: Vec<u32> = ["b1", "b2", "c1", "c2"]
        .iter()
        .map(|name| {
            route_uids
                .region_group_aux
                .get(&uid(name))
                .copied()
                .unwrap_or_else(&mut alloc)
        })
        .collect();
    for (offset, name) in ["b1", "b2", "c1", "c2"].iter().enumerate() {
        let row = expected_e[offset];
        assert_eq!(
            table.first[46 + offset],
            [row, row, TRADE_REGION_GROUP_ID, uid(name)],
            "E row {name}"
        );
    }

    // Second rows: city order, trade id ascending. Check the per-city trade-id sequence.
    let expected_trade_sequence = |city: &str| -> Vec<u32> {
        let mut ids = vec![2, TRADE_REGION_LINK_ID];
        let mut b_ids: Vec<u32> = expected_b_pairs
            .iter()
            .filter(|(_, first, second, ..)| names[*first] == city || names[*second] == city)
            .map(|(trade, ..)| *trade)
            .collect();
        b_ids.sort_unstable();
        ids.extend(b_ids);
        ids.push(TRADE_SELF_ID);
        if matches!(city, "b1" | "b2" | "c1" | "c2") {
            ids.push(TRADE_GREAT_WORK_ID);
            ids.push(TRADE_REGION_GROUP_ID);
        }
        ids
    };
    let mut cursor = 0_usize;
    for name in names {
        let expected = expected_trade_sequence(name);
        assert_eq!(
            table.second[cursor..cursor + expected.len()]
                .iter()
                .map(|row| row[1])
                .collect::<Vec<_>>(),
            expected,
            "second-row trade-id sequence for {name}"
        );
        for row in &table.second[cursor..cursor + expected.len()] {
            assert_eq!(row[0], uid(name), "sourceSite");
            assert_eq!(row[4], uid(name), "last field equals sourceSite");
        }
        cursor += expected.len();
    }
    assert_eq!(cursor, 56);

    // Spot-check the row links: A, B partner, self-special, D and E rows.
    let second_for = |source: u32, in_trade: u32| -> [u32; 5] {
        *table
            .second
            .iter()
            .find(|row| row[0] == source && row[1] == in_trade)
            .unwrap_or_else(|| panic!("second row for {source}/0x{in_trade:08X}"))
    };
    // a1 self-special resolves to the CCCC self row.
    assert_eq!(
        second_for(uid("a1"), 2),
        [uid("a1"), 2, uid("a1"), TRADE_SELF_ID, uid("a1")]
    );
    // a1 A-row points at its own A row uid; b1 at its own A row uid.
    assert_eq!(second_for(uid("a1"), TRADE_REGION_LINK_ID)[2], expected_a[0]);
    assert_eq!(second_for(uid("b1"), TRADE_REGION_LINK_ID)[2], expected_a[2]);
    // a1-B1 points at a2's real pair marker; b1-B1 at b2's; c2-B1 at c1's.
    assert_eq!(
        second_for(uid("a1"), TRADE_PAIR_IDS[0])[2],
        pair_marker_uids[&(uid("a2"), uid("a1"))]
    );
    assert_eq!(
        second_for(uid("a2"), TRADE_PAIR_IDS[0])[2],
        pair_marker_uids[&(uid("a1"), uid("a2"))]
    );
    assert_eq!(
        second_for(uid("b1"), TRADE_PAIR_IDS[0])[2],
        pair_marker_uids[&(uid("b2"), uid("b1"))]
    );
    assert_eq!(
        second_for(uid("c2"), TRADE_PAIR_IDS[0])[2],
        pair_marker_uids[&(uid("c1"), uid("c2"))]
    );
    // Cross-cluster B2: a1 <-> b1 (no region pair marker, so allocator UIDs).
    let b2_pair = expected_b_pairs
        .iter()
        .find(|(trade, first, second, ..)| *trade == TRADE_PAIR_IDS[1] && *first == 0 && *second == 2)
        .expect("a1 <-> b1 B2 pair");
    assert_eq!(second_for(uid("a1"), TRADE_PAIR_IDS[1])[2], b2_pair.4);
    assert_eq!(second_for(uid("b1"), TRADE_PAIR_IDS[1])[2], b2_pair.3);
    // D rows reference the GW slot uid; E rows reference the city's E row uid.
    assert_eq!(
        second_for(uid("b1"), TRADE_GREAT_WORK_ID),
        [
            uid("b1"),
            TRADE_GREAT_WORK_ID,
            gw1,
            TRADE_GREAT_WORK_ID,
            uid("b1")
        ]
    );
    assert_eq!(
        second_for(uid("b1"), TRADE_REGION_GROUP_ID),
        [
            uid("b1"),
            TRADE_REGION_GROUP_ID,
            expected_e[0],
            TRADE_REGION_GROUP_ID,
            uid("b1")
        ]
    );
    assert_eq!(second_for(uid("c2"), TRADE_REGION_GROUP_ID)[2], expected_e[3]);

    // Row uids: allocated A / disconnected B / E rows plus the 6 real pair-marker UIDs.
    let mut expected_non_site: Vec<u32> = (start..next_alloc).collect();
    expected_non_site.extend(reserved.iter().copied());
    expected_non_site.sort_unstable();
    expected_non_site.dedup();
    let mut allocated: Vec<u32> = table
        .first
        .iter()
        .map(|row| row[1])
        .filter(|row_uid| {
            !uids.values().any(|city_uid| city_uid == row_uid) && *row_uid != gw1 && *row_uid != gw2
        })
        .collect();
    allocated.sort_unstable();
    assert_eq!(allocated, expected_non_site);

    // The table validates against the resolved sites and connectivity.
    let city_set: BTreeSet<u32> = uids.values().copied().collect();
    let mut gw_map: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    gw_map.insert(gw1, [uid("b1"), uid("b2")].into_iter().collect());
    gw_map.insert(gw2, [uid("c1"), uid("c2")].into_iter().collect());
    validate_trade_rows(&table, &city_set, &gw_map).expect("generated A1 table validates");
}

#[test]
fn fixture_a2_connected_pairs_match_explicit_authoring_and_differ_from_a1_only_in_b_rows() {
    let auto_dir = fixture_a_mod("[trade]\nmode = \"auto\"\npairScope = \"connected\"\n");
    let (_, auto_bytes, auto_table, auto_plan) = routed_plan(&auto_dir);
    let (_, auto_unit_table_bytes) = plan_region_unit_table(&auto_plan);
    let auto_route_uids = route_unit_uids_from_unit_table(&auto_unit_table_bytes);
    let auto_marker_uids = &auto_route_uids.pair_markers;
    assert_eq!(auto_table.first.len(), 26);
    assert_eq!(auto_table.second.len(), 32);
    assert_eq!(auto_bytes.len(), 12 + 26 * 16 + 32 * 20);

    // Explicit equivalent: default self/region sites (all cities); B1 = the three within-cluster
    // pairs; GW1 -> b1,b2; GW2 -> c1,c2; E over b1,b2,c1,c2.
    let explicit = "[[trade.pairGroups]]
tradeId = 0xB1111112
pairs = [[\"a1\", \"a2\"], [\"b1\", \"b2\"], [\"c1\", \"c2\"]]

[[trade.greatWorkLinks]]
work = \"gw1\"
cities = [\"b1\", \"b2\"]

[[trade.greatWorkLinks]]
work = \"gw2\"
cities = [\"c1\", \"c2\"]

[[trade.regionGroups]]
cities = [\"b1\", \"b2\", \"c1\", \"c2\"]
";
    let explicit_routes = format!("{FIXTURE_A_ROADS}\n[trade]\nmode = \"explicit\"\n\n{explicit}");
    let explicit_dir = write_mod(
        &region_32km(REGION, &FIXTURE_A_CITIES, FIXTURE_A_GREAT_WORKS),
        &FIXTURE_A_CITIES,
        Some(&explicit_routes),
    );
    let (_, _, explicit_table, _) = routed_plan(&explicit_dir);
    assert_eq!(
        explicit_table, auto_table,
        "explicit authoring and auto pairScope=connected produce identical rows"
    );

    // A2 keeps the A1 self, D and A rows; B rows only B1 (the 3 cluster pairs); E unchanged.
    let a1_dir = fixture_a_mod("[trade]\nmode = \"auto\"\npairScope = \"all\"\n");
    let (_, _, a1_table, _) = routed_plan(&a1_dir);
    assert_eq!(
        &auto_table.first[..10],
        &a1_table.first[..10],
        "self + D rows match A1"
    );
    assert_eq!(
        &auto_table.first[10..16],
        &a1_table.first[10..16],
        "A rows match A1"
    );
    let b_rows: Vec<&[u32; 4]> = auto_table.first[16..22].iter().collect();
    assert_eq!(b_rows.len(), 6, "3 pairs x 2 first rows");
    assert!(
        b_rows.iter().all(|row| row[2] == TRADE_PAIR_IDS[0]),
        "only B1"
    );
    let counter = [
        ("a1", 0),
        ("a2", 1),
        ("b1", 2),
        ("b2", 3),
        ("c1", 4),
        ("c2", 5),
    ];
    let uids = city_uids(&counter.map(|(name, _)| name));
    let expected_pairs = [(0, 1), (2, 3), (4, 5)];
    for (pair_index, (first, second)) in expected_pairs.iter().enumerate() {
        let first_uid = uids[counter[*first].0];
        let second_uid = uids[counter[*second].0];
        let first_marker = auto_marker_uids[&(first_uid, second_uid)];
        let second_marker = auto_marker_uids[&(second_uid, first_uid)];
        assert_eq!(
            auto_table.first[16 + pair_index * 2],
            [first_marker, first_marker, TRADE_PAIR_IDS[0], first_uid]
        );
        assert_eq!(
            auto_table.first[17 + pair_index * 2],
            [second_marker, second_marker, TRADE_PAIR_IDS[0], second_uid]
        );
    }
    // E rows use real 0xDA9FC2BA Great-Work aux UIDs for b1,b2,c1,c2.
    assert_eq!(
        auto_table.first[22..26]
            .iter()
            .map(|row| (row[2], row[3]))
            .collect::<Vec<_>>(),
        vec![
            (TRADE_REGION_GROUP_ID, uids["b1"]),
            (TRADE_REGION_GROUP_ID, uids["b2"]),
            (TRADE_REGION_GROUP_ID, uids["c1"]),
            (TRADE_REGION_GROUP_ID, uids["c2"]),
        ]
    );
    assert_eq!(
        auto_table.first[22..26]
            .iter()
            .map(|row| row[1])
            .collect::<Vec<_>>(),
        vec![
            auto_route_uids.region_group_aux[&uids["b1"]],
            auto_route_uids.region_group_aux[&uids["b2"]],
            auto_route_uids.region_group_aux[&uids["c1"]],
            auto_route_uids.region_group_aux[&uids["c2"]],
        ]
    );

    // Validate against connectivity.
    let region = only_region(auto_dir.path());
    let connectivity = &region.roads.as_ref().expect("roads").connectivity;
    let cities: Vec<(String, u32)> = counter
        .iter()
        .map(|(name, _)| ((*name).to_string(), uids[*name]))
        .collect();
    let great_works = &region.map.as_ref().expect("map").great_works;
    let great_work_uids =
        great_work_site_uids(REGION_VIEW_BOX_UID_BASE, 6, 2).expect("default Great Work site uids");
    let rebuilt = build_trade_table(
        region.trade_routes.as_ref().expect("spec"),
        &cities,
        great_works,
        &great_work_uids,
        Some(connectivity),
        &auto_route_uids,
    )
    .expect("rebuild table");
    assert_eq!(rebuilt, auto_table);
}

#[test]
fn fixture_b_routes_give_every_city_its_nearest_great_work_and_b2_drops_t2() {
    // Fixture B, all connected: 6 self + 6 D + 6 A + 30 B + 6 E = 54 first rows;
    // 12 self + 6 A + 30 B + 6 D + 6 E = 60 second rows.
    let dir = fixture_b_mod(None, "[trade]\nmode = \"auto\"\n");
    let region = only_region(dir.path());
    let connectivity = &region.roads.as_ref().expect("roads").connectivity;
    assert_eq!(connectivity.component_count(), 1);
    let (_, bytes, table, _) = routed_plan(&dir);
    assert_eq!(table.first.len(), 54);
    assert_eq!(table.second.len(), 60);
    assert_eq!(bytes.len(), 12 + 54 * 16 + 60 * 20);
    let names = ["b1", "b2", "b3", "t1", "t2", "t3"];
    let uids = city_uids(&names);
    let gw = [
        great_work_site_uid(REGION_VIEW_BOX_UID_BASE, 6, 0).expect("default GW1 uid"),
        great_work_site_uid(REGION_VIEW_BOX_UID_BASE, 6, 1).expect("default GW2 uid"),
        great_work_site_uid(REGION_VIEW_BOX_UID_BASE, 6, 2).expect("default GW3 uid"),
    ];
    // D first rows: each city with its nearest Great Work by road, GW order then city order. The
    // ring meets the chord at its two ends only, so no city is nearest to the middle one.
    let nearest: [&[&str]; 3] = [&["b1", "t1"], &[], &["b2", "b3", "t2", "t3"]];
    let expected: Vec<[u32; 4]> = nearest
        .iter()
        .zip(gw)
        .flat_map(|(cities, work_uid)| {
            cities
                .iter()
                .map(move |name| (work_uid, *name))
        })
        .map(|(work_uid, name)| [work_uid, work_uid, TRADE_GREAT_WORK_ID, uids[name]])
        .collect();
    assert_eq!(table.first[6..12], expected);
    // All 15 unordered pairs are present as B rows, each city has one second D row.
    for name in names {
        let d_rows: Vec<[u32; 5]> = table
            .second
            .iter()
            .copied()
            .filter(|row| row[0] == uids[name] && row[1] == TRADE_GREAT_WORK_ID)
            .collect();
        assert_eq!(d_rows.len(), 1, "{name} has one D second row");
        let own = nearest
            .iter()
            .position(|cities| cities.contains(&name))
            .expect("every city has a Great Work");
        assert_eq!(d_rows[0][2], gw[own], "{name}");
    }
    let b_trades: BTreeSet<u32> = table
        .first
        .iter()
        .filter(|row| {
            row[2] != TRADE_SELF_ID
                && row[2] != TRADE_REGION_LINK_ID
                && row[2] != TRADE_GREAT_WORK_ID
                && row[2] != TRADE_REGION_GROUP_ID
        })
        .map(|row| row[2])
        .collect();
    assert_eq!(
        b_trades,
        TRADE_PAIR_IDS[..7].iter().copied().collect::<BTreeSet<_>>()
    );

    // B2: T2's top spine detached -> T2 has no B, D or E rows; 10 pairs remain.
    let dir = fixture_b_mod(Some((4096.0, 12288.0)), "[trade]\nmode = \"auto\"\n");
    let (_, _, b2_table, _) = routed_plan(&dir);
    assert_eq!(b2_table.first.len(), 42);
    assert_eq!(b2_table.second.len(), 48);
    let t2 = uids["t2"];
    let t2_rows: Vec<[u32; 5]> = b2_table
        .second
        .iter()
        .copied()
        .filter(|row| row[0] == t2)
        .collect();
    // Only T2's own self/region-link rows remain (no B, D or E rows).
    assert_eq!(t2_rows.len(), 3);
    assert!(t2_rows.iter().all(|row| matches!(
        row[1],
        x if x == 2 || x == TRADE_SELF_ID || x == TRADE_REGION_LINK_ID
    )));
    for name in ["b1", "b2", "b3", "t1", "t3"] {
        let d_rows = b2_table
            .second
            .iter()
            .filter(|row| row[0] == uids[name] && row[1] == TRADE_GREAT_WORK_ID)
            .count();
        assert_eq!(d_rows, 1, "{name} keeps its Great Work");
    }
    let d_first = b2_table
        .first
        .iter()
        .filter(|row| row[2] == TRADE_GREAT_WORK_ID)
        .count();
    assert_eq!(d_first, 5, "one Great Work per connected city");
    let e_first = b2_table
        .first
        .iter()
        .filter(|row| row[2] == TRADE_REGION_GROUP_ID)
        .count();
    assert_eq!(e_first, 5, "E excludes detached T2");
    assert!(
        b2_table
            .first
            .iter()
            .filter(|row| row[2] == TRADE_REGION_GROUP_ID)
            .all(|row| row[3] != t2)
    );
}

#[test]
fn pair_routes_bind_real_region_pair_marker_uids_including_shuffled_rebased_8_city_region() {
    // 1. Fixture B (6 connected cities): every B first-row lookupUID/outUID resolves to a real
    //    `0x98222E38..3F` marker connected to `targetSite`'s anchor, and every B second-row outUID
    //    resolves to the twin marker connected to the partner city's anchor.
    let dir = fixture_b_mod(None, "[trade]\nmode = \"auto\"\n");
    let (_, _, table, plan) = routed_plan(&dir);
    let (sparse, _) = plan_region_unit_table(&plan);
    let endpoints = marker_endpoints(&sparse);
    let is_pair_trade = |id: u32| TRADE_PAIR_IDS.contains(&id);

    let b_first: Vec<[u32; 4]> = table
        .first
        .iter()
        .copied()
        .filter(|row| is_pair_trade(row[2]))
        .collect();
    assert_eq!(b_first.len(), 30, "6 cities => 15 pairs x 2 first rows");
    for [lookup, out_uid, trade_id, target_site] in &b_first {
        assert_eq!(lookup, out_uid);
        let (marker_target, marker_partner) = *endpoints
            .get(out_uid)
            .unwrap_or_else(|| panic!("B first row 0x{out_uid:08X} missing pair marker"));
        assert_eq!(marker_target, *target_site, "trade 0x{trade_id:08X}");
        assert_ne!(marker_partner, *target_site);
    }

    let b_second: Vec<[u32; 5]> = table
        .second
        .iter()
        .copied()
        .filter(|row| is_pair_trade(row[1]))
        .collect();
    assert_eq!(b_second.len(), 30, "6 cities => 15 pairs x 2 second rows");
    for [source, in_trade, out_uid, out_trade, source_again] in &b_second {
        assert_eq!(source, source_again);
        assert_eq!(in_trade, out_trade);
        let (marker_target, marker_partner) = *endpoints
            .get(out_uid)
            .unwrap_or_else(|| panic!("B second row 0x{out_uid:08X} missing pair marker"));
        assert_eq!(
            marker_partner, *source,
            "second row from {source} must point at partner's marker"
        );
        assert_ne!(marker_target, *source);
    }

    // 2. 8 connected cities with non-monotonic Poznań-like UIDs and rebased internal unit UIDs.
    let names = [
        "czerwonak",
        "komorniki",
        "lubon",
        "murowana",
        "poznan",
        "suchy-las",
        "swarzedz",
        "tarnowo",
    ];
    let site_uids = [16389, 16384, 16385, 16390, 16386, 16387, 16388, 16391];
    let cities_for_routes: Vec<(String, u32)> = names
        .iter()
        .zip(site_uids)
        .map(|(name, uid)| ((*name).to_string(), uid))
        .collect();
    let placements: Vec<RegionCityPlacement> = site_uids
        .iter()
        .enumerate()
        .map(|(index, &uid)| RegionCityPlacement {
            uid,
            x_meters: (index as f32) * 4096.0,
            y_meters: 0.0,
            anchor_z: -846.0,
            box_half_meters: [2048.0, 2048.0],
            deposit_ratings: None,
        })
        .collect();
    let components = vec![0usize; 8];
    let mut region_units = region_unit_table(&simoder_mods::schema4::RegionUnitInputs {
        cities: &placements,
        great_works: &[],
        graph: UnitGraphInput {
            city_components: &components,
            city_great_works: &[None; 8],
        },
        road_elevation: -846.0,
        options: UnitOptions::full(),
    })
    .expect("8-city region unit table");
    let site_set: BTreeSet<u32> = site_uids.into_iter().collect();
    region_units
        .rebase_internal_uids(0x6000_2600, &site_set)
        .expect("rebase internal uids");
    let encoded_units = region_units.encode();
    let (sparse8, _) = SparseUnitTable::parse_prefix(&encoded_units).expect("parse 8-city units");
    let endpoints8 = marker_endpoints(&sparse8);
    let route_uids8 = route_unit_uids_from_unit_table(&encoded_units);
    assert_eq!(route_uids8.pair_markers.len(), 56, "28 pairs x 2 directions");

    let spec = simoder_mods::schema4::RegionTradeRoutes {
        mode: TradeMode::Auto,
        pair_scope: PairScope::All,
        region_group: simoder_mods::schema4::RegionGroupScope::None,
        self_sites: Vec::new(),
        region_sites: Vec::new(),
        pair_groups: Vec::new(),
        great_work_links: Vec::new(),
        region_groups: Vec::new(),
    };
    let table8 = build_trade_table(&spec, &cities_for_routes, &[], &[], None, &route_uids8)
        .expect("8-city trade table");
    let b_first8: Vec<[u32; 4]> = table8
        .first
        .iter()
        .copied()
        .filter(|row| is_pair_trade(row[2]))
        .collect();
    let b_second8: Vec<[u32; 5]> = table8
        .second
        .iter()
        .copied()
        .filter(|row| is_pair_trade(row[1]))
        .collect();
    assert_eq!(b_first8.len(), 56);
    assert_eq!(b_second8.len(), 56);
    for [lookup, out_uid, _, target_site] in &b_first8 {
        assert_eq!(lookup, out_uid);
        assert!(*out_uid >= 0x6000_2600, "rebased marker UID 0x{out_uid:08X}");
        assert_eq!(endpoints8[out_uid].0, *target_site);
    }
    for [source, in_trade, out_uid, out_trade, source_again] in &b_second8 {
        assert_eq!(source, source_again);
        assert_eq!(in_trade, out_trade);
        assert!(*out_uid >= 0x6000_2600, "rebased marker UID 0x{out_uid:08X}");
        assert_eq!(endpoints8[out_uid].1, *source);
    }
    // Specifically check Poznań (slot 4, uid 16386) <-> Swarzędz (slot 6, uid 16388) => B2.
    let b2_id = trade_pair_id(trade_pair_round(4, 6)).unwrap();
    let poznan_to_swarzedz = b_second8
        .iter()
        .find(|row| row[0] == 16386 && row[1] == b2_id)
        .expect("Poznan -> Swarzedz B2 row");
    assert_eq!(endpoints8[&poznan_to_swarzedz[2]], (16388, 16386));
    let swarzedz_to_poznan = b_second8
        .iter()
        .find(|row| row[0] == 16388 && row[1] == b2_id)
        .expect("Swarzedz -> Poznan B2 row");
    assert_eq!(endpoints8[&swarzedz_to_poznan[2]], (16386, 16388));
}
