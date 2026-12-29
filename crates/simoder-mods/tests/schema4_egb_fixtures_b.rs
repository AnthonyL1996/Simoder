#![forbid(unsafe_code)]

//! Fixture B region and city unit tables: one six-city component
//! three attached Great Works, cluster markers, pair markers for all 15 city pairs and Tier C2 links.

mod common;

use common::egb_assert::*;
use common::egb_fixtures::*;
use simoder_mods::schema4::{
    IDENTITY_ROTATION, REGION_UNIT_MAP_HALF, SCHEMATIC_UNIT_Z, UNIT_FLAG_SCALE, UnitOptions,
    UnitTable, build_regional_egb,
};

#[test]
fn fixture_b_region_and_city_units_minimal_and_full() {
    let minimal = build_regional_egb(&fixture_b(UnitOptions::minimal())).unwrap();
    let table = UnitTable::parse(&minimal.region.unit_table).unwrap();
    // 6 plot anchors + 3 GW sites + 6 GW aux + 12 plot aux = 27 units.
    assert_eq!(table.units.len(), 27);
    assert_eq!(table.next_uid(), 0x534D_001B);
    assert_unique_uids(&table);
    let plot_aux_z = Z + 800.0;
    for (index, &[x, y]) in ORIGINS_B.iter().enumerate() {
        let unit = &table.units[index];
        assert_eq!(unit.id, 0x8C9C_3F0F, "plot anchor family");
        assert_eq!(unit.position, [x, y, Z]);
        assert_eq!(unit.rotation, IDENTITY_ROTATION);
        assert_eq!(unit.uid, CITY_UID_BASE + index as u32);
        assert_eq!(unit.site_uid(), None);
        // Fixture B cities are 8 km (box half 4096): the region-view plot anchor carries scale 4.0.
        assert_eq!(unit.flags, 14 | UNIT_FLAG_SCALE);
        assert_eq!(unit.scale, 4.0);
        assert_eq!(unit.control16, [0, 0, 0xFFFF_FFFF, 0]);
        assert_eq!(unit.bins.len(), 22, "retail anchor 22-bin table");
        assert_map_xy(unit, REGION_UNIT_MAP_HALF);
    }
    for (work_index, &[x, y]) in WORKS_B.iter().enumerate() {
        let base = 6 + 3 * work_index;
        assert_eq!(table.units[base].id, 0x0EAA_3965);
        assert_eq!(table.units[base + 1].id, 0xDA9F_C2BA);
        assert_eq!(table.units[base + 2].id, 0xDA9F_C2BA);
        for unit in &table.units[base..base + 3] {
            assert_eq!(unit.position, [x, y, Z]);
            assert_eq!(unit.rotation, IDENTITY_ROTATION);
            assert_eq!(unit.site_uid(), None);
            assert_map_xy(unit, REGION_UNIT_MAP_HALF);
        }
        assert_eq!(table.units[base].uid, CITY_UID_BASE + 6 + work_index as u32);
    }
    for (city_index, &[x, y]) in ORIGINS_B.iter().enumerate() {
        let south = &table.units[15 + 2 * city_index];
        let north = &table.units[16 + 2 * city_index];
        assert_eq!(south.id, 0x752D_7FDD, "south plot aux family");
        assert_eq!(north.id, 0x133D_5E11, "north plot aux family");
        assert_eq!(south.position, [x, y - 4000.0, plot_aux_z]);
        assert_eq!(north.position, [x, y + 4000.0, plot_aux_z]);
        for unit in [south, north] {
            assert_eq!(unit.rotation, IDENTITY_ROTATION);
            assert_eq!(unit.flags, 14);
            assert_eq!(unit.control16, [0, 0, 0xFFFF_FFFF, 3]);
            assert!(unit.bins.is_empty());
            assert_eq!(unit.connections, vec![city_index as u32]);
            assert_eq!(unit.site_uid(), None);
            assert_map_xy(unit, REGION_UNIT_MAP_HALF);
        }
    }
    let uids: Vec<u32> = table.units.iter().map(|unit| unit.uid).collect();
    assert_eq!(
        uids,
        vec![
            0x534D_0000,
            0x534D_0001,
            0x534D_0002,
            0x534D_0003,
            0x534D_0004,
            0x534D_0005,
            0x534D_0006,
            0x534D_0009,
            0x534D_000A,
            0x534D_0007,
            0x534D_000B,
            0x534D_000C,
            0x534D_0008,
            0x534D_000D,
            0x534D_000E,
            0x534D_000F,
            0x534D_0010,
            0x534D_0011,
            0x534D_0012,
            0x534D_0013,
            0x534D_0014,
            0x534D_0015,
            0x534D_0016,
            0x534D_0017,
            0x534D_0018,
            0x534D_0019,
            0x534D_001A,
        ]
    );
    let conns: Vec<Vec<u32>> = table
        .units
        .iter()
        .map(|unit| unit.connections.clone())
        .collect();
    assert_eq!(
        conns,
        vec![
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 20],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 23, 24],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14, 25, 26],
            vec![7, 8, 0, 1, 2, 3, 4, 5],
            vec![0, 6],
            vec![1, 6],
            vec![10, 11, 0, 1, 2, 3, 4, 5],
            vec![0, 9],
            vec![1, 9],
            vec![13, 14, 0, 1, 2, 3, 4, 5],
            vec![0, 12],
            vec![1, 12],
            vec![0],
            vec![0],
            vec![1],
            vec![1],
            vec![2],
            vec![2],
            vec![3],
            vec![3],
            vec![4],
            vec![4],
            vec![5],
            vec![5],
        ]
    );
    // One six-city component: all 15 pairs get two pair markers after the minimal units.
    let full = build_regional_egb(&fixture_b(UnitOptions::full())).unwrap();
    let full_table = UnitTable::parse(&full.region.unit_table).unwrap();
    assert_eq!(full_table.units.len(), 27 + 30);
    assert_eq!(full.region.next_uid, 0x534D_001B + 30);
    let mut slot = 27u32;
    let mut own_markers = vec![Vec::new(); 6];
    for first in 0..6usize {
        for second in first + 1..6 {
            for (offset, (from, to)) in [(first, second), (second, first)].into_iter().enumerate() {
                let marker = &full_table.units[slot as usize];
                let family = (((first ^ second) + 4) % 8) as u32;
                assert_eq!(marker.id, 0x9822_2E38 + (family ^ 1), "{from} -> {to}");
                let twin = if offset == 0 { slot + 1 } else { slot - 1 };
                assert_eq!(marker.connections, vec![from as u32, twin]);
                own_markers[from].push(slot);
                slot += 1;
            }
        }
    }
    for (city, own) in own_markers.iter_mut().enumerate() {
        own.sort_unstable();
        let connections = &full_table.units[city].connections;
        assert_eq!(connections[..11], conns[city][..]);
        let mut listed = connections[11..].to_vec();
        listed.sort_unstable();
        assert_eq!(&listed, own, "city {city} lists its own markers only");
    }
    let attached_b: [&[usize]; 6] = [&[0, 1, 2]; 6];
    for city_index in 0..6 {
        let table = UnitTable::parse(
            &minimal.cities[city_index]
                .as_ref()
                .expect("city tail")
                .unit_table,
        )
        .unwrap();
        assert_city_core(
            &table,
            city_index,
            &ORIGINS_B,
            &WORKS_B,
            attached_b[city_index],
            PORTAL_ROTATION_B[city_index],
            MARKER_LOCAL_B[city_index],
            PARTNERS[city_index],
            None,
            &[0; 6],
            0.0, // the ring road runs along the border
            0x534D_0019,
        );
    }
    assert!(
        minimal
            .cities
            .iter()
            .all(|city| city.as_ref().expect("tail").unit_count == 25)
    );
    for city_index in 0..6 {
        let table = UnitTable::parse(
            &full.cities[city_index]
                .as_ref()
                .expect("city tail")
                .unit_table,
        )
        .unwrap();
        assert_city_core(
            &table,
            city_index,
            &ORIGINS_B,
            &WORKS_B,
            attached_b[city_index],
            PORTAL_ROTATION_B[city_index],
            MARKER_LOCAL_B[city_index],
            PARTNERS[city_index],
            Some(&LINK_IDS[city_index]),
            &[0; 6],
            0.0,
            0x534D_002D,
        );
    }
    assert!(
        full.cities
            .iter()
            .all(|city| city.as_ref().expect("tail").unit_count == 45)
    );
    // Explicit T1 (top-left) link targets/positions: T3, B1, B2, B3 at 10% offsets.
    let t1 = UnitTable::parse(&full.cities[0].as_ref().expect("tail").unit_table).unwrap();
    assert_eq!(t1.units[18].id, 0x4109_A3CD);
    assert_eq!(
        t1.units[18].site_uid(),
        Some(CITY_UID_BASE + 1),
        "T1 partner is T2"
    );
    let expected_t1 = [
        (
            0x4109_A3CE,
            [1638.4, 0.0, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 2,
        ),
        (
            0x4109_A3CF,
            [0.0, -1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 3,
        ),
        (
            0x4109_A3C8,
            [819.2, -1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 4,
        ),
        (
            0x4109_A3C9,
            [1638.4, -1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 5,
        ),
    ];
    for (offset, &(id, position, site)) in expected_t1.iter().enumerate() {
        let base = 23 + 5 * offset;
        let link = &t1.units[base];
        assert_eq!(link.id, id);
        assert_eq!(link.position, position);
        assert_eq!(link.site_uid(), Some(site));
        assert_eq!(
            link.connections,
            vec![
                (base + 1) as u32,
                (base + 2) as u32,
                (base + 3) as u32,
                (base + 4) as u32
            ]
        );
    }
    assert_eq!(t1.units[39].connections, vec![38]);
    // Explicit B3 (bottom-right): partner is B2; targets T1, T2, T3, B1.
    let b3 = UnitTable::parse(&full.cities[5].as_ref().expect("tail").unit_table).unwrap();
    assert_eq!(
        b3.units[18].site_uid(),
        Some(CITY_UID_BASE + 4),
        "B3 partner is B2"
    );
    let expected_b3 = [
        (
            0x4109_A3C9,
            [-1638.4, 1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE,
        ),
        (
            0x4109_A3C8,
            [-819.2, 1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 1,
        ),
        (
            0x4109_A3CB,
            [0.0, 1638.4, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 2,
        ),
        (
            0x4109_A3CA,
            [-1638.4, 0.0, SCHEMATIC_UNIT_Z],
            CITY_UID_BASE + 3,
        ),
    ];
    for (offset, &(id, position, site)) in expected_b3.iter().enumerate() {
        let link = &b3.units[23 + 5 * offset];
        assert_eq!(link.id, id);
        assert_eq!(link.position, position);
        assert_eq!(link.site_uid(), Some(site));
    }
}
