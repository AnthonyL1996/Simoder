#![forbid(unsafe_code)]

//! High-level regional EGB synthesis facade for network-authored schemas.
//!
//! [`build_regional_egb`] turns plain placement data — region roads, one portal per city, declared
//! edge markers, cities with bound site uids, Great Works with allocated site uids and the
//! authored `RegionConnectivity` partition — into the deterministic EcoGame tail pieces for the
//! region site-0 state and every city state:
//!
//! - the region state's EcoPathSet (region coordinates) and Tier R1/R2 unit table (plot anchors,
//!   plot auxiliaries, Great-Work site/aux units, optional pair markers);
//! - each synthesized city state's EcoPathSet (region network translated by `-origin`) and city
//!   unit table (CityBoxes, Great-Work proxies/links, relocated RoadPortal, trading hub, local
//!   portals, optional trade links, explicit edge markers).
//!
//! Every city gets a synthesized city tail. A Confluence shared-plot region instead seeds its five
//! city states from the runtime EP1 bootstrap states, so
//! [`build_regional_egb_skipping_city_tails`] builds only the region tail; every city still
//! participates in the welded graph cross-check ([`RoadNetwork::check_connectivity`]), the region
//! EcoPathSet and the regional unit table (plot anchor + plot auxiliaries).
//!
//! The caller assembles full states with [`super::state_tail::encode_region_state_with_tail`] and
//! [`super::state_tail::encode_city_state_with_tail`] (maps/zones/deposit masks stay owned by
//! `plan.rs`), then packages them with `gzip_state`. This module never touches the filesystem,
//! clock, RNG or the authored format DTOs; `plan.rs::regional_egb_for` adapts
//! `RegionSource`/`RegionConnectivity` to [`RegionalEgbInput`] for `plan_region`/`plan_city`.
//!
//! # Pipeline
//!
//! 1. [`RoadNetwork::from_roads`] welds the authored polylines into the region graph.
//! 2. [`RoadNetwork::check_connectivity`] fails closed when the weld-only EGB graph disagrees with
//!    `RegionConnectivity` (missing explicit junction vertices, portal off road, external mismatch).
//! 3. Per synthesized city, [`RoadNetwork::portal_rotation`], [`RoadNetwork::portal_elevation`]
//!    and [`RoadNetwork::edge_marker`] produce the portal/marker transforms and their path-resolved
//!    `z`. [`RoadNetwork::highway_entry`] then puts the highway junction on the city's entry node
//!    and moves the portal unit out along the highway; a road without such a node keeps the
//!    portal and gets [`RoadNetwork::highway_junction`]. The marker box is the city's own half extent
//!    ([`RegionCityPlacement::box_half_meters`], e.g. `[2048, 2048]` for a 4 km city and
//!    `[4096, 4096]` for an 8 km city), so a portal road ending at the city's own border always
//!    yields a marker. A city whose portal road never reaches its box border is a fail-closed
//!    synthesis error (`MissingEdgeMarker`; documented in the format reference, like explicit
//!    junction vertices — format validation does not require border reach).
//! 4. [`region_unit_table`] / [`city_unit_table`] build the unit tables; both are encoded to
//!    `[count, count, 13] + records` and carry `next_uid = max(uid) + 1`.
//!
//! # Integration contract
//!
//! `RegionalEgbInput` fields map directly from the authored format:
//! `cities` <- `RegionSource.cities` + binding uids (`bound[i].city_uid`) and per-city box half
//! extents (`widthMeters / 2`, `heightMeters / 2`); `great_works` <- `map.great_works` with the
//! **binding-owned allocated** `SynthesisBinding::great_work_uids[i]` (allocation reserves them
//! after the region's city uids; `plan.rs` validates them through `bind_great_work_uids`);
//! `roads`/`rail`/`waterways`/`portals`/`edge_markers` <- `RegionRoads`; `connectivity` <- `RegionConnectivity`
//! (`city_components`, `great_work_components`, `city_great_works`, `city_reaches_external`,
//! `great_work_reaches_external`). The plan pipeline (`plan.rs::regional_egb_for`) passes `bound`,
//! `great_work_uids`, per-city box half extents and `UnitOptions::full()`.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::schema4::{
    INTERNAL_UNIT_UID_CITY_OFFSET, MAX_ALLOCATABLE_SITE_UID, is_allocatable_site_uid,
    is_region_internal_unit_uid_base,
};

use super::pathset::PathSetError;
use super::region_units::{
    SHARED_PLOT_ANCHOR_ID, SharedPlotDescriptor, SharedPlotError, is_pair_marker_id,
    shared_plot_region_unit_table,
};
use super::road_network::{
    ConnectivityExpectation, EDGE_MARKER_INSET_METERS, EdgeMarkerLocal, ROAD_PORTAL_ID, RailSpec,
    RoadNetwork, RoadNetworkError, RoadSpec, WaterwaySpec,
};
use super::state::StateError;
use super::state_tail::{HIGHWAY_ENTRY_ID, encode_highway_path_set};
use super::unit_tables::{
    CityUnitInputs, GreatWorkPlacement, RegionCityPlacement, RegionUnitInputs, UnitGraphInput,
    UnitOptions, UnitPlanError, city_unit_table, donor_city_units_for_region_city,
    region_unit_table,
};
use super::units::{SparseUnitTable, UnitError, UnitRecord};

/// One authored RoadPortal, in region-page metres and bound to a city index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionalPortal {
    /// City index in binding order.
    pub city_index: usize,
    /// Portal X in region metres (`city origin + city-local offset`).
    pub x_meters: f64,
    /// Portal Y in region metres.
    pub y_meters: f64,
}

/// One authored region-border edge marker, in region-page metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeMarkerSpec {
    /// Marker X in region metres.
    pub x_meters: f64,
    /// Marker Y in region metres.
    pub y_meters: f64,
}

/// Authored region connectivity summary (`RegionConnectivity`), in binding order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectivitySummary {
    /// Component label per city (`city_component`).
    pub city_components: Vec<usize>,
    /// Component label per Great Work (`great_work_component`); `None` = unattached.
    pub great_work_components: Vec<Option<usize>>,
    /// Great-Work index each city is linked to (`great_work_of_city`); `None` = no link.
    pub city_great_works: Vec<Option<usize>>,
    /// External flag per city (`city_reaches_external`).
    pub city_reaches_external: Vec<bool>,
    /// External flag per Great Work (`great_work_reaches_external`).
    pub great_work_reaches_external: Vec<bool>,
}

/// Complete plain-data input for [`build_regional_egb`].
#[derive(Debug, Clone, PartialEq)]
pub struct RegionalEgbInput {
    /// Region page extent `[width, height]` in metres (e.g. `[32768, 32768]`).
    pub region_extent: [f64; 2],
    /// Region cities in binding order (origin + bound city uid + city box half extents).
    pub cities: Vec<RegionCityPlacement>,
    /// Great Works in binding order (centre + allocated site uid).
    pub great_works: Vec<GreatWorkPlacement>,
    /// Authored road polylines in region metres.
    pub roads: Vec<RoadSpec>,
    /// Authored rail polylines in region metres (additive EcoPathSet paths; require roads).
    pub rail: Vec<RailSpec>,
    /// Authored waterway polylines in region metres (additive EcoPathSet paths; require roads).
    pub waterways: Vec<WaterwaySpec>,
    /// One portal per city (order arbitrary; matched by `city_index`).
    pub portals: Vec<RegionalPortal>,
    /// Authored region-border edge markers in region metres.
    pub edge_markers: Vec<EdgeMarkerSpec>,
    /// Authored road-component partition and external flags.
    pub connectivity: ConnectivitySummary,
    /// Unit tier options. `plan_region`/mount always passes [`UnitOptions::full`] (Tier R2 pair
    /// markers + Tier C2 other-city links); [`UnitOptions::minimal`] leaves both out.
    pub options: UnitOptions,
    /// Default road elevation (`z`) for paths without `zMeters` and ground-level units (Fixtures:
    /// `-846.0`). A RoadPortal's `z` resolves from the attached road path at the portal and a city
    /// edge marker's `z` from its exit-trail path, so both stay on their road when `zMeters` varies.
    /// Region plot anchors use each city's [`RegionCityPlacement::anchor_z`] (city-origin terrain),
    /// while Great-Work site/aux and city ground units keep this road elevation.
    pub road_elevation: f32,
    /// Reserved internal-unit uid block base (region-state sub-block; the city-state sub-block is
    /// `base + INTERNAL_UNIT_UID_CITY_OFFSET`), when the caller binds a region slot.
    ///
    /// `Some(base)` moves every internal unit uid (region auxiliaries/pair markers and city
    /// telemetry/controller/links/portals/markers) into the slot's reserved namespace, keeping it
    /// disjoint from all allocated site uids and from every other region's internal block. `None`
    /// keeps the historical `max(site uid) + 1` allocation, which is for default-binding/library
    /// callers only and collides across adjacent allocated regions.
    pub internal_unit_uid_base: Option<u32>,
}

/// EGB tail pieces for one EcoGame state (units table + path set; header `next_uid`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateEgbTail {
    /// Encoded unit table: `[count, count, 13]` + records.
    pub unit_table: Vec<u8>,
    /// Encoded EcoPathSet v6 container.
    pub path_set: Vec<u8>,
    /// Header `next_uid` (`max(uid) + 1`).
    pub next_uid: u32,
    /// Number of unit records.
    pub unit_count: u32,
}

/// Output of [`build_regional_egb`]: the region site-0 tail and one tail per city in binding order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionalEgbOutput {
    /// Region site-0 state tail pieces.
    pub region: StateEgbTail,
    /// City state tail pieces, indexed like `RegionalEgbInput::cities`: `Some(tail)` for a
    /// synthesized city, `None` when [`build_regional_egb_skipping_city_tails`] skips city tails
    /// (EP1 bootstrap city states carry their own units and path set).
    pub cities: Vec<Option<StateEgbTail>>,
}

/// Facade error.
#[derive(Debug, Error)]
pub enum EgbError {
    /// Road network construction, portal rotation, edge marker or connectivity failure.
    #[error(transparent)]
    RoadNetwork(#[from] RoadNetworkError),
    /// Unit table plan failure.
    #[error(transparent)]
    UnitPlan(#[from] UnitPlanError),
    /// Unit template/record error.
    #[error(transparent)]
    Unit(#[from] UnitError),
    /// Path-set encoding failure.
    #[error(transparent)]
    PathSet(#[from] PathSetError),
    /// Donor highway state-tail encoding failure.
    #[error(transparent)]
    State(#[from] StateError),
    /// The region extent is not finite and positive.
    #[error("region extent {0:?} must be finite and positive")]
    BadRegionExtent([f64; 2]),
    /// The supplied internal-unit uid base is not a reserved, 512-aligned region block start.
    #[error(
        "internal unit uid base 0x{base:08X} is not a reserved 512-aligned internal-unit uid block"
    )]
    BadInternalUnitUidBase {
        /// Supplied region-state internal uid base.
        base: u32,
    },
    /// A site uid falls in the reserved internal-unit namespace, so it cannot coexist with a
    /// reserved internal block.
    #[error(
        "{kind} {index} site uid 0x{uid:08X} is in the reserved internal-unit namespace; site uids must be allocatable (1..=0x{MAX_ALLOCATABLE_SITE_UID:08X})"
    )]
    ReservedSiteUid {
        /// `city` or `great work`.
        kind: &'static str,
        /// Placement index.
        index: usize,
        /// Rejected site uid.
        uid: u32,
    },
    /// A connectivity summary slice has the wrong length.
    #[error("connectivity field {field} has {actual} entries, expected {expected}")]
    ConnectivityLength {
        /// Field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A portal references a city index outside the city list.
    #[error("portal city index {city_index} is out of range for {cities} cities")]
    PortalCityOutOfRange {
        /// Supplied city index.
        city_index: usize,
        /// City count.
        cities: usize,
    },
    /// A city has more than one portal.
    #[error("city {city} has more than one portal")]
    DuplicatePortal {
        /// City index.
        city: usize,
    },
    /// A city has no portal.
    #[error("city {city} has no portal")]
    MissingPortal {
        /// City index.
        city: usize,
    },
    /// A city's portal road does not reach the city box border, so no edge marker can be placed.
    /// This is a fail-closed synthesis check (documented in the format reference); format
    /// validation does not require border reach.
    #[error(
        "city {city} has no road edge-marker placement: its portal road does not reach the city box border"
    )]
    MissingEdgeMarker {
        /// City index.
        city: usize,
    },
    /// The city's portal road has no point on or outside the city box border for the highway
    /// junction.
    #[error("city {city} has no highway-junction placement on its portal road")]
    MissingHighwayJunction {
        /// City index.
        city: usize,
    },
    /// A city box half extent is not finite/positive, or a synthesized city's box is too small
    /// for the marker inset.
    #[error(
        "city {city} box half extents {box_half_meters:?} must be finite and positive, and a synthesized city's box must be greater than {EDGE_MARKER_INSET_METERS} m"
    )]
    BadCityBox {
        /// City index.
        city: usize,
        /// Supplied `[width / 2, height / 2]`.
        box_half_meters: [f32; 2],
    },
    /// A city's portal has no attachable road segment for rotation.
    #[error("city {city} portal has no portal-attachable road segment")]
    PortalRotation {
        /// City index.
        city: usize,
    },
    /// A city coordinate is not finite.
    #[error("city {city} coordinate is not finite")]
    NonFiniteCity {
        /// City index.
        city: usize,
    },
    /// A city plot-anchor height is not finite.
    #[error("city {city} anchor z is not finite")]
    NonFiniteCityAnchorZ {
        /// City index.
        city: usize,
    },
    /// A Great Work coordinate is not finite.
    #[error("Great Work {index} coordinate is not finite")]
    NonFiniteGreatWork {
        /// Great Work index.
        index: usize,
    },
    /// A portal coordinate is not finite.
    #[error("portal for city {city} coordinate is not finite")]
    NonFinitePortal {
        /// City index.
        city: usize,
    },
    /// An edge-marker coordinate is not finite.
    #[error("edge marker {index} coordinate is not finite")]
    NonFiniteEdgeMarker {
        /// Edge-marker index.
        index: usize,
    },
    /// Shared-plot region unit-table synthesis failure.
    #[error(transparent)]
    SharedPlot(#[from] SharedPlotError),
}

/// Convert finite `(x, y)` metres to `[f32; 2]`; `None` when either coordinate is non-finite.
fn finite_f32(x: f32, y: f32) -> Option<[f32; 2]> {
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

/// Narrow `(x, y)` to finite `f32` metres; `None` when either coordinate overflows or is NaN.
fn finite_f64_f32(x: f64, y: f64) -> Option<[f32; 2]> {
    let (x, y) = (x as f32, y as f32);
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

/// Require a connectivity slice to have `expected` entries, naming `field` in the error.
fn check_len(field: &'static str, actual: usize, expected: usize) -> Result<(), EgbError> {
    if actual == expected {
        Ok(())
    } else {
        Err(EgbError::ConnectivityLength {
            field,
            expected,
            actual,
        })
    }
}

/// Build the region and city EGB tails from plain placement data.
///
/// Validates the input shapes, builds and cross-checks the welded road graph, derives each city's
/// portal rotation and edge-marker placement, then encodes the region and city unit tables and path
/// sets deterministically.
///
/// # Errors
///
/// Returns [`EgbError`] when input lengths/coordinates are invalid, when a portal is missing,
/// duplicated or off-road, when a city has no road edge-marker placement or portal rotation, when
/// the weld-only graph disagrees with `RegionConnectivity`, or when path-set/unit construction
/// fails.
pub fn build_regional_egb(input: &RegionalEgbInput) -> Result<RegionalEgbOutput, EgbError> {
    build_regional_egb_inner(input, false)
}

/// Build the region EGB tail while skipping every synthesized city tail.
///
/// Used by the plan pipeline for a Confluence-shaped region whose five cities are seeded from the
/// runtime EP1 bootstrap city states: the region unit table, region EcoPathSet and road/portal
/// connectivity checks are still built and validated, but no per-city portal rotation, edge marker,
/// city unit table or city path set is synthesized or gated (those artifacts would be discarded
/// because the EP1 city state carries its own retail units and path set).
///
/// # Errors
///
/// Returns the same input/graph/region-table errors as [`build_regional_egb`]; per-city
/// edge-marker and portal-rotation errors are not produced because no city tail is synthesized.
pub fn build_regional_egb_skipping_city_tails(
    input: &RegionalEgbInput,
) -> Result<RegionalEgbOutput, EgbError> {
    build_regional_egb_inner(input, true)
}

fn build_regional_egb_inner(
    input: &RegionalEgbInput,
    skip_city_tails: bool,
) -> Result<RegionalEgbOutput, EgbError> {
    if !(input.region_extent[0].is_finite()
        && input.region_extent[1].is_finite()
        && input.region_extent[0] > 0.0
        && input.region_extent[1] > 0.0)
    {
        return Err(EgbError::BadRegionExtent(input.region_extent));
    }
    let city_count = input.cities.len();
    let work_count = input.great_works.len();
    check_len(
        "city_components",
        input.connectivity.city_components.len(),
        city_count,
    )?;
    check_len(
        "great_work_components",
        input.connectivity.great_work_components.len(),
        work_count,
    )?;
    check_len(
        "city_great_works",
        input.connectivity.city_great_works.len(),
        city_count,
    )?;
    check_len(
        "city_reaches_external",
        input.connectivity.city_reaches_external.len(),
        city_count,
    )?;
    check_len(
        "great_work_reaches_external",
        input.connectivity.great_work_reaches_external.len(),
        work_count,
    )?;
    let internal_bases = match input.internal_unit_uid_base {
        Some(base) => {
            if !is_region_internal_unit_uid_base(base) {
                return Err(EgbError::BadInternalUnitUidBase { base });
            }
            Some((base, base + INTERNAL_UNIT_UID_CITY_OFFSET))
        }
        None => None,
    };
    // Convert placements to f32 and validate finiteness; each city carries its own box half
    // extents so the edge-marker walk is bounded by the real city border (4 km / 8 km / 32 km).
    // Every city gets an edge marker, so its box must exceed the marker inset.
    let mut cities = Vec::with_capacity(city_count);
    for (index, city) in input.cities.iter().enumerate() {
        if internal_bases.is_some() && !is_allocatable_site_uid(city.uid) {
            return Err(EgbError::ReservedSiteUid {
                kind: "city",
                index,
                uid: city.uid,
            });
        }
        let Some([x, y]) = finite_f32(city.x_meters, city.y_meters) else {
            return Err(EgbError::NonFiniteCity { city: index });
        };
        if !city.anchor_z.is_finite() {
            return Err(EgbError::NonFiniteCityAnchorZ { city: index });
        }
        let [half_x, half_y] = city.box_half_meters;
        let box_valid = half_x.is_finite() && half_y.is_finite() && half_x > 0.0 && half_y > 0.0;
        let marker_inset_valid =
            half_x > EDGE_MARKER_INSET_METERS && half_y > EDGE_MARKER_INSET_METERS;
        if !(box_valid && marker_inset_valid) {
            return Err(EgbError::BadCityBox {
                city: index,
                box_half_meters: city.box_half_meters,
            });
        }
        cities.push(RegionCityPlacement {
            uid: city.uid,
            x_meters: x,
            y_meters: y,
            anchor_z: city.anchor_z,
            box_half_meters: city.box_half_meters,
            deposit_ratings: city.deposit_ratings,
        });
    }
    let mut great_works = Vec::with_capacity(work_count);
    for (index, work) in input.great_works.iter().enumerate() {
        if internal_bases.is_some() && !is_allocatable_site_uid(work.site_uid) {
            return Err(EgbError::ReservedSiteUid {
                kind: "great work",
                index,
                uid: work.site_uid,
            });
        }
        let Some([x, y]) = finite_f32(work.x_meters, work.y_meters) else {
            return Err(EgbError::NonFiniteGreatWork { index });
        };
        great_works.push(GreatWorkPlacement {
            site_uid: work.site_uid,
            x_meters: x,
            y_meters: y,
        });
    }
    // Match portals to cities: out-of-range and duplicate bindings are errors, and every city must
    // end up with exactly one portal (a missing portal is reported for the first city without one).
    let mut portals: Vec<Option<[f32; 2]>> = vec![None; city_count];
    for portal in &input.portals {
        if portal.city_index >= city_count {
            return Err(EgbError::PortalCityOutOfRange {
                city_index: portal.city_index,
                cities: city_count,
            });
        }
        if portals[portal.city_index].is_some() {
            return Err(EgbError::DuplicatePortal {
                city: portal.city_index,
            });
        }
        let Some(position) = finite_f64_f32(portal.x_meters, portal.y_meters) else {
            return Err(EgbError::NonFinitePortal {
                city: portal.city_index,
            });
        };
        portals[portal.city_index] = Some(position);
    }
    let mut portal_positions = Vec::with_capacity(city_count);
    for (city, portal) in portals.iter().enumerate() {
        let Some(portal) = portal else {
            return Err(EgbError::MissingPortal { city });
        };
        portal_positions.push(*portal);
    }
    let mut work_positions = Vec::with_capacity(work_count);
    for work in &great_works {
        work_positions.push([work.x_meters, work.y_meters]);
    }
    let mut edge_marker_positions = Vec::with_capacity(input.edge_markers.len());
    for (index, marker) in input.edge_markers.iter().enumerate() {
        let Some(position) = finite_f64_f32(marker.x_meters, marker.y_meters) else {
            return Err(EgbError::NonFiniteEdgeMarker { index });
        };
        edge_marker_positions.push(position);
    }
    // Build and cross-check the road graph.
    let network = RoadNetwork::from_transport(
        &input.roads,
        &input.rail,
        &input.waterways,
        input.road_elevation,
    )?;
    let expectation = ConnectivityExpectation {
        city_components: &input.connectivity.city_components,
        great_work_components: &input.connectivity.great_work_components,
        city_reaches_external: &input.connectivity.city_reaches_external,
        great_work_reaches_external: &input.connectivity.great_work_reaches_external,
    };
    network.check_connectivity(
        input.region_extent,
        &portal_positions,
        &work_positions,
        &edge_marker_positions,
        &expectation,
    )?;
    // Region tail.
    let graph = UnitGraphInput {
        city_components: &input.connectivity.city_components,
        city_great_works: &input.connectivity.city_great_works,
    };
    let site_uids: BTreeSet<u32> = cities
        .iter()
        .map(|city| city.uid)
        .chain(great_works.iter().map(|work| work.site_uid))
        .collect();
    let mut region_units = region_unit_table(&RegionUnitInputs {
        cities: &cities,
        great_works: &great_works,
        graph,
        road_elevation: input.road_elevation,
        options: input.options,
    })?;
    if let Some((region_base, _)) = internal_bases {
        region_units.rebase_internal_uids_keeping_gaps(region_base, &site_uids)?;
    }
    let region_path_set = network.region_path_set()?;
    let region = StateEgbTail {
        unit_table: region_units.encode(),
        path_set: region_path_set,
        next_uid: region_units.next_uid(),
        unit_count: region_units.units.len() as u32,
    };
    if skip_city_tails {
        return Ok(RegionalEgbOutput {
            region,
            cities: vec![None; city_count],
        });
    }
    // City tails: pass 1 resolves every city's road/rail portals in region space so pass 2 can
    // place each road-connected Tier C2 link's remote RoadPortal/RailPortal at the target city's
    // portal in own-city local coordinates (matching retail EP1 Confluence).
    struct ResolvedCityTail {
        entry: super::road_network::CityRoadEntry,
        rail_portal: Option<([f32; 3], [f32; 9])>,
        interchange_markers: Vec<([f32; 3], [f32; 9])>,
    }
    let mut resolved_cities = Vec::with_capacity(city_count);
    let mut city_road_portals = Vec::with_capacity(city_count);
    let mut city_rail_portals = Vec::with_capacity(city_count);
    for (city_index, &city) in cities.iter().enumerate() {
        let origin = [city.x_meters, city.y_meters];
        let portal_region = portal_positions[city_index];
        let portal_local = [portal_region[0] - origin[0], portal_region[1] - origin[1]];
        let portal_rotation = network
            .portal_rotation(ROAD_PORTAL_ID, origin, portal_local)
            .ok_or(EgbError::PortalRotation { city: city_index })?;
        let portal_elevation = network
            .portal_elevation(origin, portal_local)
            .unwrap_or(input.road_elevation);
        // Resolve edge marker, highway junction and road portal from one portal-trail walk.
        let authored_portal = EdgeMarkerLocal {
            position: [portal_local[0], portal_local[1], portal_elevation],
            rotation: portal_rotation,
        };
        let entry = network
            .resolve_city_entry(origin, portal_region, city.box_half_meters, authored_portal)
            .ok_or_else(|| {
                if network
                    .edge_marker(origin, portal_region, city.box_half_meters)
                    .is_none()
                {
                    EgbError::MissingEdgeMarker { city: city_index }
                } else {
                    EgbError::MissingHighwayJunction { city: city_index }
                }
            })?;
        let rail_portal = network.rail_portal_placement(origin, city.box_half_meters);
        let interchange_markers =
            network.interchange_marker_placements(origin, city.box_half_meters);
        city_road_portals.push(EdgeMarkerLocal {
            position: [
                origin[0] + entry.portal.position[0],
                origin[1] + entry.portal.position[1],
                entry.portal.position[2],
            ],
            rotation: entry.portal.rotation,
        });
        city_rail_portals.push(rail_portal.map(|(pos, rot)| {
            ([origin[0] + pos[0], origin[1] + pos[1], pos[2]], rot)
        }));
        resolved_cities.push(ResolvedCityTail {
            entry,
            rail_portal,
            interchange_markers,
        });
    }
    let mut city_tails = Vec::with_capacity(city_count);
    for (city_index, resolved) in resolved_cities.into_iter().enumerate() {
        let city = cities[city_index];
        let origin = [city.x_meters, city.y_meters];
        let edge_markers = [resolved.entry.edge_marker];
        let highway_junction = resolved.entry.junction;
        let portal = resolved.entry.portal;
        let mut units = city_unit_table(&CityUnitInputs {
            city_index,
            cities: &cities,
            great_works: &great_works,
            graph,
            road_elevation: input.road_elevation,
            portal_position: portal.position,
            portal_rotation: portal.rotation,
            rail_portal: resolved.rail_portal,
            interchange_markers: &resolved.interchange_markers,
            edge_markers: &edge_markers,
            highway_junction: Some(highway_junction),
            city_road_portals: &city_road_portals,
            city_rail_portals: &city_rail_portals,
            options: input.options,
        })?;
        if let Some((_, city_base)) = internal_bases {
            units.rebase_internal_uids(city_base, &site_uids)?;
        }
        let path_set = network.city_path_set(origin)?;
        city_tails.push(Some(StateEgbTail {
            unit_table: units.encode(),
            path_set,
            next_uid: units.next_uid(),
            unit_count: units.units.len() as u32,
        }));
    }
    Ok(RegionalEgbOutput {
        region,
        cities: city_tails,
    })
}

/// Build minimal Region View EGB tails (`region.state` Tier R1 anchors + per-city N-CityBox donor
/// tables) for a custom region without `routes.toml`.
///
/// Preserves the donor highway corridor `EcoPathSet` for both region and cities while populating
/// `SC::RegionGame()` with plot anchors (`0x8C9C3F0F`) so `regionUnits` and 3D plot borders work,
/// and equipping every `city.egb` with all `N` allocated low-UID `0xEAD38A03` CityBoxes.
///
/// # Errors
///
/// Returns [`EgbError`] when `city_widths_meters` mismatches `cities`, an internal uid base or
/// site uid is invalid, unit-table construction fails, or donor highway path-set encoding fails.
pub fn build_no_roads_regional_egb(
    region_width_meters: u32,
    city_widths_meters: &[u32],
    cities: &[RegionCityPlacement],
    great_works: &[GreatWorkPlacement],
    road_elevation: f32,
    internal_unit_uid_base: Option<u32>,
) -> Result<RegionalEgbOutput, EgbError> {
    if city_widths_meters.len() != cities.len() {
        return Err(EgbError::ConnectivityLength {
            field: "city_widths_meters",
            expected: cities.len(),
            actual: city_widths_meters.len(),
        });
    }
    let internal_bases = match internal_unit_uid_base {
        Some(base) => {
            if !is_region_internal_unit_uid_base(base) {
                return Err(EgbError::BadInternalUnitUidBase { base });
            }
            Some((base, base + INTERNAL_UNIT_UID_CITY_OFFSET))
        }
        None => None,
    };
    if internal_bases.is_some() {
        for (index, city) in cities.iter().enumerate() {
            if !is_allocatable_site_uid(city.uid) {
                return Err(EgbError::ReservedSiteUid {
                    kind: "city",
                    index,
                    uid: city.uid,
                });
            }
        }
        for (index, work) in great_works.iter().enumerate() {
            if !is_allocatable_site_uid(work.site_uid) {
                return Err(EgbError::ReservedSiteUid {
                    kind: "great work",
                    index,
                    uid: work.site_uid,
                });
            }
        }
    }
    let site_uids: BTreeSet<u32> = cities
        .iter()
        .map(|city| city.uid)
        .chain(great_works.iter().map(|work| work.site_uid))
        .collect();
    let city_components: Vec<usize> = (0..cities.len()).collect();
    let city_great_works: Vec<Option<usize>> = vec![None; cities.len()];
    let graph = UnitGraphInput {
        city_components: &city_components,
        city_great_works: &city_great_works,
    };
    let mut region_units = region_unit_table(&RegionUnitInputs {
        cities,
        great_works,
        graph,
        road_elevation,
        options: UnitOptions::minimal(),
    })?;
    if let Some((region_base, _)) = internal_bases {
        region_units.rebase_internal_uids_keeping_gaps(region_base, &site_uids)?;
    }
    let region_side = region_width_meters as f32;
    let region_path_set = encode_highway_path_set(
        region_width_meters,
        HIGHWAY_ENTRY_ID,
        region_side / 4.0,
        -(region_side / 2.0),
        road_elevation,
        false,
    )?;
    let region = StateEgbTail {
        unit_table: region_units.encode(),
        path_set: region_path_set,
        next_uid: region_units.next_uid(),
        unit_count: region_units.units.len() as u32,
    };
    let mut city_tails = Vec::with_capacity(cities.len());
    for (city_index, &side_meters) in city_widths_meters.iter().enumerate() {
        let mut units =
            donor_city_units_for_region_city(side_meters, cities, city_index, road_elevation)?;
        if let Some((_, city_base)) = internal_bases {
            units.rebase_internal_uids(city_base, &site_uids)?;
        }
        let city_side = side_meters as f32;
        let path_set = encode_highway_path_set(
            side_meters,
            HIGHWAY_ENTRY_ID,
            city_side / 4.0,
            -(city_side / 2.0),
            road_elevation,
            true,
        )?;
        city_tails.push(Some(StateEgbTail {
            unit_table: units.encode(),
            path_set,
            next_uid: units.next_uid(),
            unit_count: units.units.len() as u32,
        }));
    }
    Ok(RegionalEgbOutput {
        region,
        cities: city_tails,
    })
}

/// Build the shared-plot region site-0 unit table from a declaration descriptor
/// ([`SharedPlotDescriptor`], EGB removal).
///
/// This is the explicit shared-plot mode next to the Caspiar Tier R1/R2 path in
/// [`super::unit_tables::region_unit_table`]: callers with a shared-plot declaration build the
/// 157-record/158-slot region table here and encode it with [`SparseUnitTable::encode`] (the
/// returned table already carries the authored sparse slots and `max_slots`). The Caspiar path
/// and [`build_regional_egb`] stay unchanged.
///
/// # Errors
///
/// Returns [`EgbError::SharedPlot`] when the descriptor is inconsistent or a required EP1 shape
/// template is unavailable.
pub fn build_shared_plot_region_units(
    descriptor: &SharedPlotDescriptor,
) -> Result<SparseUnitTable, EgbError> {
    Ok(shared_plot_region_unit_table(descriptor)?)
}

/// Real region `site-0` unit UIDs extracted from an encoded unit table for `08068AEE` routing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteUnitUids {
    /// `(target_city_uid, partner_city_uid) -> pair_marker_unit_uid` (`0x98222E38..=3F`).
    pub pair_markers: BTreeMap<(u32, u32), u32>,
    /// `city_uid -> route_controller_uid` (`0x7C69400A`) for `AAAAAAA2` rows.
    pub route_controllers: BTreeMap<u32, u32>,
    /// `city_uid -> region_group_aux_uid` (`0xDA9FC2BA`) for `EEEEEEE2` rows.
    pub region_group_aux: BTreeMap<u32, u32>,
}

/// Extract real region `site-0` unit UIDs (`0x98222E38..3F` pair markers, `0x7C69400A` route
/// controllers, and `0xDA9FC2BA` Great-Work/region-group auxiliaries) from an encoded unit table.
///
/// Each unit is matched to its connected `0x8C9C3F0F` plot anchor (and for pair markers, to its
/// same-family twin's anchor) so `08068AEE` `AAAA`, `B1..B8`, and `EEEE` rows reference real
/// region unit UIDs whenever the unit table emits them. Returns empty maps if `unit_table_bytes`
/// cannot be parsed.
pub fn route_unit_uids_from_unit_table(unit_table_bytes: &[u8]) -> RouteUnitUids {
    let Ok((sparse, _)) = SparseUnitTable::parse_prefix(unit_table_bytes) else {
        return RouteUnitUids::default();
    };
    let by_slot: BTreeMap<u32, &UnitRecord> = sparse
        .slots
        .iter()
        .copied()
        .zip(sparse.table.units.iter())
        .collect();
    let anchor_uid = |record: &UnitRecord| -> Option<u32> {
        record.connections.iter().find_map(|slot| {
            let connected = by_slot.get(slot)?;
            (connected.id == SHARED_PLOT_ANCHOR_ID && connected.uid != 0).then_some(connected.uid)
        })
    };
    let mut out = RouteUnitUids::default();
    let mut used_controllers = BTreeSet::new();
    let mut used_aux = BTreeSet::new();
    for record in &sparse.table.units {
        if record.uid == 0 {
            continue;
        }
        if is_pair_marker_id(record.id) {
            let Some(target_city_uid) = anchor_uid(record) else {
                continue;
            };
            let Some(partner_city_uid) = record.connections.iter().find_map(|slot| {
                let twin = by_slot.get(slot)?;
                if twin.id != record.id || twin.uid == record.uid {
                    return None;
                }
                anchor_uid(twin)
            }) else {
                continue;
            };
            if target_city_uid != partner_city_uid {
                out.pair_markers
                    .insert((target_city_uid, partner_city_uid), record.uid);
            }
        } else if record.id == simoder_formats::symbol_dictionary::REGION_UNIT_ROUTE_CONTROLLER_ID
        {
            if let Some(city_uid) = anchor_uid(record)
                && !out.route_controllers.contains_key(&city_uid)
                && used_controllers.insert(record.uid)
            {
                out.route_controllers.insert(city_uid, record.uid);
            }
        } else if record.id == simoder_formats::symbol_dictionary::REGION_UNIT_GREAT_WORK_AUX_ID
            && let Some(city_uid) = anchor_uid(record)
            && !out.region_group_aux.contains_key(&city_uid)
            && used_aux.insert(record.uid)
        {
            out.region_group_aux.insert(city_uid, record.uid);
        }
    }
    out
}

/// Map `(target_city_uid, partner_city_uid) -> pair_marker_unit_uid` from an encoded region
/// site-0 unit table.
pub fn pair_marker_uids_from_unit_table(unit_table_bytes: &[u8]) -> BTreeMap<(u32, u32), u32> {
    route_unit_uids_from_unit_table(unit_table_bytes).pair_markers
}
