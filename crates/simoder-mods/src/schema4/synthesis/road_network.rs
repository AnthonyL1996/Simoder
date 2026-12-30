#![forbid(unsafe_code)]

//! Regional transport network: arbitrary EcoPathSet v6 roads, rail and waterways, portal rotation,
//! edge-marker placement and a fail-closed road-graph cross-check against the authored region
//! connectivity.
//!
//! The authored region format (`RegionRoads`) describes roads, rail and waterways as polylines in
//! region-page metres and portals/edge markers in the same frame. This module turns them into the
//! EGB-side quantities the state synthesis needs:
//!
//! - [`RoadNetwork::region_path_set`] — the site-0 EcoPathSet in region coordinates;
//! - [`RoadNetwork::city_path_set`] — the same network translated by `-origin` for a city state
//!   (city states contain the whole region transport network; no city-local corridor is added);
//! - [`RoadNetwork::portal_rotation`] — the RoadPortal outward-tangent rotation matrix;
//! - [`RoadNetwork::edge_marker`] — one city-state `0x22DD0345` edge-marker placement 80 m inside
//!   the city's box border on the portal road, with its outward-tangent rotation; the box half
//!   extents are supplied by the caller (`[width/2, height/2]`; 8 km cities use
//!   [`CITY_BOX_HALF_METERS`]);
//! - [`RoadNetwork::check_connectivity`] — compare this weld-only road graph's city/Great-Works/
//!   external partition with `RegionConnectivity` and fail closed when the format planarized a
//!   junction that the EGB graph does not contain.
//!
//! # Mapping, ordering and junction contract
//!
//! Each path's class resolves through the single symbolic-to-native table in
//! [`crate::schema4::transport`] (`RoadClass`, `RailClass`, `WaterClass`): every road class keeps
//! its pinned native entry id (`highway`/`connector` `017A430A`, `bridge` `4CB8F48E`, `ramp`
//! `5203387D`, `access` `173E62C1`, `stub` `7BCA0112`, `city-spur` `6F3F4505`,
//! `great-works-access` `BFE01791`), and rail/water paths keep `rail-a`..`rail-d` / `water-a`..
//! `water-c`. Paths emit sorted by the author's global `order` (`0..=4095`, all-or-none, unique
//! across roads/rail/waterways) or, absent `order`, in declaration order roads → rail → waterways.
//! Junction splitting in [`super::pathset::encode_pathset`] preserves that route order and emits a
//! split path's arms consecutively, so an order-preserving retail conversion keeps
//! `path_slot == order` when every path is a junction-free chain.
//!
//! Junctions must be explicit vertices in the authored road polylines. Roads are welded by 2D
//! `(x, y)` bit equality within the road mode (a shared junction takes the first emitted path's
//! `z`, so per-path `zMeters` never disconnects it); the encoder does not split segments at
//! crossings or T-junctions (the format's `RegionConnectivity` does planarize).
//! [`RoadNetwork::check_connectivity`] detects that mismatch and returns
//! [`RoadNetworkError::ConnectivityMismatch`] naming the disagreement instead of emitting a
//! silently disconnected region graph.
//!
//! # Rail and water paths
//!
//! `[[rail]]` and `[[waterways]]` are additive EcoPathSet-only paths: they appear in region and city
//! path sets in the same deterministic order and keep their exact entry ids, but they never enter
//! [`RoadNetwork::city_segments`] / [`RoadNetwork::region_segments`], road connectivity, portals,
//! edge markers, Great Work attachment or trade. Only road paths are welded into `segments` and
//! counted by [`RoadNetwork::road_count`] / [`RoadNetwork::segment_count`].
//!
//! # Portal attachment and edge-marker orientation
//!
//! Portal attachment uses [`PORTAL_ATTACHABLE_ENTRIES`] (single owner in the transport entry
//! table): `RoadPortal` rotation, edge-marker trail start and
//! connectivity attachment accept only `highway`/`connector`, `bridge`, `ramp`, `stub` (and the
//! unlisted upstream tunnel). `access`, `city-spur` and `great-works-access` remain full road
//! segments for connectivity and edge-marker traversal, but cannot host a portal. Edge-marker
//! **rotation** follows the exit-trail segment carrying the marker toward the city border (any
//! class), so a bent `access` exit turns the marker along its own exit instead of borrowing a
//! distant attachable segment's heading.
//!
//! # Elevation
//!
//! Each authored path carries one constant elevation (`zMeters`, default `road_elevation` for
//! roads, [`DEFAULT_RAIL_Z_METERS`] for rail and [`DEFAULT_WATERWAYS_Z_METERS`] for waterways).
//! Per-point elevation is not authorable. A RoadPortal's `z` resolves from the attached road path
//! at the portal and a city edge marker's `z` from its exit-trail path at the marker; other
//! road-level units (CityBoxes, Great Work proxies/links, cluster markers, Great Work site/support)
//! keep `road_elevation`. The upstream `sc-map` encoder still welds identical 3D points across
//! modes, so keep rail/water elevation distinct from road elevation at a shared XY if a mode
//! crossing must stay separate.
//!
//! # Evidence
//!
//! Layout and rotations: OpenSCP `sc-properties/src/region_state/authoring.rs:123-222` (portal rotation),
//! `src-tauri/src/mod_flow_map_editor_terrain.rs:847-1009` (80 m-inside border markers), and the
//! validated Half-Coast / SuperFlat road corridor.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use smallvec::SmallVec;
use thiserror::Error;

use super::pathset::{PathSetError, PathSetRoute, PathSetTangentMode, encode_pathset};
use crate::schema4::transport::{
    DEFAULT_RAIL_Z_METERS, DEFAULT_WATERWAYS_Z_METERS, RailClass, RoadClass,
    TRANSPORT_Z_MAX_METERS, TRANSPORT_Z_MIN_METERS, TransportMode, TransportOrderError, WaterClass,
    is_portal_attachable_entry, resolve_transport_order,
};

/// `cRoadPortal` unit id (`0xA70FD2CA`).
pub const ROAD_PORTAL_ID: u32 = simoder_formats::symbol_dictionary::REGION_UNIT_ROAD_PORTAL_ID;
/// Region edge-marker unit id (`0x22DD0345`).
pub const EDGE_MARKER_ID: u32 = 0x22DD_0345;
/// Entry ids that accept a RoadPortal / edge-marker rotation (OpenSCP `authoring.rs:125-128`).
///
/// Re-exported from the single owner in the transport entry table
/// ([`crate::schema4::PORTAL_ATTACHABLE_ENTRIES`]); format validation and synthesis both call
/// [`is_portal_attachable_entry`].
pub use crate::schema4::transport::PORTAL_ATTACHABLE_ENTRIES;
/// Default 8 km city box half extent in metres (`side / 2`). Per-city box half extents
/// (`[width/2, height/2]`) are passed explicitly to [`RoadNetwork::edge_marker`]; the EGB
/// facade takes them from each city's placement.
pub const CITY_BOX_HALF_METERS: f32 = 4096.0;
/// Edge marker inset from the city box border (`80` m; verified Half-Coast/SuperFlat convention).
pub const EDGE_MARKER_INSET_METERS: f32 = 80.0;
/// Highway-junction outset from the city box border (`60` m; retail junctions mostly stand
/// 20 to 140 m outside the border, between the border and the portal).
///
/// Only used for a road without an entry node; see [`RoadNetwork::highway_entry`].
pub const JUNCTION_OUTSET_METERS: f32 = 60.0;
/// Shortest road distance between a highway junction and the city's road portal (metres). The
/// smallest distance in the retail first states is 812 m.
pub const PORTAL_JUNCTION_MIN_METERS: f32 = 800.0;
/// Road distance between junction and road portal on a highway without a crossing (metres).
pub const PORTAL_JUNCTION_METERS: f32 = 900.0;
/// Region border band fraction (`0.96`; `RegionRoads` external band).
pub const REGION_BORDER_BAND_FRACTION: f32 = 0.96;
/// Maximum portal distance from a road segment accepted by the EGB graph (metres): `1.001` m.
///
/// Format validation accepts an authored portal within `1.0 + 1e-6` m in `f64`
/// (`network::PORTAL_ROAD_TOLERANCE_METERS`); EGB works in `f32` (ULP ~2 mm at +-16 km), so it
/// keeps a 1 mm margin over the documented 1 m rule. A portal validation accepts is therefore
/// never rejected by EGB because of f32 rounding.
pub const PORTAL_ON_ROAD_TOLERANCE_METERS: f32 = 1.001;
/// Distance within which a portal is treated as sitting exactly on a road vertex (metres).
pub const PORTAL_VERTEX_EPSILON_METERS: f32 = 1e-3;
/// Great Works attachment tolerance to a road component (metres; format contract `512`).
pub const GREAT_WORK_ATTACH_TOLERANCE_METERS: f32 = 512.0;
/// Edge-marker attachment tolerance to a road component (metres; format contract `512`).
pub const EDGE_MARKER_ATTACH_TOLERANCE_METERS: f32 = 512.0;

/// One authored road polyline in region-page metres (`+x` east, `+y` north, origin region centre).
#[derive(Debug, Clone, PartialEq)]
pub struct RoadSpec {
    /// Road class resolved through the transport entry table to its native path entry id.
    pub class: RoadClass,
    /// Polyline vertices in region metres; at least two, with explicit vertices at every junction.
    pub points: Vec<[f64; 2]>,
    /// Optional global transport path order (`0..=4095`); all-or-none across roads/rail/waterways.
    pub order: Option<u32>,
    /// Optional per-path constant elevation in metres; `None` uses the road graph elevation.
    pub z_meters: Option<f32>,
}

/// One authored rail polyline in region-page metres (`[[rail]]`, additive EcoPathSet path).
#[derive(Debug, Clone, PartialEq)]
pub struct RailSpec {
    /// Rail class resolved through the transport entry table to its native path entry id.
    pub class: RailClass,
    /// Polyline vertices in region metres; at least two.
    pub points: Vec<[f64; 2]>,
    /// Optional global transport path order (`0..=4095`); all-or-none across roads/rail/waterways.
    pub order: Option<u32>,
    /// Optional per-path constant elevation in metres; `None` uses [`DEFAULT_RAIL_Z_METERS`].
    pub z_meters: Option<f32>,
}

/// One authored waterway polyline in region-page metres (`[[waterways]]`, additive EcoPathSet path).
#[derive(Debug, Clone, PartialEq)]
pub struct WaterwaySpec {
    /// Waterway class resolved through the transport entry table to its native path entry id.
    pub class: WaterClass,
    /// Polyline vertices in region metres; at least two.
    pub points: Vec<[f64; 2]>,
    /// Optional global transport path order (`0..=4095`); all-or-none across roads/rail/waterways.
    pub order: Option<u32>,
    /// Optional per-path constant elevation in metres; `None` uses [`DEFAULT_WATERWAYS_Z_METERS`].
    pub z_meters: Option<f32>,
}

/// One road segment in one coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadSegment2 {
    /// Segment start `(x, y)` in metres.
    pub start: [f32; 2],
    /// Segment end `(x, y)` in metres.
    pub end: [f32; 2],
    /// Path entry id of the owning road.
    pub entry_id: u32,
}

/// A city-local edge-marker placement: position (`z` = exit-trail path elevation, falling back to
/// `road_elevation`) and rotation matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeMarkerLocal {
    /// City-local position in metres; `z` is the exit-trail path's elevation at the marker
    /// (falling back to `road_elevation` when that path omits `zMeters`).
    pub position: [f32; 3],
    /// Row-major 3x3 outward-tangent rotation: row 1 (`+Y`) points outward at the city border,
    /// row 0 (`+X`) is the right-hand perpendicular, `det = +1`.
    pub rotation: [f32; 9],
}

/// Highway junction and road portal of a city with an entry node; see
/// [`RoadNetwork::highway_entry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HighwayEntry {
    /// Junction (`0xCDC29DB0`) on the entry node.
    pub junction: EdgeMarkerLocal,
    /// Road portal (`0xA70FD2CA`) on the highway beyond it.
    pub portal: EdgeMarkerLocal,
}

/// Edge marker, highway junction and road portal resolved together from a single portal-trail walk
/// in [`RoadNetwork::resolve_city_entry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CityRoadEntry {
    /// Edge marker (`0x22DD0345`) placed inside the city border on the authored portal road.
    pub edge_marker: EdgeMarkerLocal,
    /// Highway junction (`0xCDC29DB0`) on the entry node or outside the city border.
    pub junction: EdgeMarkerLocal,
    /// Road portal (`0xA70FD2CA`) moved out along the highway when an entry node exists, or kept
    /// at the authored portal otherwise.
    pub portal: EdgeMarkerLocal,
}

/// Expected connectivity partition supplied by the authored region format
/// (`RegionConnectivity`), indexed in city / Great Works binding order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectivityExpectation<'a> {
    /// Expected component label per city (`city_component`).
    pub city_components: &'a [usize],
    /// Expected component label per Great Work (`great_work_component`; `None` = unattached).
    pub great_work_components: &'a [Option<usize>],
    /// Expected external flag per city (`city_reaches_external`).
    pub city_reaches_external: &'a [bool],
    /// Expected external flag per Great Work (`great_work_reaches_external`).
    pub great_work_reaches_external: &'a [bool],
}

/// Road-network / graph validation failure.
#[derive(Debug, Error)]
pub enum RoadNetworkError {
    /// No roads were authored.
    #[error("transport network has no authored roads; region connectivity needs at least one road")]
    NoRoads,
    /// The road elevation is not finite.
    #[error("road elevation {0} is not finite")]
    NonFiniteElevation(f32),
    /// A transport path has fewer than two vertices.
    #[error("transport path {road} has {points} vertices; at least 2 are required")]
    RoadTooShort {
        /// Path index within its own section (roads, rail or waterways).
        road: usize,
        /// Supplied vertex count.
        points: usize,
    },
    /// A transport path vertex is not finite after conversion to `f32`.
    #[error("transport path {road} vertex {vertex} is not a finite f32 coordinate")]
    NonFinite {
        /// Path index within its own section (roads, rail or waterways).
        road: usize,
        /// Vertex index inside the path.
        vertex: usize,
    },
    /// A per-path `zMeters` elevation is not finite after conversion to `f32`.
    #[error("{mode} {path} zMeters {z} is not finite")]
    NonFinitePathElevation {
        /// Path mode ([`TransportMode::as_str`]: `road`, `rail`, `water`).
        mode: &'static str,
        /// Path index within its section.
        path: usize,
        /// Supplied elevation.
        z: f32,
    },
    /// A resolved per-path elevation is finite but outside [`TRANSPORT_Z_MIN_METERS`]..=
    /// [`TRANSPORT_Z_MAX_METERS`].
    #[error(
        "{mode} {path} zMeters {z} is outside {TRANSPORT_Z_MIN_METERS}..={TRANSPORT_Z_MAX_METERS} m"
    )]
    PathElevationOutOfRange {
        /// Path mode ([`TransportMode::as_str`]: `road`, `rail`, `water`).
        mode: &'static str,
        /// Path index within its section.
        path: usize,
        /// Rejected resolved elevation.
        z: f32,
    },
    /// Some transport path declared `order` while this path did not.
    #[error("{mode} {path} has no order; order is all-or-none across roads, rail and waterways")]
    MissingOrder {
        /// Path mode ([`TransportMode::as_str`]: `road`, `rail`, `water`).
        mode: &'static str,
        /// Path index within its section.
        path: usize,
    },
    /// A transport path `order` is outside `0..=MAX_TRANSPORT_ORDER`.
    #[error("{mode} {path} order {order} is outside 0..=4095")]
    OrderOutOfRange {
        /// Path mode ([`TransportMode::as_str`]: `road`, `rail`, `water`).
        mode: &'static str,
        /// Path index within its section.
        path: usize,
        /// Rejected order.
        order: u32,
    },
    /// Two transport paths declare the same `order`.
    #[error(
        "{mode} {path} reuses order {order}; order must be unique across roads, rail and waterways"
    )]
    DuplicateOrder {
        /// Path mode ([`TransportMode::as_str`]: `road`, `rail`, `water`).
        mode: &'static str,
        /// Path index within its section.
        path: usize,
        /// Duplicated order.
        order: u32,
    },
    /// Two consecutive vertices coincide.
    #[error("transport path {road} segment {segment} has zero length")]
    ZeroLengthSegment {
        /// Path index within its own section (roads, rail or waterways).
        road: usize,
        /// Segment index inside the path.
        segment: usize,
    },
    /// A portal is not within tolerance of any portal-attachable road segment.
    #[error(
        "portal for city {city} is {distance:.2} m from the nearest portal-attachable road (tolerance {PORTAL_ON_ROAD_TOLERANCE_METERS} m); portals must lie on a highway, connector, bridge, ramp or stub vertex or segment"
    )]
    PortalOffRoad {
        /// City index in binding order.
        city: usize,
        /// Distance to the nearest portal-attachable road segment in metres.
        distance: f32,
    },
    /// A portal lies on a road class that cannot host a portal (direct synthesis caller only;
    /// format validation rejects this earlier).
    #[error(
        "portal for city {city} is not on a portal-attachable road segment; only highway/connector, bridge, ramp and stub roads can host a portal (access, city-spur and great-works-access cannot)"
    )]
    PortalNotAttachable {
        /// City index in binding order.
        city: usize,
    },
    /// A connectivity input array has the wrong length.
    #[error("connectivity expectation field {field} has {actual} entries, expected {expected}")]
    ConnectivityLength {
        /// Field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// The EGB weld-only graph disagrees with the authored connectivity partition.
    #[error(
        "EGB road graph disagrees with RegionConnectivity: {detail}; list explicit vertices at every crossing and T-junction"
    )]
    ConnectivityMismatch {
        /// Human-readable disagreement, naming the city/Great Work and expected/EGB components.
        detail: String,
    },
    /// Path-set encoding failed.
    #[error(transparent)]
    PathSet(#[from] PathSetError),
}

#[derive(Debug, Clone)]
struct NetworkRoute {
    mode: TransportMode,
    entry_id: u32,
    points: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct NetworkSegment {
    start: u32,
    end: u32,
    entry_id: u32,
}

/// One incident road edge in [`RoadNetwork::road_adj`].
#[derive(Debug, Clone, Copy)]
struct RoadAdj {
    to: u32,
    segment: u32,
    length: f32,
    entry_id: u32,
}

/// Precomputed 3-way `stub` (`0x7BCA0112`) T-crossing with two collinear highway arms.
#[derive(Debug, Clone, Copy)]
struct StubCrossing {
    slot: u32,
    highway_arms: [[f32; 2]; 2],
    highway_dot: f32,
    stem_end: u32,
    stem_dir: [f32; 2],
}

/// Deterministic min-heap entry for Dijkstra over road vertices.
#[derive(Debug, Clone, Copy)]
struct HeapState {
    dist: f32,
    slot: u32,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.dist.total_cmp(&other.dist) == Ordering::Equal
    }
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Welded region road network in region coordinates.
#[derive(Debug, Clone)]
pub struct RoadNetwork {
    elevation: f32,
    points: Vec<[f32; 3]>,
    routes: Vec<NetworkRoute>,
    segments: Vec<NetworkSegment>,
    /// Precomputed road-only adjacency list indexed by point slot.
    road_adj: Vec<SmallVec<[RoadAdj; 4]>>,
    /// Sorted unique point slots with at least one incident road segment.
    road_vertices: Vec<u32>,
    /// Precomputed 3-`stub` T-crossings shared by interchange markers and `highway_entry`.
    stub_crossings: Vec<StubCrossing>,
}

/// Normalize `-0.0` to `+0.0` and return the bits used as the vertex weld key.
fn normalized_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

/// Weld key for one 3D vertex (each coordinate normalized and converted to bits).
/// Euclidean distance between two 2D points in metres.
fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// One transport path before welding, with its resolved constant elevation.
struct NetworkPath<'a> {
    mode: TransportMode,
    index: usize,
    entry_id: u32,
    points: &'a [[f64; 2]],
    order: Option<u32>,
    z: f32,
}

/// Resolve and range-check one path's elevation (`zMeters`, or the mode default).
fn resolve_path_elevation(
    mode: TransportMode,
    index: usize,
    z: f32,
) -> Result<f32, RoadNetworkError> {
    if !z.is_finite() {
        return Err(RoadNetworkError::NonFinitePathElevation {
            mode: mode.as_str(),
            path: index,
            z,
        });
    }
    if !(TRANSPORT_Z_MIN_METERS..=TRANSPORT_Z_MAX_METERS).contains(&f64::from(z)) {
        return Err(RoadNetworkError::PathElevationOutOfRange {
            mode: mode.as_str(),
            path: index,
            z,
        });
    }
    Ok(z)
}

impl RoadNetwork {
    /// Build a welded road-only network from authored region roads at road elevation `z`.
    ///
    /// Convenience wrapper over [`Self::from_transport`] for callers without rail or waterway
    /// paths. Shared junctions are welded by 2D `(x, y)` bit equality; every road needs at least two
    /// finite vertices and no zero-length segment. Each road may still carry `order`/`zMeters`; `z`
    /// must be finite and inside [`TRANSPORT_Z_MIN_METERS`]..=[`TRANSPORT_Z_MAX_METERS`].
    ///
    /// # Errors
    ///
    /// Returns [`RoadNetworkError::NoRoads`], [`RoadNetworkError::NonFiniteElevation`],
    /// [`RoadNetworkError::NonFinitePathElevation`], [`RoadNetworkError::PathElevationOutOfRange`],
    /// [`RoadNetworkError::RoadTooShort`], [`RoadNetworkError::NonFinite`],
    /// [`RoadNetworkError::ZeroLengthSegment`] or an order error.
    pub fn from_roads(roads: &[RoadSpec], z: f32) -> Result<Self, RoadNetworkError> {
        Self::from_transport(roads, &[], &[], z)
    }

    /// Build a welded transport network from authored roads, rail and waterways.
    ///
    /// `road_elevation` is the default elevation for paths without `zMeters` and for road-level
    /// units (CityBoxes, Great Work proxies/links, cluster markers, Great Work site/support); a
    /// RoadPortal's `z` resolves from the attached road path at the portal and a city edge marker's
    /// `z` from its exit-trail path at the marker. Paths emit in global `order` when every path
    /// declares one, otherwise in declaration order roads → rail → waterways. Road paths weld into
    /// `segments` by 2D `(x, y)` within the road mode; rail/water paths weld only within their own
    /// mode and never enter the road graph. A shared 2D vertex takes the first emitted path's
    /// elevation.
    ///
    /// `order` and `zMeters` are re-checked with the same bounds as format validation: the
    /// all-or-none/unique/range order rule is shared through the transport order resolver, and
    /// every resolved elevation (explicit or default) must be finite and inside
    /// [`TRANSPORT_Z_MIN_METERS`]..=[`TRANSPORT_Z_MAX_METERS`]. This is defense in depth for direct
    /// callers; format validation remains the primary authoring gate. `road_elevation` is the
    /// default road elevation and must satisfy the same range.
    ///
    /// # Errors
    ///
    /// Returns [`RoadNetworkError::NoRoads`] when no road is authored (rail/waterways are additive),
    /// [`RoadNetworkError::NonFiniteElevation`] for a non-finite `road_elevation`,
    /// [`RoadNetworkError::NonFinitePathElevation`] for a non-finite resolved path elevation,
    /// [`RoadNetworkError::PathElevationOutOfRange`] for a finite elevation outside the supported
    /// range, [`RoadNetworkError::RoadTooShort`], [`RoadNetworkError::NonFinite`],
    /// [`RoadNetworkError::ZeroLengthSegment`], [`RoadNetworkError::MissingOrder`],
    /// [`RoadNetworkError::OrderOutOfRange`] or [`RoadNetworkError::DuplicateOrder`]. Error field
    /// `road`/`path` is the path index within its own section (roads, rail or waterways).
    pub fn from_transport(
        roads: &[RoadSpec],
        rail: &[RailSpec],
        waterways: &[WaterwaySpec],
        road_elevation: f32,
    ) -> Result<Self, RoadNetworkError> {
        if roads.is_empty() {
            return Err(RoadNetworkError::NoRoads);
        }
        if !road_elevation.is_finite() {
            return Err(RoadNetworkError::NonFiniteElevation(road_elevation));
        }
        let mut paths: Vec<NetworkPath<'_>> =
            Vec::with_capacity(roads.len() + rail.len() + waterways.len());
        for (index, road) in roads.iter().enumerate() {
            let z = resolve_path_elevation(
                TransportMode::Road,
                index,
                road.z_meters.unwrap_or(road_elevation),
            )?;
            paths.push(NetworkPath {
                mode: TransportMode::Road,
                index,
                entry_id: road.class.entry_id(),
                points: &road.points,
                order: road.order,
                z,
            });
        }
        for (index, path) in rail.iter().enumerate() {
            let z = resolve_path_elevation(
                TransportMode::Rail,
                index,
                path.z_meters.unwrap_or(DEFAULT_RAIL_Z_METERS as f32),
            )?;
            paths.push(NetworkPath {
                mode: TransportMode::Rail,
                index,
                entry_id: path.class.entry_id(),
                points: &path.points,
                order: path.order,
                z,
            });
        }
        for (index, path) in waterways.iter().enumerate() {
            let z = resolve_path_elevation(
                TransportMode::Water,
                index,
                path.z_meters.unwrap_or(DEFAULT_WATERWAYS_Z_METERS as f32),
            )?;
            paths.push(NetworkPath {
                mode: TransportMode::Water,
                index,
                entry_id: path.class.entry_id(),
                points: &path.points,
                order: path.order,
                z,
            });
        }
        // `order` is all-or-none, unique and in range across every transport path; the rule
        // owner is shared with format validation.
        let orders: Vec<Option<i64>> = paths.iter().map(|path| path.order.map(i64::from)).collect();
        let emission_order = resolve_transport_order(&orders).map_err(|error| match error {
            TransportOrderError::Missing { index } => RoadNetworkError::MissingOrder {
                mode: paths[index].mode.as_str(),
                path: paths[index].index,
            },
            TransportOrderError::OutOfRange { index, order } => RoadNetworkError::OrderOutOfRange {
                mode: paths[index].mode.as_str(),
                path: paths[index].index,
                order: u32::try_from(order).unwrap_or(u32::MAX),
            },
            TransportOrderError::Duplicate { second, order, .. } => {
                RoadNetworkError::DuplicateOrder {
                    mode: paths[second].mode.as_str(),
                    path: paths[second].index,
                    order,
                }
            }
        })?;
        let mut points: Vec<[f32; 3]> = Vec::new();
        let mut point_index: HashMap<(TransportMode, u32, u32), u32> = HashMap::new();
        let mut routes = Vec::with_capacity(paths.len());
        let mut segments: Vec<NetworkSegment> = Vec::new();
        for &emission_index in &emission_order {
            let path = &paths[emission_index];
            if path.points.len() < 2 {
                return Err(RoadNetworkError::RoadTooShort {
                    road: path.index,
                    points: path.points.len(),
                });
            }
            let mut slots = Vec::with_capacity(path.points.len());
            let mut previous_key: Option<(u32, u32)> = None;
            for (vertex_index, point) in path.points.iter().enumerate() {
                let x = point[0] as f32;
                let y = point[1] as f32;
                if !x.is_finite() || !y.is_finite() {
                    return Err(RoadNetworkError::NonFinite {
                        road: path.index,
                        vertex: vertex_index,
                    });
                }
                let xy_key = (normalized_bits(x), normalized_bits(y));
                if previous_key == Some(xy_key) {
                    return Err(RoadNetworkError::ZeroLengthSegment {
                        road: path.index,
                        segment: vertex_index - 1,
                    });
                }
                previous_key = Some(xy_key);
                let key = (path.mode, xy_key.0, xy_key.1);
                let slot = match point_index.get(&key) {
                    Some(&slot) => slot,
                    None => {
                        let slot = u32::try_from(points.len())
                            .map_err(|_| PathSetError::CountOverflow { field: "point" })?;
                        points.push([x, y, path.z]);
                        point_index.insert(key, slot);
                        slot
                    }
                };
                slots.push(slot);
            }
            for pair in slots.windows(2) {
                if path.mode == TransportMode::Road {
                    segments.push(NetworkSegment {
                        start: pair[0],
                        end: pair[1],
                        entry_id: path.entry_id,
                    });
                }
            }
            routes.push(NetworkRoute {
                mode: path.mode,
                entry_id: path.entry_id,
                points: slots,
            });
        }
        let (road_adj, road_vertices, stub_crossings) = build_road_graph_index(&points, &segments);
        Ok(Self {
            elevation: road_elevation,
            points,
            routes,
            segments,
            road_adj,
            road_vertices,
            stub_crossings,
        })
    }

    /// Default road elevation (`z`) for paths without `zMeters` and road-level units in metres.
    pub fn elevation(&self) -> f32 {
        self.elevation
    }

    /// Welded region-frame point count.
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Authored road path count (rail/water paths excluded).
    pub fn road_count(&self) -> usize {
        self.routes
            .iter()
            .filter(|route| route.mode == TransportMode::Road)
            .count()
    }

    /// Road segment count (one per consecutive vertex pair of every road; rail/water excluded).
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Encode the site-0 road network (region coordinates) as an EcoPathSet v6 container.
    ///
    /// The path set contains every road, rail and waterway path in emission order with its exact
    /// native entry id; road paths split at junctions as documented in
    /// [`crate::schema4::synthesis::PathSetRoute`] and the path-set encoder.
    ///
    /// # Errors
    ///
    /// Propagates [`PathSetError`] from the path-set encoder.
    pub fn region_path_set(&self) -> Result<Vec<u8>, PathSetError> {
        encode_pathset(&self.region_routes(), PathSetTangentMode::Smooth)
    }

    /// Encode the city-state road network (region network translated by `-origin`) as an
    /// EcoPathSet v6 container. City states carry the whole region road graph; no city-local
    /// corridor is added when roads are authored.
    ///
    /// # Errors
    ///
    /// Propagates [`PathSetError`] from the path-set encoder.
    pub fn city_path_set(&self, origin: [f32; 2]) -> Result<Vec<u8>, PathSetError> {
        encode_pathset(&self.city_routes(origin), PathSetTangentMode::Smooth)
    }

    /// Region-frame routes (region coordinates) for the region path set.
    fn region_routes(&self) -> Vec<PathSetRoute> {
        self.routes
            .iter()
            .map(|route| PathSetRoute {
                entry_id: route.entry_id,
                vertices: route
                    .points
                    .iter()
                    .map(|&slot| self.points[slot as usize])
                    .collect(),
            })
            .collect()
    }

    /// City-frame routes: every region vertex translated by `-origin` (`z` unchanged).
    fn city_routes(&self, origin: [f32; 2]) -> Vec<PathSetRoute> {
        self.routes
            .iter()
            .map(|route| PathSetRoute {
                entry_id: route.entry_id,
                vertices: route
                    .points
                    .iter()
                    .map(|&slot| {
                        let point = self.points[slot as usize];
                        [point[0] - origin[0], point[1] - origin[1], point[2]]
                    })
                    .collect(),
            })
            .collect()
    }

    /// City-local segments (`point - origin`) used by portal rotation, edge markers and tests.
    pub fn city_segments(&self, origin: [f32; 2]) -> Vec<RoadSegment2> {
        self.segments
            .iter()
            .map(|segment| {
                let start = self.points[segment.start as usize];
                let end = self.points[segment.end as usize];
                RoadSegment2 {
                    start: [start[0] - origin[0], start[1] - origin[1]],
                    end: [end[0] - origin[0], end[1] - origin[1]],
                    entry_id: segment.entry_id,
                }
            })
            .collect()
    }

    /// Region-frame segments.
    pub fn region_segments(&self) -> Vec<RoadSegment2> {
        self.city_segments([0.0, 0.0])
    }

    /// City-local rail segments (`point - origin`) from every route whose mode is
    /// [`TransportMode::Rail`]. Road segments are never included.
    pub fn city_rail_segments(&self, origin: [f32; 2]) -> Vec<RoadSegment2> {
        let mut out = Vec::new();
        for route in &self.routes {
            if route.mode != TransportMode::Rail {
                continue;
            }
            for pair in route.points.windows(2) {
                let start = self.points[pair[0] as usize];
                let end = self.points[pair[1] as usize];
                out.push(RoadSegment2 {
                    start: [start[0] - origin[0], start[1] - origin[1]],
                    end: [end[0] - origin[0], end[1] - origin[1]],
                    entry_id: route.entry_id,
                });
            }
        }
        out
    }

    /// Placement `(position, rotation)` for the local rail portal on the authored rail network.
    ///
    /// Scans every [`TransportMode::Rail`] route segment, clips it in 2D to the city plot
    /// `[-hx, hx] x [-hy, hy]` (Liang-Barsky), and picks the boundary entry point when the rail
    /// crosses the plot border, or the point nearest the border when the whole segment lies
    /// inside. The returned position is city-local `[x, y, z]` with `z` linearly interpolated
    /// along the segment; the rotation is the outward-tangent matrix
    /// `[oy, -ox, 0, ox, oy, 0, 0, 0, 1]` (det `+1`). Returns `None` when no rail segment
    /// intersects the plot or the segment has zero length.
    pub fn rail_portal_placement(
        &self,
        origin: [f32; 2],
        city_half: [f32; 2],
    ) -> Option<([f32; 3], [f32; 9])> {
        let hx = city_half[0];
        let hy = city_half[1];
        if !(hx.is_finite() && hy.is_finite() && hx > 0.0 && hy > 0.0) {
            return None;
        }
        let mut best: Option<([f32; 3], [f32; 9])> = None;
        for route in &self.routes {
            if route.mode != TransportMode::Rail {
                continue;
            }
            for pair in route.points.windows(2) {
                let a = self.points[pair[0] as usize];
                let b = self.points[pair[1] as usize];
                let p0 = [a[0] - origin[0], a[1] - origin[1], a[2]];
                let p1 = [b[0] - origin[0], b[1] - origin[1], b[2]];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = dx.hypot(dy);
                if len <= 1e-9 {
                    continue;
                }
                let Some((t0, t1)) = clip_segment_to_rect(p0[0], p0[1], p1[0], p1[1], hx, hy)
                else {
                    continue;
                };
                let (t, outward) = if t0 > 0.0 {
                    (t0, (-dx / len, -dy / len))
                } else if t1 < 1.0 {
                    (t1, (dx / len, dy / len))
                } else {
                    let e0 = (hx - p0[0].abs()).min(hy - p0[1].abs());
                    let e1 = (hx - p1[0].abs()).min(hy - p1[1].abs());
                    let chosen_t = if e0 <= e1 { t0 } else { t1 };
                    let cx = p0[0] + chosen_t * dx;
                    let cy = p0[1] + chosen_t * dy;
                    let (mut ox, mut oy) = (dx / len, dy / len);
                    if ox * cx + oy * cy < 0.0 {
                        ox = -ox;
                        oy = -oy;
                    }
                    (chosen_t, (ox, oy))
                };
                let px = p0[0] + t * dx;
                let py = p0[1] + t * dy;
                let pz = p0[2] + t * (p1[2] - p0[2]);
                let (ox, oy) = outward;
                let rot = [oy, -ox, 0.0, ox, oy, 0.0, 0.0, 0.0, 1.0];
                let candidate = ([px, py, pz], rot);
                let replace = match best {
                    None => true,
                    Some((prev, _)) => {
                        let prev_edge = (hx - prev[0].abs()).min(hy - prev[1].abs());
                        let cur_edge = (hx - px.abs()).min(hy - py.abs());
                        cur_edge < prev_edge
                    }
                };
                if replace {
                    best = Some(candidate);
                }
            }
        }
        best
    }

    /// Outward-tangent rotation for a RoadPortal or edge marker at `portal_local` (city-local
    /// coordinates). Returns `None` when no portal-attachable segment exists.
    /// Place native interchange markers (`0x30360939`) for every Vanilla-style `3 × stub`
    /// (`0x7BCA0112`) T-prefab whose stem terminates within `600.0 m` of the city box border
    /// centered at `origin` with half-extents `city_half`.
    ///
    /// Matches retail Rockyway Ridge (`region 121`, city `1029`): each marker sits `40.0 m` back
    /// from the stem's outer endpoint `P` (`88.0 m` from the shared 3-way `stub` junction `C`)
    /// at the stem's elevation, rotated with row 1 (`+Y`) pointing back toward the highway
    /// (`-stem_dir`).
    pub fn interchange_marker_placements(
        &self,
        origin: [f32; 2],
        city_half: [f32; 2],
    ) -> Vec<([f32; 3], [f32; 9])> {
        const MARKER_BACK_FROM_PORTAL_METERS: f32 = 40.0;
        const MAX_OUTSIDE_BORDER_METERS: f32 = 20_000.0;

        if !valid_city_half(city_half) {
            return Vec::new();
        }
        let [hx, hy] = city_half;
        let mut out = Vec::new();
        for crossing in &self.stub_crossings {
            let p_pt = self.points[crossing.stem_end as usize];
            let [stem_x, stem_y] = crossing.stem_dir;
            let local_px = p_pt[0] - origin[0];
            let local_py = p_pt[1] - origin[1];
            let outside_x = (local_px.abs() - hx).max(0.0);
            let outside_y = (local_py.abs() - hy).max(0.0);
            if outside_x.hypot(outside_y) > MAX_OUTSIDE_BORDER_METERS {
                continue;
            }
            let pos = [
                p_pt[0] - MARKER_BACK_FROM_PORTAL_METERS * stem_x - origin[0],
                p_pt[1] - MARKER_BACK_FROM_PORTAL_METERS * stem_y - origin[1],
                p_pt[2],
            ];
            let ox = -stem_x;
            let oy = -stem_y;
            let rot = [oy, -ox, 0.0, ox, oy, 0.0, 0.0, 0.0, 1.0];
            out.push((pos, rot));
        }
        out
    }

    /// Outward-tangent portal rotation for `portal_local` relative to `origin`.
    pub fn portal_rotation(
        &self,
        portal_id: u32,
        origin: [f32; 2],
        portal_local: [f32; 2],
    ) -> Option<[f32; 9]> {
        portal_rotation_for_segments(portal_id, portal_local, &self.city_segments(origin))
    }

    /// Resolved elevation (`z`) at a RoadPortal attachment point (`portal_local`, city-local
    /// coordinates), interpolated along the nearest portal-attachable road segment.
    ///
    /// Uses the same nearest-segment selection as [`Self::portal_rotation`] (the single-owner
    /// attachable predicate). A path without `zMeters` resolves to [`Self::elevation`]; a portal at
    /// a welded junction takes the welded point elevation. Returns `None` when no portal-attachable
    /// segment exists.
    pub fn portal_elevation(&self, origin: [f32; 2], portal_local: [f32; 2]) -> Option<f32> {
        let segments = self.city_segments(origin);
        let nearest = nearest_attachable(&segments, portal_local)?;
        let (_, t, _) = project(portal_local, segments[nearest.segment]);
        let graph = self.segments[nearest.segment];
        let start_z = self.points[graph.start as usize][2];
        let end_z = self.points[graph.end as usize][2];
        Some(start_z + t * (end_z - start_z))
    }

    /// Resolved elevation at `marker` on the city-local exit-trail edge `start -> end`.
    ///
    /// The trail is built from road segments; the carrying segment is the one with the smallest
    /// summed projection error for both edge endpoints and the marker (the portal endpoint may sit
    /// up to the 1.001 m portal tolerance off its road), and its welded endpoint elevations are
    /// interpolated at the marker. Returns `None` when the network has no road segments.
    fn trail_edge_elevation(
        &self,
        origin: [f32; 2],
        start: [f32; 2],
        end: [f32; 2],
        marker: [f32; 2],
    ) -> Option<f32> {
        let segments = self.city_segments(origin);
        let mut best: Option<(f32, f32)> = None;
        for (index, &segment) in segments.iter().enumerate() {
            let (_, _, start_error) = project(start, segment);
            let (_, _, end_error) = project(end, segment);
            let (_, t_marker, marker_error) = project(marker, segment);
            let error = start_error + end_error + marker_error;
            if best.is_none_or(|(best_error, _)| error < best_error) {
                let graph = self.segments[index];
                let start_z = self.points[graph.start as usize][2];
                let end_z = self.points[graph.end as usize][2];
                best = Some((error, start_z + t_marker * (end_z - start_z)));
            }
        }
        best.map(|(_, z)| z)
    }

    /// Place the city's edge marker on the portal road, 80 m inside the city box border.
    ///
    /// The marker direction follows the road from the portal toward the **nearest chain endpoint**
    /// (a degree-1 vertex reached by walking through degree-2 vertices). The walk follows every
    /// road class (an `access`, `city-spur` or `great-works-access` piece is still a road segment),
    /// so a Confluence-style hub whose road reaches the city border through an access piece still
    /// places its marker; it stops at a multi-branch junction (not a unique chain endpoint). The
    /// portal is treated as a split point of the nearest portal-attachable segment; when the portal
    /// sits exactly on a road vertex, every road branch from that vertex is explored, so a portal at a T-junction
    /// chooses the branch with the nearest degree-1 endpoint (Fixture A `B2`/`C2` head south even
    /// though the literal portal rotation at the junction is identity). The chosen trail is walked
    /// to the first city box border crossing (`|x| = city_half[0]` or `|y| = city_half[1]`), the
    /// marker is placed [`EDGE_MARKER_INSET_METERS`] back along that trail, and its rotation is
    /// the outward tangent of the trail segment carrying the marker, pointing toward the city
    /// border (any road class, so a marker on a bent `access`/`city-spur`/`great-works-access`
    /// exit follows that exit's own heading, and an outside portal points from the marker back
    /// toward the border entry; `+Y` = row 1 is outward, `det = +1`). Only the trail start uses
    /// the portal-attachable set.
    /// The box half extents are the city's own (`[width/2, height/2]`), so a 4 km city uses
    /// `[2048, 2048]` and an 8 km city `[4096, 4096]`; `z` is the exit-trail path elevation at the
    /// marker (falling back to the road elevation when that path omits `zMeters`).
    ///
    /// Returns `None` when no road branch reaches a degree-1 chain endpoint, when the portal is off
    /// the road (or not on a portal-attachable segment within `PORTAL_ON_ROAD_TOLERANCE_METERS`),
    /// when the trail never leaves the box, or when the in-box trail is shorter than the 80 m inset.
    pub fn edge_marker(
        &self,
        origin: [f32; 2],
        portal_region: [f32; 2],
        city_half: [f32; 2],
    ) -> Option<EdgeMarkerLocal> {
        let [half_x, half_y] = city_half;
        if !(half_x.is_finite()
            && half_y.is_finite()
            && half_x > EDGE_MARKER_INSET_METERS
            && half_y > EDGE_MARKER_INSET_METERS)
        {
            return None;
        }
        let trail = self.portal_trail(origin, portal_region)?;
        self.edge_marker_from_trail(origin, &trail, city_half)
    }

    /// Resolve a city's edge marker, highway junction and road portal from a single portal-trail
    /// walk.
    ///
    /// Returns `None` when `city_half` is invalid, the trail cannot be traced, the edge marker
    /// cannot be placed, or neither [`Self::highway_entry`] nor [`Self::highway_junction`] yields a
    /// junction placement.
    pub fn resolve_city_entry(
        &self,
        origin: [f32; 2],
        portal_region: [f32; 2],
        city_half: [f32; 2],
        authored_portal: EdgeMarkerLocal,
    ) -> Option<CityRoadEntry> {
        let [half_x, half_y] = city_half;
        if !(half_x.is_finite()
            && half_y.is_finite()
            && half_x > EDGE_MARKER_INSET_METERS
            && half_y > EDGE_MARKER_INSET_METERS)
        {
            return None;
        }
        let trail = self.portal_trail(origin, portal_region)?;
        let edge_marker = self.edge_marker_from_trail(origin, &trail, city_half)?;
        let (junction, portal) = match self.highway_entry_from_trail(origin, &trail, city_half) {
            Some(entry) => (entry.junction, entry.portal),
            None => (
                self.highway_junction_from_trail(origin, &trail, city_half)?,
                authored_portal,
            ),
        };
        Some(CityRoadEntry {
            edge_marker,
            junction,
            portal,
        })
    }

    /// Place the edge marker along an already-resolved city-local portal trail.
    fn edge_marker_from_trail(
        &self,
        origin: [f32; 2],
        trail: &[[f32; 2]],
        city_half: [f32; 2],
    ) -> Option<EdgeMarkerLocal> {
        let [half_x, half_y] = city_half;
        // Find where the trail crosses the closed city box [-half_x, half_x] x [-half_y, half_y].
        let inside = |p: [f32; 2]| p[0].abs() <= half_x && p[1].abs() <= half_y;
        let on_border = |p: [f32; 2]| p[0].abs() == half_x || p[1].abs() == half_y;
        let (polyline, marker, outward_toward_end) = if inside(trail[0]) {
            // Portal inside (or on) the box: walk to the first border exit, then step the inset back
            // along the trail from that exit.
            let mut polyline: Vec<[f32; 2]> = vec![trail[0]];
            let mut found_exit = false;
            for pair in trail.windows(2) {
                let (current, next) = (pair[0], pair[1]);
                if !inside(current) {
                    return None;
                }
                if inside(next) {
                    polyline.push(next);
                    if on_border(next) {
                        found_exit = true;
                        break;
                    }
                    continue;
                }
                let exit = box_exit(current, next, city_half)?;
                polyline.push(exit);
                found_exit = true;
                break;
            }
            if !found_exit {
                return None;
            }
            let marker = back_off_polyline(&polyline, EDGE_MARKER_INSET_METERS)?;
            (polyline, marker, true)
        } else {
            // Retail Confluence city-1027 has its hub/portal outside the city box and a spur that
            // enters the box and ends inside. Find the first outside-to-inside border crossing and
            // place the marker `EDGE_MARKER_INSET_METERS` inward from that entry along the trail.
            let entry_index = trail
                .windows(2)
                .position(|pair| !inside(pair[0]) && inside(pair[1]))?;
            let entry = box_entry(trail[entry_index], trail[entry_index + 1], city_half)?;
            let mut polyline = vec![entry];
            polyline.extend_from_slice(&trail[entry_index + 1..]);
            let marker = advance_polyline(&polyline, EDGE_MARKER_INSET_METERS)?;
            (polyline, marker, false)
        };
        let (outward, marker_edge) =
            edge_marker_outward_direction(&polyline, marker, outward_toward_end)?;
        let rotation = rotation_for_outward(outward);
        let (edge_start, edge_end) = (polyline[marker_edge], polyline[marker_edge + 1]);
        let z = self
            .trail_edge_elevation(origin, edge_start, edge_end, marker)
            .unwrap_or(self.elevation);
        Some(EdgeMarkerLocal {
            position: [marker[0], marker[1], z],
            rotation,
        })
    }

    /// Road trail from the portal to the nearest chain endpoint in city-local coordinates, as
    /// described on [`Self::edge_marker`], using the precomputed road adjacency index.
    fn portal_trail(&self, origin: [f32; 2], portal_region: [f32; 2]) -> Option<Vec<[f32; 2]>> {
        let local = |slot: u32| {
            let point = self.points[slot as usize];
            [point[0] - origin[0], point[1] - origin[1]]
        };
        let portal_local = [portal_region[0] - origin[0], portal_region[1] - origin[1]];
        let mut best_seg: Option<(usize, [f32; 2], f32)> = None;
        for (index, segment) in self.segments.iter().enumerate() {
            if !is_portal_attachable_entry(segment.entry_id) {
                continue;
            }
            let seg2 = RoadSegment2 {
                start: local(segment.start),
                end: local(segment.end),
                entry_id: segment.entry_id,
            };
            let (projection, _, dist) = project(portal_local, seg2);
            if best_seg.is_none_or(|(_, _, best_dist)| dist < best_dist) {
                best_seg = Some((index, projection, dist));
            }
        }
        let (nearest_index, projection, nearest_dist) = best_seg?;
        if nearest_dist > PORTAL_ON_ROAD_TOLERANCE_METERS {
            return None;
        }
        let segment = self.segments[nearest_index];
        let start_local = local(segment.start);
        let end_local = local(segment.end);
        // A portal within epsilon of a segment endpoint is treated as sitting on that vertex: every
        // road branch incident to the vertex is a candidate direction.
        let vertex = if distance(portal_local, start_local) <= PORTAL_VERTEX_EPSILON_METERS {
            Some(segment.start)
        } else if distance(portal_local, end_local) <= PORTAL_VERTEX_EPSILON_METERS {
            Some(segment.end)
        } else {
            None
        };
        let mut best: Option<(f32, Vec<[f32; 2]>)> = None;
        let mut consider = |initial_len: f32,
                            initial_trail: Vec<[f32; 2]>,
                            far: u32,
                            previous_segment: u32| {
            let Some((extra, intermediates)) =
                self.walk_to_endpoint_indexed(far, previous_segment)
            else {
                return;
            };
            let total = initial_len + extra;
            if best
                .as_ref()
                .is_none_or(|(best_total, _)| total < *best_total)
            {
                let mut trail = initial_trail;
                trail.extend(intermediates.into_iter().map(local));
                best = Some((total, trail));
            }
        };
        match vertex {
            Some(slot) => {
                let origin_pt = local(slot);
                for adj in &self.road_adj[slot as usize] {
                    let far_pt = local(adj.to);
                    consider(adj.length, vec![origin_pt, far_pt], adj.to, adj.segment);
                }
            }
            None => {
                for far in [segment.start, segment.end] {
                    let far_pt = local(far);
                    consider(
                        distance(projection, far_pt),
                        vec![projection, far_pt],
                        far,
                        nearest_index as u32,
                    );
                }
            }
        }
        best.map(|(_, trail)| trail)
    }

    /// Walk from `vertex` away from `previous_segment` through degree-2 road vertices using
    /// [`Self::road_adj`].
    fn walk_to_endpoint_indexed(
        &self,
        vertex: u32,
        previous_segment: u32,
    ) -> Option<(f32, Vec<u32>)> {
        let mut current = vertex;
        let mut previous = previous_segment;
        let mut walked = 0.0_f32;
        let mut intermediates = Vec::new();
        for _ in 0..self.segments.len() {
            let mut found = None;
            let mut count = 0usize;
            for adj in &self.road_adj[current as usize] {
                if adj.segment == previous {
                    continue;
                }
                count += 1;
                found = Some(*adj);
            }
            if count == 0 {
                return Some((walked, intermediates));
            }
            if count > 1 {
                return None;
            }
            let next = found.expect("count 1 implies one continuation");
            walked += next.length;
            current = next.to;
            previous = next.segment;
            intermediates.push(current);
        }
        None
    }

    /// Place the city's highway junction (`0xCDC29DB0`) and road portal (`0xA70FD2CA`) as the
    /// retail first states do.
    ///
    /// The junction stands on the entry node: the first vertex of the trail
    /// [`Self::edge_marker`] follows where exactly one `highway`/`stub` piece meets exactly one
    /// `access`/`city-spur` piece that leads into the city box, on or outside the city box border.
    /// It faces along the entry piece, into the city.
    ///
    /// The road portal stands outside the city box on the crossing nearest to the junction by
    /// road, but at least [`PORTAL_JUNCTION_MIN_METERS`] away. A crossing is a vertex of exactly
    /// three `stub` pieces, two of which run straight on; the portal faces along the one that
    /// leads away from the city. On a highway without such a crossing the portal stands on a
    /// portal-attachable road piece about [`PORTAL_JUNCTION_METERS`] from the junction, never on a
    /// piece that touches the junction, and faces away from it.
    ///
    /// Returns `None` when `city_half` is invalid, the road has no entry node, or the highway
    /// beyond it is too short.
    pub fn highway_entry(
        &self,
        origin: [f32; 2],
        portal_region: [f32; 2],
        city_half: [f32; 2],
    ) -> Option<HighwayEntry> {
        if !valid_city_half(city_half) {
            return None;
        }
        let trail = self.portal_trail(origin, portal_region)?;
        self.highway_entry_from_trail(origin, &trail, city_half)
    }

    /// Place the highway junction and road portal using an already-resolved city-local trail.
    fn highway_entry_from_trail(
        &self,
        origin: [f32; 2],
        trail: &[[f32; 2]],
        city_half: [f32; 2],
    ) -> Option<HighwayEntry> {
        const STRAIGHT_ON_DOT: f32 = -0.95;
        let local = |slot: u32| {
            let point = self.points[slot as usize];
            [point[0] - origin[0], point[1] - origin[1]]
        };
        let within_box = |p: [f32; 2]| p[0].abs() < city_half[0] && p[1].abs() < city_half[1];
        let (node, far) = trail.iter().enumerate().find_map(|(index, &vertex)| {
            if within_box(vertex) {
                return None;
            }
            // Look up degree-2 road vertices only via the precomputed road index.
            let slot = self
                .road_vertices
                .iter()
                .copied()
                .find(|&slot| distance(local(slot), vertex) <= PORTAL_VERTEX_EPSILON_METERS)?;
            let arms = &self.road_adj[slot as usize];
            let &[first, second] = arms.as_slice() else {
                return None;
            };
            let spur = match (is_highway_entry_id(first.entry_id), is_highway_entry_id(second.entry_id)) {
                (true, false) if is_entry_id(second.entry_id) => second,
                (false, true) if is_entry_id(first.entry_id) => first,
                _ => return None,
            };
            let node_pt = local(slot);
            let far_pt = local(spur.to);
            let spur_seg = RoadSegment2 {
                start: node_pt,
                end: far_pt,
                entry_id: spur.entry_id,
            };
            let follows_spur = |p: [f32; 2]| {
                distance(p, far_pt) <= PORTAL_VERTEX_EPSILON_METERS
                    || project(p, spur_seg).2 <= PORTAL_ON_ROAD_TOLERANCE_METERS
            };
            // The trail must leave the node along the entry piece and enter the city box.
            let inward: Vec<[f32; 2]> = if trail.get(index + 1).is_some_and(|&p| follows_spur(p)) {
                trail[index..].to_vec()
            } else if index > 0 && follows_spur(trail[index - 1]) {
                trail[..=index].iter().rev().copied().collect()
            } else {
                return None;
            };
            let [half_x, half_y] = city_half.map(|half| half - PORTAL_VERTEX_EPSILON_METERS);
            let enters = inward.windows(2).any(|pair| {
                let ([x0, y0], [x1, y1]) = (pair[0], pair[1]);
                clip_segment_to_rect(x0, y0, x1, y1, half_x, half_y).is_some()
            });
            enters.then_some((slot, spur.to))
        })?;
        let junction = EdgeMarkerLocal {
            position: [local(node)[0], local(node)[1], self.points[node as usize][2]],
            rotation: rotation_for_outward(unit_direction(local(node), local(far))?),
        };

        // Shortest road distance from the node over every road piece that does not enter a city or
        // a Great Work, using a BinaryHeap over the road adjacency index.
        let is_through_entry = |entry_id: u32| {
            !is_entry_id(entry_id) && entry_id != RoadClass::GreatWorksAccess.entry_id()
        };
        let mut reached = vec![f32::INFINITY; self.points.len()];
        let mut heap = BinaryHeap::new();
        reached[node as usize] = 0.0;
        heap.push(HeapState {
            dist: 0.0,
            slot: node,
        });
        while let Some(HeapState { dist, slot }) = heap.pop() {
            if dist > reached[slot as usize] {
                continue;
            }
            for adj in &self.road_adj[slot as usize] {
                if !is_through_entry(adj.entry_id) {
                    continue;
                }
                let next_dist = dist + adj.length;
                if next_dist < reached[adj.to as usize] {
                    reached[adj.to as usize] = next_dist;
                    heap.push(HeapState {
                        dist: next_dist,
                        slot: adj.to,
                    });
                }
            }
        }
        let outside_box = |p: [f32; 2]| p[0].abs() > city_half[0] || p[1].abs() > city_half[1];
        let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
        let crossing = self
            .stub_crossings
            .iter()
            .filter(|crossing| {
                let road = reached[crossing.slot as usize];
                crossing.highway_dot < STRAIGHT_ON_DOT
                    && road.is_finite()
                    && road >= PORTAL_JUNCTION_MIN_METERS
                    && outside_box(local(crossing.slot))
            })
            .min_by(|a, b| reached[a.slot as usize].total_cmp(&reached[b.slot as usize]))
            .map(|crossing| {
                let slot_local = local(crossing.slot);
                let [first, second] = crossing.highway_arms;
                let direction = if dot(first, slot_local) >= dot(second, slot_local) {
                    first
                } else {
                    second
                };
                (crossing.slot, direction)
            });
        let (position, direction) = match crossing {
            Some((slot, direction)) => {
                let [x, y] = local(slot);
                ([x, y, self.points[slot as usize][2]], direction)
            }
            None => self
                .segments
                .iter()
                .filter(|segment| {
                    is_portal_attachable_entry(segment.entry_id)
                        && segment.start != node
                        && segment.end != node
                })
                .filter_map(|segment| {
                    // Walk the piece from the end that is nearer to the junction.
                    let (near, far) =
                        if reached[segment.start as usize] <= reached[segment.end as usize] {
                            (segment.start, segment.end)
                        } else {
                            (segment.end, segment.start)
                        };
                    let start = reached[near as usize];
                    if !start.is_finite() {
                        return None;
                    }
                    let (from, to) = (local(near), local(far));
                    let direction = unit_direction(from, to)?;
                    let size = distance(from, to);
                    // Stay clear of both ends: at most 100 m, or the middle of a short piece.
                    let clear = size.min(200.0) / 2.0;
                    let along = (PORTAL_JUNCTION_METERS - start).clamp(clear, size - clear);
                    // The far end can be nearer over another road.
                    let road = (start + along).min(reached[far as usize] + size - along);
                    let ratio = along / size;
                    let (from_z, to_z) =
                        (self.points[near as usize][2], self.points[far as usize][2]);
                    let position = [
                        from[0] + ratio * (to[0] - from[0]),
                        from[1] + ratio * (to[1] - from[1]),
                        from_z + ratio * (to_z - from_z),
                    ];
                    (road >= PORTAL_JUNCTION_MIN_METERS
                        && outside_box([position[0], position[1]]))
                    .then_some(((road - PORTAL_JUNCTION_METERS).abs(), position, direction))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, position, direction)| (position, direction))?,
        };
        Some(HighwayEntry {
            junction,
            portal: EdgeMarkerLocal {
                position,
                rotation: rotation_for_outward(direction),
            },
        })
    }

    /// Place the highway junction of a city whose road has no entry node (see
    /// [`Self::highway_entry`]): on the entry road,
    /// [`JUNCTION_OUTSET_METERS`] outside the city box border, facing into the city.
    ///
    /// The road is the trail [`Self::edge_marker`] follows. For a portal outside the box the
    /// junction lies between the portal and the border; for a portal inside the box it lies beyond
    /// the border crossing. When the road outside the box is too short, the junction moves to the
    /// middle of that part, or onto the border when the road ends there.
    ///
    /// Returns `None` when `city_half` is invalid or in the cases in which [`Self::edge_marker`]
    /// finds no border crossing.
    pub fn highway_junction(
        &self,
        origin: [f32; 2],
        portal_region: [f32; 2],
        city_half: [f32; 2],
    ) -> Option<EdgeMarkerLocal> {
        if !valid_city_half(city_half) {
            return None;
        }
        let trail = self.portal_trail(origin, portal_region)?;
        self.highway_junction_from_trail(origin, &trail, city_half)
    }

    /// Place the fallback highway junction using an already-resolved city-local portal trail.
    fn highway_junction_from_trail(
        &self,
        origin: [f32; 2],
        trail: &[[f32; 2]],
        city_half: [f32; 2],
    ) -> Option<EdgeMarkerLocal> {
        let [half_x, half_y] = city_half;
        let inside = |p: [f32; 2]| p[0].abs() <= half_x && p[1].abs() <= half_y;
        let on_border = |p: [f32; 2]| p[0].abs() == half_x || p[1].abs() == half_y;
        // Part of the trail outside the box, ordered from the border outward.
        let mut outside: Vec<[f32; 2]> = Vec::new();
        // Road vertices inside the box, nearest the border first.
        let within: Vec<[f32; 2]>;
        if inside(trail[0]) {
            let index = trail
                .windows(2)
                .position(|pair| on_border(pair[1]) || !inside(pair[1]))?;
            let (current, next) = (trail[index], trail[index + 1]);
            within = trail[..=index].iter().rev().copied().collect();
            if inside(next) {
                // The road reaches the border at a vertex.
                outside.extend_from_slice(&trail[index + 1..]);
            } else {
                outside.push(box_exit(current, next, city_half)?);
                outside.extend_from_slice(&trail[index + 1..]);
            }
        } else {
            let index = trail
                .windows(2)
                .position(|pair| !inside(pair[0]) && inside(pair[1]))?;
            outside.push(box_entry(trail[index], trail[index + 1], city_half)?);
            outside.extend(trail[..=index].iter().rev());
            within = trail[index + 1..].to_vec();
        }
        // Keep only the first stretch outside: stop where the road touches the box again.
        let mut stretch = vec![outside[0]];
        for pair in outside.windows(2) {
            if stretch.len() == 1 {
                // The box is convex: a road that starts back into it is inside right away.
                let step = (1.0 / distance(pair[0], pair[1]).max(1.0)).min(0.5);
                let ahead = [
                    pair[0][0] + step * (pair[1][0] - pair[0][0]),
                    pair[0][1] + step * (pair[1][1] - pair[0][1]),
                ];
                if inside(ahead) {
                    break;
                }
            } else if let Some(entry) = box_entry(pair[0], pair[1], city_half) {
                stretch.push(entry);
                break;
            }
            stretch.push(pair[1]);
        }
        let outside = stretch;
        let available: f32 = outside.windows(2).map(|pair| distance(pair[0], pair[1])).sum();
        let (position, inward, edge) = if available > 1e-3 {
            let position = advance_polyline(&outside, JUNCTION_OUTSET_METERS.min(available / 2.0))?;
            let (inward, edge) = edge_marker_outward_direction(&outside, position, false)?;
            (position, inward, [outside[edge], outside[edge + 1]])
        } else {
            // Nothing beyond the border: use the last road piece that leads to it.
            let border = outside[0];
            let before = within
                .into_iter()
                .find(|&point| distance(point, border) > 1e-3)?;
            let length = distance(before, border);
            let inward = [
                (before[0] - border[0]) / length,
                (before[1] - border[1]) / length,
            ];
            (border, inward, [before, border])
        };
        let z = self
            .trail_edge_elevation(origin, edge[0], edge[1], position)
            .unwrap_or(self.elevation);
        Some(EdgeMarkerLocal {
            position: [position[0], position[1], z],
            rotation: rotation_for_outward(inward),
        })
    }

    /// Connected component id per welded point slot (in point-slot order).
    pub fn components(&self) -> Vec<usize> {
        let mut parent: Vec<usize> = (0..self.points.len()).collect();
        // Union-find root of `node` with path halving.
        fn find(parent: &mut [usize], mut node: usize) -> usize {
            while parent[node] != node {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            node
        }
        for segment in &self.segments {
            let a = find(&mut parent, segment.start as usize);
            let b = find(&mut parent, segment.end as usize);
            if a != b {
                parent[a] = b;
            }
        }
        let mut compact: HashMap<usize, usize> = HashMap::new();
        let mut ids = Vec::with_capacity(self.points.len());
        for slot in 0..self.points.len() {
            let root = find(&mut parent, slot);
            let next = compact.len();
            let id = *compact.entry(root).or_insert(next);
            ids.push(id);
        }
        ids
    }

    /// Fail-closed cross-check of the weld-only EGB graph against the authored
    /// `RegionConnectivity` partition and external flags.
    ///
    /// `portals` are region-frame coordinates in city binding order; `great_works` and
    /// `edge_markers` are region-frame coordinates in their binding order.
    ///
    /// # Errors
    ///
    /// Returns [`RoadNetworkError::ConnectivityLength`] for mismatched input lengths,
    /// [`RoadNetworkError::PortalOffRoad`] when a portal is not within
    /// [`PORTAL_ON_ROAD_TOLERANCE_METERS`], and [`RoadNetworkError::ConnectivityMismatch`] when
    /// the city/Great-Works component partition or external flags disagree with `expected`.
    pub fn check_connectivity(
        &self,
        region_extent: [f64; 2],
        portals: &[[f32; 2]],
        great_works: &[[f32; 2]],
        edge_markers: &[[f32; 2]],
        expected: &ConnectivityExpectation<'_>,
    ) -> Result<(), RoadNetworkError> {
        let city_count = expected.city_components.len();
        let gw_count = expected.great_work_components.len();
        let check_len = |field: &'static str, actual: usize, want: usize| {
            if actual != want {
                Err(RoadNetworkError::ConnectivityLength {
                    field,
                    expected: want,
                    actual,
                })
            } else {
                Ok(())
            }
        };
        check_len("city_components", city_count, portals.len())?;
        check_len(
            "city_reaches_external",
            expected.city_reaches_external.len(),
            city_count,
        )?;
        check_len("great_work_components", gw_count, great_works.len())?;
        check_len(
            "great_work_reaches_external",
            expected.great_work_reaches_external.len(),
            gw_count,
        )?;

        let point_components = self.components();
        let segment_components: Vec<usize> = self
            .segments
            .iter()
            .map(|segment| point_components[segment.start as usize])
            .collect();
        let region_segments = self.region_segments();
        let mut city_egb = Vec::with_capacity(city_count);
        for (city, portal) in portals.iter().enumerate() {
            let on_non_attachable = || {
                nearest_segment(&region_segments, *portal)
                    .is_some_and(|any| any.distance <= PORTAL_ON_ROAD_TOLERANCE_METERS)
            };
            match nearest_attachable_segment(&region_segments, *portal) {
                Some(nearest) if nearest.distance <= PORTAL_ON_ROAD_TOLERANCE_METERS => {
                    city_egb.push(segment_components[nearest.segment]);
                }
                Some(_) if on_non_attachable() => {
                    return Err(RoadNetworkError::PortalNotAttachable { city });
                }
                Some(nearest) => {
                    return Err(RoadNetworkError::PortalOffRoad {
                        city,
                        distance: nearest.distance,
                    });
                }
                None if on_non_attachable() => {
                    return Err(RoadNetworkError::PortalNotAttachable { city });
                }
                None => {
                    return Err(RoadNetworkError::ConnectivityMismatch {
                        detail: format!(
                            "city {city} has no portal-attachable road segment to attach its portal to"
                        ),
                    });
                }
            }
        }
        // Compare the city partition up to relabelling.
        let mut label_to_egb: HashMap<usize, usize> = HashMap::new();
        for (city, &egb) in city_egb.iter().enumerate() {
            let label = expected.city_components[city];
            match label_to_egb.get(&label) {
                Some(&known) if known == egb => {}
                Some(&known) => {
                    return Err(RoadNetworkError::ConnectivityMismatch {
                        detail: format!(
                            "city {city} is in RegionConnectivity component {label} (EGB component {known} at an earlier city) but the EGB graph places it in component {egb}"
                        ),
                    });
                }
                None => {
                    if let Some((other_label, _)) = label_to_egb.iter().find(|(_, v)| **v == egb) {
                        return Err(RoadNetworkError::ConnectivityMismatch {
                            detail: format!(
                                "city {city} is in RegionConnectivity component {label} but the EGB graph joins it with component {other_label}"
                            ),
                        });
                    }
                    label_to_egb.insert(label, egb);
                }
            }
        }
        // Compare Great Works attachment up to the same relabelling: an expected component label
        // already seen on a city maps to that city's EGB component; a label seen only on Great
        // Works must map consistently to a component without cities.
        let city_components: Vec<usize> = city_egb.clone();
        let mut extra_label_to_egb: HashMap<usize, usize> = HashMap::new();
        let mut extra_egb_to_label: HashMap<usize, usize> = HashMap::new();
        let mut gw_egb: Vec<Option<usize>> = Vec::with_capacity(gw_count);
        for (index, work) in great_works.iter().enumerate() {
            let attached = match nearest_segment(&region_segments, *work) {
                Some(nearest) if nearest.distance <= GREAT_WORK_ATTACH_TOLERANCE_METERS => {
                    Some(segment_components[nearest.segment])
                }
                _ => None,
            };
            let mismatch = |detail: String| RoadNetworkError::ConnectivityMismatch { detail };
            match expected.great_work_components[index] {
                None => {
                    if let Some(egb) = attached {
                        return Err(mismatch(format!(
                            "Great Work {index} is unattached in RegionConnectivity but the EGB graph attaches it to component {egb}"
                        )));
                    }
                }
                Some(label) => {
                    let Some(egb) = attached else {
                        return Err(mismatch(format!(
                            "Great Work {index} is in RegionConnectivity component {label} but the EGB graph leaves it unattached"
                        )));
                    };
                    if let Some(&mapped) = label_to_egb.get(&label) {
                        if mapped != egb {
                            return Err(mismatch(format!(
                                "Great Work {index} is in RegionConnectivity component {label} (EGB component {mapped} at an earlier city) but the EGB graph attaches it to component {egb}"
                            )));
                        }
                    } else {
                        if city_components.contains(&egb) {
                            return Err(mismatch(format!(
                                "Great Work {index} is in RegionConnectivity component {label} but the EGB graph attaches it to a component that already holds a city of another component"
                            )));
                        }
                        match extra_label_to_egb.get(&label) {
                            Some(&known) if known == egb => {}
                            Some(&known) => {
                                return Err(mismatch(format!(
                                    "Great Work {index} is in RegionConnectivity component {label} (EGB component {known} at an earlier Great Work) but the EGB graph attaches it to component {egb}"
                                )));
                            }
                            None => {
                                if let Some(other_label) = extra_egb_to_label.get(&egb) {
                                    return Err(mismatch(format!(
                                        "Great Work {index} is in RegionConnectivity component {label} but the EGB graph joins it with component {other_label}"
                                    )));
                                }
                                extra_label_to_egb.insert(label, egb);
                                extra_egb_to_label.insert(egb, label);
                            }
                        }
                    }
                }
            }
            gw_egb.push(attached);
        }
        // External flags: component has a declared edge marker within tolerance or a road endpoint
        // in the 0.96 region border band.
        let mut external = vec![false; point_components.len().max(1)];
        let mut mark_external = |component: usize| {
            if let Some(flag) = external.get_mut(component) {
                *flag = true;
            }
        };
        for marker in edge_markers {
            if let Some(nearest) = nearest_segment(&region_segments, *marker)
                && nearest.distance <= EDGE_MARKER_ATTACH_TOLERANCE_METERS
            {
                mark_external(segment_components[nearest.segment]);
            }
        }
        let half_x = (region_extent[0] * 0.5) as f32;
        let half_y = (region_extent[1] * 0.5) as f32;
        // Rail/water endpoints never mark a road component external.
        for route in self
            .routes
            .iter()
            .filter(|route| route.mode == TransportMode::Road)
        {
            for &slot in [
                route.points[0],
                *route.points.last().expect("route has vertices"),
            ]
            .iter()
            {
                let point = self.points[slot as usize];
                if point[0].abs() >= REGION_BORDER_BAND_FRACTION * half_x
                    || point[1].abs() >= REGION_BORDER_BAND_FRACTION * half_y
                {
                    mark_external(point_components[slot as usize]);
                }
            }
        }
        let component_external =
            |component: usize| external.get(component).copied().unwrap_or(false);
        for (city, &egb) in city_egb.iter().enumerate() {
            let reached = component_external(egb);
            if reached != expected.city_reaches_external[city] {
                return Err(RoadNetworkError::ConnectivityMismatch {
                    detail: format!(
                        "city {city} reaches external = {} in RegionConnectivity but the EGB graph says {reached}",
                        expected.city_reaches_external[city]
                    ),
                });
            }
        }
        for (index, &attached) in gw_egb.iter().enumerate() {
            let reached = attached.is_some_and(component_external);
            if reached != expected.great_work_reaches_external[index] {
                return Err(RoadNetworkError::ConnectivityMismatch {
                    detail: format!(
                        "Great Work {index} reaches external = {} in RegionConnectivity but the EGB graph says {reached}",
                        expected.great_work_reaches_external[index]
                    ),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct NearestAttachable {
    segment: usize,
    distance: f32,
    distance_to_start: f32,
    distance_to_end: f32,
}

#[derive(Debug, Clone, Copy)]
struct NearestSegment {
    segment: usize,
    distance: f32,
}

/// Project `position` onto `segment`; returns `(projection, t, distance)` with `t` clamped to
/// `[0, 1]` (a degenerate segment projects to its start).
fn project(position: [f32; 2], segment: RoadSegment2) -> ([f32; 2], f32, f32) {
    let dx = segment.end[0] - segment.start[0];
    let dy = segment.end[1] - segment.start[1];
    let length_squared = dx * dx + dy * dy;
    let t = if length_squared <= 1e-12 {
        0.0
    } else {
        (((position[0] - segment.start[0]) * dx + (position[1] - segment.start[1]) * dy)
            / length_squared)
            .clamp(0.0, 1.0)
    };
    let projection = [segment.start[0] + t * dx, segment.start[1] + t * dy];
    (projection, t, distance(position, projection))
}

/// Closest segment to `position` by Euclidean distance, first minimum on ties; `None` for no
/// segments.
fn nearest_segment(segments: &[RoadSegment2], position: [f32; 2]) -> Option<NearestSegment> {
    let mut best: Option<NearestSegment> = None;
    for (index, &segment) in segments.iter().enumerate() {
        let (_, _, dist) = project(position, segment);
        if best.is_none_or(|current| dist < current.distance) {
            best = Some(NearestSegment {
                segment: index,
                distance: dist,
            });
        }
    }
    best
}

/// Closest portal-attachable segment to `position` (single-owner predicate), first minimum on
/// ties; `None` when no portal-attachable segment exists. Used by connectivity cross-checks so
/// synthesis attaches portals on exactly the roads format validation accepts.
fn nearest_attachable_segment(
    segments: &[RoadSegment2],
    position: [f32; 2],
) -> Option<NearestSegment> {
    let mut best: Option<NearestSegment> = None;
    for (index, &segment) in segments.iter().enumerate() {
        if !is_portal_attachable_entry(segment.entry_id) {
            continue;
        }
        let (_, _, dist) = project(position, segment);
        if best.is_none_or(|current| dist < current.distance) {
            best = Some(NearestSegment {
                segment: index,
                distance: dist,
            });
        }
    }
    best
}

/// Closest segment accepted by `accept` to `position`, carrying its projection and the degree-2
/// chain-walk distance from each segment end (OpenSCP nearest-segment tie rule: first minimum).
fn nearest_rotation_segment(
    segments: &[RoadSegment2],
    position: [f32; 2],
    accept: impl Fn(u32) -> bool,
) -> Option<NearestAttachable> {
    let mut best: Option<NearestAttachable> = None;
    for (index, &segment) in segments.iter().enumerate() {
        if !accept(segment.entry_id) {
            continue;
        }
        let (_, t, dist) = project(position, segment);
        let length = distance(segment.start, segment.end);
        let distance_to_start = t * length + walk_chain(segments, index, segment.start);
        let distance_to_end = (1.0 - t) * length + walk_chain(segments, index, segment.end);
        if best.is_none_or(|current| dist < current.distance) {
            best = Some(NearestAttachable {
                segment: index,
                distance: dist,
                distance_to_start,
                distance_to_end,
            });
        }
    }
    best
}

/// Closest portal-attachable segment to `position` for RoadPortal rotation, using the
/// single-owner [`is_portal_attachable_entry`] predicate.
fn nearest_attachable(segments: &[RoadSegment2], position: [f32; 2]) -> Option<NearestAttachable> {
    nearest_rotation_segment(segments, position, is_portal_attachable_entry)
}

/// Walk from `point` away from `previous` while the current point has exactly one other segment
/// (degree-2 chain); return the walked length to the chain end. Matches OpenSCP
/// `authoring.rs:178-200`.
fn walk_chain(segments: &[RoadSegment2], previous: usize, start: [f32; 2]) -> f32 {
    let mut current = start;
    let mut previous_segment = previous;
    let mut walked = 0.0_f32;
    for _ in 0..segments.len() {
        let mut found = None;
        let mut degree = 0usize;
        for (index, &segment) in segments.iter().enumerate() {
            if index == previous_segment {
                continue;
            }
            if segment.start == current || segment.end == current {
                degree += 1;
                found = Some(index);
            }
        }
        if degree != 1 {
            break;
        }
        let next_index = found.expect("degree 1 implies one neighbour");
        let next = segments[next_index];
        let far = if next.start == current {
            next.end
        } else {
            next.start
        };
        walked += distance(current, far);
        current = far;
        previous_segment = next_index;
    }
    walked
}

/// Outward-tangent rotation for a portal/marker at `position` on `segments` (OpenSCP
/// `region_state/authoring.rs:123-222`): nearest portal-attachable segment, walk the degree-2
/// chain from both segment ends, orient `+Y` toward the nearer chain endpoint and return
/// `[oy, -ox, 0, ox, oy, 0, 0, 0, 1]` (det `+1`).
///
/// Returns `None` when the portal kind is unsupported, no attachable segment exists, or the
/// nearest segment is degenerate.
pub fn portal_rotation_for_segments(
    portal_id: u32,
    position: [f32; 2],
    segments: &[RoadSegment2],
) -> Option<[f32; 9]> {
    if portal_id != ROAD_PORTAL_ID && portal_id != EDGE_MARKER_ID {
        return None;
    }
    let nearest = nearest_attachable(segments, position)?;
    rotation_for_nearest(segments, nearest)
}

/// Liang-Barsky clip of the 2D segment `(x0, y0) -> (x1, y1)` against the closed rectangle
/// `[-hx, hx] x [-hy, hy]`. Returns the clipped parameter interval `(t0, t1)` in `[0, 1]`, or
/// `None` when the segment misses the rectangle.
fn clip_segment_to_rect(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    hx: f32,
    hy: f32,
) -> Option<(f32, f32)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    let checks = [(-dx, x0 + hx), (dx, hx - x0), (-dy, y0 + hy), (dy, hy - y0)];
    for (p, q) in checks {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
            continue;
        }
        let r = q / p;
        if p < 0.0 {
            if r > t1 {
                return None;
            }
            if r > t0 {
                t0 = r;
            }
        } else {
            if r < t0 {
                return None;
            }
            if r < t1 {
                t1 = r;
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    Some((t0, t1))
}

/// Outward-tangent rotation for the nearest segment selected by one of the helpers above: orient
/// `+Y` toward the nearer degree-2 chain endpoint and return `[oy, -ox, 0, ox, oy, 0, 0, 0, 1]`.
fn rotation_for_nearest(segments: &[RoadSegment2], nearest: NearestAttachable) -> Option<[f32; 9]> {
    let segment = segments[nearest.segment];
    let (ox, oy) = if nearest.distance_to_start <= nearest.distance_to_end {
        (
            segment.start[0] - segment.end[0],
            segment.start[1] - segment.end[1],
        )
    } else {
        (
            segment.end[0] - segment.start[0],
            segment.end[1] - segment.start[1],
        )
    };
    let length = ox.hypot(oy);
    if length <= 1e-9 {
        return None;
    }
    let (ox, oy) = (ox / length, oy / length);
    Some([oy, -ox, 0.0, ox, oy, 0.0, 0.0, 0.0, 1.0])
}

/// Outward tangent at an edge marker: the unit direction of the exit-trail segment carrying
/// `marker`, pointing toward the city border, plus the carrying polyline edge index.
/// `toward_end` is `true` for an inside portal (the polyline runs portal → border) and `false` for
/// an outside portal (polyline runs border → inside). Ties at a trail vertex resolve toward the
/// border side.
fn edge_marker_outward_direction(
    polyline: &[[f32; 2]],
    marker: [f32; 2],
    toward_end: bool,
) -> Option<([f32; 2], usize)> {
    let mut best: Option<(f32, usize)> = None;
    for (index, pair) in polyline.windows(2).enumerate() {
        let segment = RoadSegment2 {
            start: pair[0],
            end: pair[1],
            entry_id: 0,
        };
        let (_, _, dist) = project(marker, segment);
        let replace = best.is_none_or(|(best_dist, best_index)| {
            if dist < best_dist - 1e-6 {
                true
            } else if (dist - best_dist).abs() <= 1e-6 {
                if toward_end {
                    index > best_index
                } else {
                    index < best_index
                }
            } else {
                false
            }
        });
        if replace {
            best = Some((dist, index));
        }
    }
    let (_, index) = best?;
    let (start, end) = (polyline[index], polyline[index + 1]);
    let (dx, dy) = if toward_end {
        (end[0] - start[0], end[1] - start[1])
    } else {
        (start[0] - end[0], start[1] - end[1])
    };
    let length = dx.hypot(dy);
    if length <= 1e-9 {
        return None;
    }
    Some(([dx / length, dy / length], index))
}

/// Whether `city_half` has finite, strictly positive half extents.
fn valid_city_half(city_half: [f32; 2]) -> bool {
    city_half[0].is_finite()
        && city_half[1].is_finite()
        && city_half[0] > 0.0
        && city_half[1] > 0.0
}

/// Build the road-only adjacency list, sorted road-vertex list, and 3-`stub` T-crossing catalog.
fn build_road_graph_index(
    points: &[[f32; 3]],
    segments: &[NetworkSegment],
) -> (Vec<SmallVec<[RoadAdj; 4]>>, Vec<u32>, Vec<StubCrossing>) {
    let mut road_adj: Vec<SmallVec<[RoadAdj; 4]>> = vec![SmallVec::new(); points.len()];
    for (seg_idx, segment) in segments.iter().enumerate() {
        let a = segment.start as usize;
        let b = segment.end as usize;
        let length = distance(
            [points[a][0], points[a][1]],
            [points[b][0], points[b][1]],
        );
        let seg_id = seg_idx as u32;
        road_adj[a].push(RoadAdj {
            to: segment.end,
            segment: seg_id,
            length,
            entry_id: segment.entry_id,
        });
        road_adj[b].push(RoadAdj {
            to: segment.start,
            segment: seg_id,
            length,
            entry_id: segment.entry_id,
        });
    }
    let road_vertices: Vec<u32> = road_adj
        .iter()
        .enumerate()
        .filter(|(_, adj)| !adj.is_empty())
        .map(|(slot, _)| slot as u32)
        .collect();
    let stub_entry_id = RoadClass::Stub.entry_id();
    let mut stub_crossings = Vec::new();
    for &slot in &road_vertices {
        let arms = &road_adj[slot as usize];
        if arms.len() != 3 || arms.iter().any(|adj| adj.entry_id != stub_entry_id) {
            continue;
        }
        let origin = [points[slot as usize][0], points[slot as usize][1]];
        let mut dirs = [[0.0_f32; 2]; 3];
        let mut valid = true;
        for (i, adj) in arms.iter().enumerate() {
            let far = [points[adj.to as usize][0], points[adj.to as usize][1]];
            match unit_direction(origin, far) {
                Some(dir) => dirs[i] = dir,
                None => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid {
            continue;
        }
        let pairs = [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)];
        let (i_a, i_b, stem_idx) = pairs
            .into_iter()
            .min_by(|(a1, b1, _), (a2, b2, _)| {
                let d1 = dirs[*a1][0] * dirs[*b1][0] + dirs[*a1][1] * dirs[*b1][1];
                let d2 = dirs[*a2][0] * dirs[*b2][0] + dirs[*a2][1] * dirs[*b2][1];
                d1.total_cmp(&d2)
            })
            .expect("three arms always yield three pairs");
        let highway_dot = dirs[i_a][0] * dirs[i_b][0] + dirs[i_a][1] * dirs[i_b][1];
        if highway_dot > -0.5 {
            continue;
        }
        stub_crossings.push(StubCrossing {
            slot,
            highway_arms: [dirs[i_a], dirs[i_b]],
            highway_dot,
            stem_end: arms[stem_idx].to,
            stem_dir: dirs[stem_idx],
        });
    }
    (road_adj, road_vertices, stub_crossings)
}

/// Whether `entry_id` is a piece of the regional highway that can lead to a city entry.
fn is_highway_entry_id(entry_id: u32) -> bool {
    entry_id == RoadClass::Highway.entry_id() || entry_id == RoadClass::Stub.entry_id()
}

/// Whether `entry_id` is a piece that leads from the highway into a city.
fn is_entry_id(entry_id: u32) -> bool {
    entry_id == RoadClass::Access.entry_id() || entry_id == RoadClass::CitySpur.entry_id()
}

/// Unit vector from `from` to `to`; `None` when they coincide.
fn unit_direction(from: [f32; 2], to: [f32; 2]) -> Option<[f32; 2]> {
    let length = distance(from, to);
    (length > PORTAL_VERTEX_EPSILON_METERS)
        .then(|| [(to[0] - from[0]) / length, (to[1] - from[1]) / length])
}

/// Proper rotation matrix whose row 1 (`+Y`) is `outward` and row 0 (`+X`) is its right-hand
/// perpendicular: `[oy, -ox, 0, ox, oy, 0, 0, 0, 1]` (`det = +1`).
fn rotation_for_outward(outward: [f32; 2]) -> [f32; 9] {
    let [ox, oy] = outward;
    [oy, -ox, 0.0, ox, oy, 0.0, 0.0, 0.0, 1.0]
}

/// Intersection of segment `start -> end` (starting inside the closed box) with the border of the
/// box `[-half_x, half_x] x [-half_y, half_y]`. Returns `None` when the segment does not actually
/// leave the box.
fn box_exit(start: [f32; 2], end: [f32; 2], half: [f32; 2]) -> Option<[f32; 2]> {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let mut t_exit = f32::INFINITY;
    if dx > 0.0 {
        t_exit = t_exit.min((half[0] - start[0]) / dx);
    } else if dx < 0.0 {
        t_exit = t_exit.min((-half[0] - start[0]) / dx);
    }
    if dy > 0.0 {
        t_exit = t_exit.min((half[1] - start[1]) / dy);
    } else if dy < 0.0 {
        t_exit = t_exit.min((-half[1] - start[1]) / dy);
    }
    if !t_exit.is_finite() || t_exit <= 0.0 || t_exit > 1.0 {
        return None;
    }
    Some([start[0] + t_exit * dx, start[1] + t_exit * dy])
}

/// Intersection of segment `start -> end` (starting outside the closed box) with the border of
/// the box `[-half_x, half_x] x [-half_y, half_y]`; `None` when the segment never enters the box.
fn box_entry(start: [f32; 2], end: [f32; 2], half: [f32; 2]) -> Option<[f32; 2]> {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    // Slab intersection: the entry parameter is the maximum of the per-axis lower crossings and
    // the exit parameter the minimum of the upper crossings. A start coordinate already inside
    // the slab contributes no entry constraint on that axis; taking the minimum of every border
    // crossing (the previous form) could pick a negative crossing on the already-inside axis and
    // reject a diagonal outside-to-inside spur whose entry edge is the other axis.
    let mut t_entry = f32::NEG_INFINITY;
    let mut t_exit = f32::INFINITY;
    for (start_axis, delta, half_axis) in [(start[0], dx, half[0]), (start[1], dy, half[1])] {
        if delta.abs() <= 1e-9 {
            if start_axis < -half_axis || start_axis > half_axis {
                return None;
            }
            continue;
        }
        let a = (-half_axis - start_axis) / delta;
        let b = (half_axis - start_axis) / delta;
        let (low, high) = if a <= b { (a, b) } else { (b, a) };
        t_entry = t_entry.max(low);
        t_exit = t_exit.min(high);
    }
    if !t_entry.is_finite()
        || !t_exit.is_finite()
        || t_entry > t_exit
        || !(0.0..=1.0).contains(&t_entry)
        || t_exit < 0.0
    {
        return None;
    }
    Some([start[0] + t_entry * dx, start[1] + t_entry * dy])
}

/// Step `inset` metres forward along `polyline` from its first point; `None` when shorter than
/// `inset`.
fn advance_polyline(polyline: &[[f32; 2]], inset: f32) -> Option<[f32; 2]> {
    let mut remaining = inset;
    for pair in polyline.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = distance(a, b);
        if length <= 1e-9 {
            continue;
        }
        if remaining <= length {
            let ratio = remaining / length;
            return Some([a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio]);
        }
        remaining -= length;
    }
    None
}

/// Step `inset` metres back along `polyline` from its last point; `None` when shorter than `inset`.
fn back_off_polyline(polyline: &[[f32; 2]], inset: f32) -> Option<[f32; 2]> {
    let mut remaining = inset;
    for pair in polyline.windows(2).rev() {
        let (a, b) = (pair[0], pair[1]);
        let length = distance(a, b);
        if length <= 1e-9 {
            continue;
        }
        if remaining <= length {
            let ratio = remaining / length;
            return Some([b[0] + (a[0] - b[0]) * ratio, b[1] + (a[1] - b[1]) * ratio]);
        }
        remaining -= length;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema4::transport::RoadClass;

    fn roads(specs: &[&[[f32; 2]]]) -> Vec<RoadSpec> {
        specs
            .iter()
            .map(|points| RoadSpec {
                class: RoadClass::Highway,
                points: points
                    .iter()
                    .map(|p| [f64::from(p[0]), f64::from(p[1])])
                    .collect(),
                order: None,
                z_meters: None,
            })
            .collect()
    }

    /// Position and inward direction of the junction for one road and an 8 km box.
    fn junction_on(road: &[[f32; 2]], portal: [f32; 2]) -> ([f32; 2], [f32; 2]) {
        let network = RoadNetwork::from_roads(&roads(&[road]), -846.0).expect("network");
        let unit = network
            .highway_junction([0.0, 0.0], portal, [4096.0, 4096.0])
            .expect("junction");
        // Row 2 points into the city.
        ([unit.position[0], unit.position[1]], [unit.rotation[3], unit.rotation[4]])
    }

    #[test]
    fn highway_junction_stays_on_the_first_stretch_outside_the_box() {
        let near = |got: [f32; 2], want: [f32; 2]| {
            assert!(distance(got, want) < 0.01, "{got:?} is not {want:?}");
        };
        // Straight road, portal inside and portal outside.
        for (end, portal) in [(9000.0, 3500.0), (16_000.0, 6000.0)] {
            let straight = [[-3000.0, 0.0], [end, 0.0]];
            let (position, inward) = junction_on(&straight, [portal, 0.0]);
            near(position, [4156.0, 0.0]);
            near(inward, [-1.0, 0.0]);
        }
        // The road touches the border and turns back: the junction stands on the border.
        let back = [[-3000.0, 0.0], [4096.0, 0.0], [3000.0, 800.0]];
        let (position, inward) = junction_on(&back, [2000.0, 0.0]);
        near(position, [4096.0, 0.0]);
        near(inward, [-1.0, 0.0]);
        // The road touches the border and then crosses the box: again on the border.
        let across = [
            [-16_000.0, 0.0],
            [4096.0, 0.0],
            [-3900.0, 4000.0],
            [-4300.0, 4300.0],
        ];
        let (position, inward) = junction_on(&across, [3900.0, 0.0]);
        near(position, [4096.0, 0.0]);
        near(inward, [-1.0, 0.0]);
        // The road leaves the box for 60 m and comes back: the junction takes its middle.
        let loop_road = [
            [-3000.0, 0.0],
            [4116.0, 0.0],
            [4116.0, 20.0],
            [3000.0, 20.0],
        ];
        let (position, _) = junction_on(&loop_road, [2000.0, 0.0]);
        near(position, [4116.0, 10.0]);
    }

    /// Highway entry of a 4 km city whose roads are `(class, points)`.
    fn entry_of(specs: &[(RoadClass, &[[f64; 2]])], portal: [f32; 2]) -> Option<HighwayEntry> {
        let specs: Vec<RoadSpec> = specs
            .iter()
            .map(|&(class, points)| RoadSpec {
                class,
                points: points.to_vec(),
                order: None,
                z_meters: None,
            })
            .collect();
        RoadNetwork::from_roads(&specs, -846.0)
            .expect("network")
            .highway_entry([0.0, 0.0], portal, [2048.0, 2048.0])
    }

    #[test]
    fn highway_entry_stands_on_the_node_and_moves_the_portal_out() {
        use RoadClass::{Access, CitySpur, Highway, Stub};
        let spur: (RoadClass, &[[f64; 2]]) = (CitySpur, &[[2400.0, 0.0], [1800.0, 0.0]]);
        let stub: (RoadClass, &[[f64; 2]]) = (Stub, &[[2528.0, 0.0], [2400.0, 0.0]]);
        let portal = [2400.0, 0.0];
        let at = |unit: EdgeMarkerLocal| [unit.position[0], unit.position[1]];
        let row = |unit: EdgeMarkerLocal| [unit.rotation[3], unit.rotation[4]];
        let near = |got: [f32; 2], want: [f32; 2]| {
            assert!(distance(got, want) < 0.01, "{got:?} is not {want:?}");
        };

        // A crossing of three stubs on a highway to the south, `y` metres along it. The portal
        // faces along the straight arm that leads away from the city.
        let south: (RoadClass, &[[f64; 2]]) = (Highway, &[[2528.0, 0.0], [2528.0, -9000.0]]);
        let with_crossing = |y: f64| {
            let highway = [[2528.0, 0.0], [2528.0, 128.0 - y]];
            let stem = [[2528.0, 128.0 - y], [2528.0, -y]];
            let arms = [[2400.0, -y], [2528.0, -y], [2656.0, -y]];
            let onward = [[2656.0, -y], [9000.0, -y]];
            entry_of(
                &[spur, stub, (Highway, &highway), (Stub, &stem), (Stub, &arms), (Highway, &onward)],
                portal,
            )
            .expect("entry")
        };
        let entry = with_crossing(4000.0);
        near(at(entry.junction), [2400.0, 0.0]);
        near(row(entry.junction), [-1.0, 0.0]);
        near(at(entry.portal), [2528.0, -4000.0]);
        near(row(entry.portal), [1.0, 0.0]);
        // At 128 + 600 m the crossing is too near: a point on the highway beyond it.
        let entry = with_crossing(600.0);
        near(at(entry.portal), [2756.0, -600.0]);
        near(row(entry.portal), [1.0, 0.0]);

        // No crossing: a point on the highway, 900 m by road from the node.
        let entry = entry_of(&[spur, stub, south], portal).expect("entry");
        near(at(entry.portal), [2528.0, -772.0]);
        near(row(entry.portal), [0.0, -1.0]);

        // The highway itself meets an access piece: the portal leaves the first long piece, and
        // does not stand on that piece's end either.
        let access: (RoadClass, &[[f64; 2]]) = (Access, &[[2400.0, 0.0], [1800.0, 0.0]]);
        let straight: (RoadClass, &[[f64; 2]]) =
            (Highway, &[[2400.0, 0.0], [3400.0, 0.0], [9000.0, 0.0]]);
        let entry = entry_of(&[access, straight], portal).expect("entry");
        near(at(entry.portal), [3500.0, 0.0]);

        // The portal lies in the city, and the entry piece leads out of it.
        let away: (RoadClass, &[[f64; 2]]) = (CitySpur, &[[2400.0, 0.0], [3000.0, 0.0]]);
        let through: (RoadClass, &[[f64; 2]]) = (Highway, &[[-9000.0, 0.0], [2400.0, 0.0]]);
        assert_eq!(entry_of(&[away, through], [1000.0, 0.0]), None);
        // An entry piece that ends farther from the city centre, but inside the city.
        let slant: (RoadClass, &[[f64; 2]]) = (CitySpur, &[[2148.0, 1000.0], [2000.0, 1600.0]]);
        let side: (RoadClass, &[[f64; 2]]) =
            (Highway, &[[2148.0, 1000.0], [2500.0, 1000.0], [9000.0, 1000.0]]);
        let entry = entry_of(&[slant, side], [2148.0, 1000.0]).expect("entry");
        near(at(entry.junction), [2148.0, 1000.0]);
        // Too short a highway, or no entry piece at all.
        let short: (RoadClass, &[[f64; 2]]) = (Highway, &[[2528.0, 0.0], [2528.0, 600.0]]);
        assert_eq!(entry_of(&[spur, stub, short], portal), None);
        let plain: (RoadClass, &[[f64; 2]]) = (Highway, &[[0.0, 0.0], [9000.0, 0.0]]);
        assert_eq!(entry_of(&[plain], [2400.0, 0.0]), None);

        // Invalid city_half fails closed for highway_entry and highway_junction.
        let valid_net = RoadNetwork::from_roads(
            &[spur, stub, south]
                .iter()
                .map(|&(class, points)| RoadSpec {
                    class,
                    points: points.to_vec(),
                    order: None,
                    z_meters: None,
                })
                .collect::<Vec<_>>(),
            -846.0,
        )
        .expect("network");
        for bad in [[0.0, 2048.0], [-1.0, 2048.0], [f32::NAN, 2048.0]] {
            assert_eq!(valid_net.highway_entry([0.0, 0.0], portal, bad), None);
            assert_eq!(valid_net.highway_junction([0.0, 0.0], portal, bad), None);
        }

        // resolve_city_entry matches edge_marker + highway_entry in one trail walk.
        let authored_portal = EdgeMarkerLocal {
            position: [portal[0], portal[1], -846.0],
            rotation: super::super::units::IDENTITY_ROTATION,
        };
        let resolved = valid_net
            .resolve_city_entry([0.0, 0.0], portal, [2048.0, 2048.0], authored_portal)
            .expect("resolved");
        assert_eq!(
            resolved.edge_marker,
            valid_net
                .edge_marker([0.0, 0.0], portal, [2048.0, 2048.0])
                .expect("edge")
        );
        let entry = valid_net
            .highway_entry([0.0, 0.0], portal, [2048.0, 2048.0])
            .expect("entry");
        assert_eq!(resolved.junction, entry.junction);
        assert_eq!(resolved.portal, entry.portal);
    }

    /// Retail Confluence city-1027 has its portal outside the city box and a city spur that enters
    /// the box and ends inside; the marker is 80 m inward from the border entry along the spur.
    #[test]
    fn edge_marker_supports_outside_box_portal_with_inward_spur() {
        let network = RoadNetwork::from_roads(
            &roads(&[
                &[[2185.49, 622.56], [2057.50, 620.93]],
                &[[2057.50, 620.93], [1926.00, 620.93]],
            ]),
            -858.0,
        )
        .expect("road network");
        let marker = network
            .edge_marker([1024.0, 760.0], [2185.49, 622.56], [1024.0, 1024.0])
            .expect("outside portal marker");
        // City-local position: region (1968, 620.93) minus origin (1024, 760).
        assert!(
            (marker.position[0] - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(
            (marker.position[1] + 139.07).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert_eq!(marker.position[2], -858.0);
        assert!(marker.rotation.iter().all(|v| v.is_finite()));
    }

    /// Existing inside-portal convention still places the marker 80 m inside the exit border.
    #[test]
    fn edge_marker_keeps_inside_portal_exit_placement() {
        let network = RoadNetwork::from_roads(&roads(&[&[[-1500.0, 0.0], [1500.0, 0.0]]]), -858.0)
            .expect("road network");
        let marker = network
            .edge_marker([0.0, 0.0], [0.0, 0.0], [1024.0, 1024.0])
            .expect("inside portal marker");
        assert!(
            (marker.position[0].abs() - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(marker.position[1].abs() < 0.05);
    }

    /// 1026-style hub: an inside-box portal whose road leaves the box through a stub and an
    /// `access` piece (only the stub's entry accepts a portal rotation); the marker walk must
    /// traverse the non-attachable access segment to reach the border exit.
    #[test]
    fn edge_marker_walks_through_stub_and_access_to_box_border() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[0.0, 0.0], [600.0, 0.0]],
                order: None,
                z_meters: None,
            },
            RoadSpec {
                class: RoadClass::Access,
                points: vec![[600.0, 0.0], [1500.0, 0.0]],
                order: None,
                z_meters: None,
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        let marker = network
            .edge_marker([0.0, 0.0], [0.0, 0.0], [1024.0, 1024.0])
            .expect("inside portal with access-piece exit");
        assert!(
            (marker.position[0] - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(marker.position[1].abs() < 0.05, "{:?}", marker.position);
        assert_eq!(marker.position[2], -846.0);
    }

    /// 1027-style hub: the portal sits outside the city box on a stub and the road enters the box
    /// through a `city-spur`; the marker walk must traverse the non-attachable city spur.
    #[test]
    fn edge_marker_walks_through_city_spur_into_box() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[1200.0, 0.0], [1100.0, 0.0]],
                order: None,
                z_meters: None,
            },
            RoadSpec {
                class: RoadClass::CitySpur,
                points: vec![[1100.0, 0.0], [900.0, 0.0]],
                order: None,
                z_meters: None,
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        let marker = network
            .edge_marker([0.0, 0.0], [1200.0, 0.0], [1024.0, 1024.0])
            .expect("outside portal with city-spur entry");
        // Traversed region (1200,0)->(1100,0)->(900,0): box entry at x=1024, 80 m inward = 944.
        assert!(
            (marker.position[0] - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(marker.position[1].abs() < 0.05, "{:?}", marker.position);
    }

    /// Bent exit through a non-attachable `access` piece: the marker sits on the access and its
    /// rotation follows the access exit heading (east), not the 45-degree stub that precedes it.
    /// Row 1 (`+Y`) is the outward tangent; row 0 (`+X`) is the right-hand perpendicular.
    #[test]
    fn edge_marker_rotation_follows_bent_non_attachable_exit() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[0.0, 0.0], [100.0, 100.0]],
                order: None,
                z_meters: None,
            },
            RoadSpec {
                class: RoadClass::Access,
                points: vec![[100.0, 100.0], [1000.0, 100.0]],
                order: None,
                z_meters: None,
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        let marker = network
            .edge_marker([0.0, 0.0], [0.0, 0.0], [512.0, 512.0])
            .expect("bent access exit marker");
        assert!(
            (marker.position[0] - 432.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(
            (marker.position[1] - 100.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert_eq!(marker.position[2], -846.0);
        // Row 1 = outward east (the access exit heading); the old attachable-only walk returned
        // the 45-degree stub heading instead.
        let expected = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (actual, expected) in marker.rotation.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "rotation {:?}: expected row1 outward east",
                marker.rotation
            );
        }
    }

    /// Outside-portal (1027-style) hub: the trail enters the box heading west, so the marker's
    /// outward tangent (row 1) points back east toward the border entry.
    #[test]
    fn edge_marker_rotation_outside_portal_points_toward_border_entry() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[1200.0, 0.0], [1100.0, 0.0]],
                order: None,
                z_meters: None,
            },
            RoadSpec {
                class: RoadClass::CitySpur,
                points: vec![[1100.0, 0.0], [900.0, 0.0]],
                order: None,
                z_meters: None,
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        let marker = network
            .edge_marker([0.0, 0.0], [1200.0, 0.0], [1024.0, 1024.0])
            .expect("outside portal marker");
        assert!(
            (marker.position[0] - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        let expected = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (actual, expected) in marker.rotation.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "rotation {:?}: expected row1 outward east",
                marker.rotation
            );
        }
    }

    /// Portal elevation resolves from the nearest portal-attachable path at the portal, not from
    /// the global road elevation; paths without `zMeters` keep the fallback.
    #[test]
    fn portal_elevation_follows_attached_road_path_elevation() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Highway,
                points: vec![[-1000.0, 0.0], [0.0, 0.0]],
                order: None,
                z_meters: Some(-860.0),
            },
            RoadSpec {
                class: RoadClass::Highway,
                points: vec![[0.0, 0.0], [1000.0, 0.0]],
                order: None,
                z_meters: Some(-850.0),
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        assert_eq!(
            network.portal_elevation([0.0, 0.0], [-500.0, 0.0]),
            Some(-860.0)
        );
        // The shared vertex (0, 0) is welded to the first path's z (-860), so the second segment
        // runs from -860 at x=0 to its own -850 at x=1000; x=500 interpolates to -855.
        assert_eq!(
            network.portal_elevation([0.0, 0.0], [500.0, 0.0]),
            Some(-855.0)
        );
        // A portal at the welded junction takes the welded point elevation (first emitted path).
        assert_eq!(
            network.portal_elevation([0.0, 0.0], [0.0, 0.0]),
            Some(-860.0)
        );
        let defaulted = roads(&[&[[-1000.0, 0.0], [1000.0, 0.0]]]);
        let network = RoadNetwork::from_roads(&defaulted, -846.0).expect("road network");
        assert_eq!(
            network.portal_elevation([0.0, 0.0], [200.0, 0.0]),
            Some(-846.0)
        );
    }

    /// Edge-marker `z` follows the exit-trail path carrying the marker (here the non-attachable
    /// `city-spur` after a `stub`), so it can differ from the portal elevation (attachable `stub`).
    #[test]
    fn edge_marker_z_follows_exit_trail_path_elevation() {
        let specs = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[1200.0, 0.0], [1100.0, 0.0]],
                order: None,
                z_meters: Some(-858.0),
            },
            RoadSpec {
                class: RoadClass::CitySpur,
                points: vec![[1100.0, 0.0], [1000.0, 0.0], [900.0, 0.0]],
                order: None,
                z_meters: Some(-864.0),
            },
        ];
        let network = RoadNetwork::from_roads(&specs, -846.0).expect("road network");
        // Portal at (1200, 0) attaches to the stub; the border is at x=1024 and the marker is 80 m
        // inward at x=944, on the spur segment (1000,0)->(900,0) at z=-864.
        assert_eq!(
            network.portal_elevation([0.0, 0.0], [1200.0, 0.0]),
            Some(-858.0)
        );
        let marker = network
            .edge_marker([0.0, 0.0], [1200.0, 0.0], [1024.0, 1024.0])
            .expect("outside portal marker");
        assert!(
            (marker.position[0] - 944.0).abs() < 0.05,
            "{:?}",
            marker.position
        );
        assert!(marker.position[1].abs() < 0.05, "{:?}", marker.position);
        assert_eq!(marker.position[2], -864.0);
        // Without `zMeters`, the same trail falls back to road_elevation.
        let defaulted = vec![
            RoadSpec {
                class: RoadClass::Stub,
                points: vec![[1200.0, 0.0], [1100.0, 0.0]],
                order: None,
                z_meters: None,
            },
            RoadSpec {
                class: RoadClass::CitySpur,
                points: vec![[1100.0, 0.0], [1000.0, 0.0], [900.0, 0.0]],
                order: None,
                z_meters: None,
            },
        ];
        let network = RoadNetwork::from_roads(&defaulted, -846.0).expect("road network");
        assert_eq!(
            network
                .edge_marker([0.0, 0.0], [1200.0, 0.0], [1024.0, 1024.0])
                .expect("marker")
                .position[2],
            -846.0
        );
    }
    /// A diagonal outside-to-inside portal spur (Komorniki in the 32 km Poznań region) crosses the
    /// box through the x slab while its y coordinates stay inside the y slab; the entry parameter
    /// must be the maximum of the per-axis lower crossings, not the minimum of all border times.
    #[test]
    fn box_entry_accepts_diagonal_spur_entering_one_axis_while_inside_the_other() {
        let entry =
            box_entry([-1090.0, 200.0], [-887.1, -53.6], [1024.0, 1024.0]).expect("diagonal entry");
        assert!(
            (entry[0] + 1024.0).abs() < 1e-3,
            "enters through x=-1024: {entry:?}"
        );
        assert!(
            entry[1] > -1024.0 && entry[1] < 1024.0,
            "y stays inside: {entry:?}"
        );
        // The old outside-portal axis-aligned cases keep their entry.
        let horizontal =
            box_entry([1200.0, 0.0], [900.0, 0.0], [1024.0, 1024.0]).expect("horizontal entry");
        assert!((horizontal[0] - 1024.0).abs() < 1e-3);
        assert!(box_entry([1200.0, 2000.0], [900.0, 2000.0], [1024.0, 1024.0]).is_none());
    }
}
