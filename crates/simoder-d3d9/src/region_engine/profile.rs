#![forbid(unsafe_code)]

//! Dynamic per-`environment_id` city dimension profiles and lock-free vanilla fast-path gating.
//!
//! Mods register [`CityDimensionProfile`] entries keyed by a host `environment_id` (`u64`)
//! with strict owner-scoping in a dynamic registry (no fixed profile count cap), without embedding any map definitions
//! or terrain generators inside `simoder-d3d9`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::activation::CityScopeSource;
use super::reload_state::{
    DeclaredCityIdentity, DeclaredRegionProfile, LiveActiveCityProfile, PendingRegionReload,
    RegionDeclarationKind, RegionDraftAction, RegionReloadStatus, StructuralChangeField,
    diff_active_city_structural_changes,
};
use super::save_environments::{AliasStateSource, RETAIL_CITY_STATE_MAP_SIDE};
use crate::hooks::domains::region::RegionSeam;

pub use simoder_formats::region_profile::{
    AUTHORED_RASTER_METERS_PER_PIXEL, CityDimensionProfile, LayerResolutions, LayerVariant,
    MAX_CUSTOM_CITY_SIDE_METERS, MAX_LAYER_RT_SIDE, RASTER_POLICY_VERSION, RasterFamily,
    RasterResolution, RasterResolutionError, RasterResolutions, RegionProfileError,
    VANILLA_CITY_SIDE_METERS, ZONING_CHUNK_WIDTH_METERS,
};
/// Retail `SC::cCameraControllerGlide` target constraint scale (`0.996f`) at
/// [`super::RegionSeam::CameraConstrainTarget`].
///
/// The retail `10.3.6.0` value does not depend on the active city dimension, so it is written
/// once through [`ActiveRegionScalars::camera_constrain_scale_bits`] and the patched `imm32`
/// operand always addresses that atomic word. A dimension-dependent constraint can replace the
/// stored value without moving the patch target.
pub const CAMERA_CONSTRAIN_SCALE: f32 = 0.996;

/// Retail `PlayArea` half extent on the vertical axis (`1024.0f`) and for the vanilla `2048 m`
/// horizontal box.
///
/// `cEcoGame::InitGame` keeps the retail vertical `[-1024, 1024]` span for a custom profile: the
/// authored height field must stay inside it and only the horizontal play plane is widened.
pub const PLAY_AREA_HALF_EXTENT: f32 = 1024.0;

/// Retail vertical height span of the authored terrain (`2048.0f`).
///
/// This is the `maxScale` cell `[0x0103E884]` the retail `cTerrainGfx` setter `0x00BF2C00` writes
/// and every height decoder reads: the authored contract is
/// `z = word / 65535 * HEIGHT_SPAN_METERS - PLAY_AREA_HALF_EXTENT` (`5696 -> -846.0 m` on the
/// `8 km` SuperFlat map), and the Bullet `AddTerrain` z extent plus the `SCBvhHeightField` vertex
/// decode use the same `2048`. It is the **vertical** map range derived from the unchanged
/// [`PLAY_AREA_HALF_EXTENT`], never a city dimension: a [`CityDimensionProfile`] widens only the
/// horizontal plane, so no profile may change it. The `TerrainMaxScaleSetter` seam is therefore a
/// verified-but-unpatched retail anchor rather than a profile substitution.
pub const HEIGHT_SPAN_METERS: f32 = 2.0 * PLAY_AREA_HALF_EXTENT;

/// Bit pattern of [`HEIGHT_SPAN_METERS`] (`2048.0f` = `0x45000000`).
///
/// The tests pin this literal so a future profile-derived vertical span (which would decode the
/// authored F0, the physics raster and the Bullet field at three different scales) fails.
pub const HEIGHT_SPAN_BITS: u32 = HEIGHT_SPAN_METERS.to_bits();

/// Retail `2048 m` world→UV scale (`1 / 2048`) shared by the terrain control-map, decal and
/// height-map lookup layers.
///
/// A custom city scope uses `1 / side_meters`; the shader spare uniform, the chunk renderer's
/// clip constants and the layer probe fall back to this retail value.
pub(crate) const RETAIL_CONTROL_MAP_SCALE: f32 = 1.0 / 2048.0;

/// Derive the `cEcoGame` `PlayArea` bounding box from `profile`.
///
/// The returned array is `[min_x, min_y, min_z, max_x, max_y, max_z]` in meters, the same shape as
/// the retail `PlayArea` property (`0x07E0AC05`). X/Y span `±side_meters / 2` so the derived play
/// cell stays `side_meters / eco_side`; Z keeps the retail `±`[`PLAY_AREA_HALF_EXTENT`]. The
/// vanilla `2048 m` profile reproduces the stock `±1024` box exactly, which is what the vanilla
/// fast-path replays byte-for-byte.
pub fn play_area_bounds(profile: &CityDimensionProfile) -> [f32; 6] {
    let half = profile.half_extent_meters();
    [
        -half,
        -half,
        -PLAY_AREA_HALF_EXTENT,
        half,
        half,
        PLAY_AREA_HALF_EXTENT,
    ]
}

/// Map one world-plane coordinate in meters to an authored original-height (`0x03E421F0`) F0
/// sample index.
///
/// This is the custom-city form of the retail converter `0x00BF2D60`: the retail mapping
/// normalises the coordinate by the active map half extent (`world * (1 / half)`), applies the
/// `* 0.5 + 0.5` centring, and scales the result by the shared `255.0f` maximum — the
/// `256 × 256` contract of a retail `0x03E421F0` field. A custom city authors
/// `f0_side × f0_side` samples across `±side_meters / 2`, so the same normalisation is scaled by
/// `f0_side - 1` instead. The arithmetic order mirrors retail so a `2048 m` profile reproduces
/// the retail sample exactly:
///
/// ```text
/// uv      = world * (1 / half_extent_meters) * 0.5 + 0.5
/// index   = trunc(uv * (f0_side - 1) + 0.5)
/// ```
///
/// `uv` outside `(0, 1]` (including NaN) saturates to the field edge, as the upstream runtime's
/// height sampler does: the retail converter has no clamp, so a coordinate outside the play area
/// would otherwise produce a negative or oversized word index and read outside the
/// `0x03E421F0` field.
pub fn original_height_sample_index(world: f32, half_extent_meters: f32, f0_side: u32) -> i32 {
    debug_assert!(half_extent_meters > 0.0, "half extent must be positive");
    debug_assert!(
        f0_side.is_power_of_two() && f0_side >= 256,
        "f0_side is a validated power of two >= 256"
    );
    let max_index = f0_side.saturating_sub(1) as f32;
    let uv = world * (1.0 / half_extent_meters) * 0.5 + 0.5;
    // Reject NaN explicitly (the upstream runtime's `!(uv > 0)` reject) before the float-to-int
    // conversion, and saturate both out-of-range directions to the field edge.
    if uv.is_nan() || uv <= 0.0 {
        return 0;
    }
    if uv >= 1.0 {
        return max_index as i32;
    }
    (uv * max_index + 0.5) as i32
}

/// Process-wide terrain control-map density in world meters per texel.
///
/// Published from `renderer.controlMapMetersPerPixel` when the renderer config is armed; `2` is
/// the retail Vanilla anchor (`1024 px` per `2048 m`), `4`/`8` coarsen and `1` refines the
/// control-map resolution for every city (Vanilla included).
static CONTROL_MAP_METERS_PER_PIXEL: AtomicU32 =
    AtomicU32::new(simoder_formats::DEFAULT_CONTROL_MAP_METERS_PER_PIXEL);

/// Process-wide layer-variant override published from `renderer.preset` (`Low` -> `Minimal`).
///
/// Encoding: `0` = none (use side-based default), `1` = `Minimal`, `2` = `Balanced`, `3` = `Quality`.
static LAYER_VARIANT_OVERRIDE: AtomicU32 = AtomicU32::new(0);
static CAMERA_CONSTRAIN_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(0);

/// Generic optional overrides for the active city camera constraints.
///
/// Every field is `None` by default so retail values remain untouched unless a mod supplies an
/// explicit override through the generic camera host primitive.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct CameraLimitsOverride {
    /// PlayArea target constraint scale (retail `0.996`).
    pub constrain_scale: Option<f32>,
    /// Minimum zoom distance in meters (first entry of `+0x224`).
    pub min_zoom: Option<f32>,
    /// Maximum zoom distance in meters (last entry of `+0x224`).
    pub max_zoom: Option<f32>,
    /// Minimum pitch angle in degrees (`+0x264`).
    pub min_pitch: Option<f32>,
    /// Maximum pitch angle in degrees (`+0x274`).
    pub max_pitch: Option<f32>,
}

static CAMERA_LIMITS_OVERRIDE: parking_lot::Mutex<CameraLimitsOverride> =
    parking_lot::const_mutex(CameraLimitsOverride {
        constrain_scale: None,
        min_zoom: None,
        max_zoom: None,
        min_pitch: None,
        max_pitch: None,
    });

/// Return the currently configured generic camera limits override.
pub(crate) fn camera_limits_override() -> CameraLimitsOverride {
    *CAMERA_LIMITS_OVERRIDE.lock()
}

/// Publish an optional process-wide [`LayerVariant`] override for default-variant city profiles.
///
/// Explicit per-profile declarations (`LayerVariantSource::Config`) keep precedence.
pub fn set_layer_variant_override(variant: Option<LayerVariant>) {
    let encoded = match variant {
        None => 0,
        Some(LayerVariant::Minimal) => 1,
        Some(LayerVariant::Balanced) => 2,
        Some(LayerVariant::Quality) => 3,
        Some(_) => 0,
    };
    LAYER_VARIANT_OVERRIDE.store(encoded, Ordering::Release);
}

/// Active process-wide [`LayerVariant`] override, if set by the renderer preset.
pub fn layer_variant_override() -> Option<LayerVariant> {
    match LAYER_VARIANT_OVERRIDE.load(Ordering::Acquire) {
        1 => Some(LayerVariant::Minimal),
        2 => Some(LayerVariant::Balanced),
        3 => Some(LayerVariant::Quality),
        _ => None,
    }
}

/// Publish the renderer's terrain control-map density (`renderer.controlMapMetersPerPixel`).
///
/// Only the renderer config arms this value; the control-map render-target side published by the
/// registry follows through [`RegionEnvironmentRegistry::refresh_control_map_rt_side`].
pub fn set_control_map_meters_per_pixel(meters_per_pixel: u32) {
    CONTROL_MAP_METERS_PER_PIXEL.store(meters_per_pixel, Ordering::Release);
}

/// Terrain control-map density in world meters per texel (`2` = Vanilla, `4`/`8` coarser, `1` finer).
pub fn control_map_meters_per_pixel() -> u32 {
    CONTROL_MAP_METERS_PER_PIXEL.load(Ordering::Acquire).max(1)
}

/// Target side of the engine terrain control-map render target for a city of `side_meters`.
///
/// `side_meters / control_map_meters_per_pixel`, clamped to the D3D9 `8192 px` texture limit.
/// With the default `2 m/px` that is the retail Vanilla `1024 px` for a `2048 m` city and
/// `4096 px` for an `8192 m` city — the same `2 m/px` texel density as Vanilla at any city size;
/// `4`/`8 m/px` halve/quarter both, `1 m/px` doubles both.
pub fn control_map_side(side_meters: u32) -> u32 {
    (side_meters / control_map_meters_per_pixel()).clamp(1, simoder_formats::MAX_CONTROL_MAP_SIDE)
}

/// Per-instance `cEcoGame::InitGame` scalars read exclusively by the `EcoGameGrid` and
/// `EcoGameBounds` stubs.
///
/// Keeping these separate from [`ActiveRegionScalars`] prevents a background neighbor city's
/// `InitGame` (for example a `4 km` neighbor initializing after the player entered an `8 km` city)
/// from overwriting the live city's global renderer scalars while still giving the neighbor its
/// own `eco_side_pair` and `play_area_bounds`.
#[repr(C)]
pub struct InstanceInitScalars {
    /// Raw EGB environment read from `[cEcoGame+0x3D4]` by the emitted instance gate.
    pub observed_environment: AtomicU32,
    /// Whether the initializing `cEcoGame` should take the custom `EcoGameGrid`/`EcoGameBounds`
    /// branch (`true`) or replay retail (`false`).
    pub accepted: AtomicBool,
    /// Per-instance `[eco_side, eco_side]` pair read exclusively by `EcoGameGrid`.
    pub eco_side_pair: [AtomicU32; 2],
    /// Per-instance `PlayArea` bounding box read exclusively by `EcoGameBounds`.
    pub play_area_bounds: [AtomicU32; 6],
}

const _: () = {
    assert!(std::mem::size_of::<InstanceInitScalars>() == 40);
    assert!(std::mem::offset_of!(InstanceInitScalars, observed_environment) == 0);
    assert!(std::mem::offset_of!(InstanceInitScalars, accepted) == 4);
    assert!(std::mem::offset_of!(InstanceInitScalars, eco_side_pair) == 8);
    assert!(std::mem::offset_of!(InstanceInitScalars, play_area_bounds) == 16);
};

impl InstanceInitScalars {
    const fn vanilla() -> Self {
        Self {
            observed_environment: AtomicU32::new(0),
            accepted: AtomicBool::new(false),
            eco_side_pair: [AtomicU32::new(128), AtomicU32::new(128)],
            play_area_bounds: [
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
            ],
        }
    }

    /// Publish `profile`'s `EcoGameGrid`/`EcoGameBounds` values and open the instance gate.
    pub fn apply_profile(&self, profile: &CityDimensionProfile) {
        let eco = profile.eco_side();
        self.eco_side_pair[0].store(eco, Ordering::Release);
        self.eco_side_pair[1].store(eco, Ordering::Release);
        let bounds = play_area_bounds(profile);
        for (slot, value) in self.play_area_bounds.iter().zip(bounds) {
            slot.store(value.to_bits(), Ordering::Release);
        }
        self.accepted.store(true, Ordering::Release);
    }

    /// Close the instance gate and reset the per-instance values to retail `2048 m`.
    pub fn set_retail(&self) {
        self.accepted.store(false, Ordering::Release);
        self.eco_side_pair[0].store(128, Ordering::Release);
        self.eco_side_pair[1].store(128, Ordering::Release);
        let bounds = [
            -PLAY_AREA_HALF_EXTENT,
            -PLAY_AREA_HALF_EXTENT,
            -PLAY_AREA_HALF_EXTENT,
            PLAY_AREA_HALF_EXTENT,
            PLAY_AREA_HALF_EXTENT,
            PLAY_AREA_HALF_EXTENT,
        ];
        for (slot, value) in self.play_area_bounds.iter().zip(bounds) {
            slot.store(value.to_bits(), Ordering::Release);
        }
    }
}

/// Lock-free runtime scalars read directly by x86 mid-function detours (`10.3.6.0`).
///
/// Initialized to stock `2048 m` values and updated atomically on environment transitions.
#[repr(C)]
pub struct ActiveRegionScalars {
    /// Active `flatScale` / `stampHalf` (`1024.0f` for vanilla).
    pub half_extent_bits: AtomicU32,
    /// Active negative half extent (`-side_meters / 2`; `-1024.0f` for vanilla).
    ///
    /// Read by the `cRegionDecals::BuildVertexBuffer` box x/y-min redirect
    /// ([`super::RegionSeam::RegionDecalBoxMin`]), so the decal box covers
    /// `±side_meters / 2` instead of the retail `±1024 m` box.
    pub negative_half_extent_bits: AtomicU32,
    /// Active `1 / half` projection normaliser (`2 / side_meters`; `1/1024` for vanilla).
    ///
    /// Read by the `cRegionDecals::SetTransform` matrix normaliser redirect
    /// ([`super::RegionSeam::RegionDecalTransformScale`]); kept equal to the chunk renderer's
    /// `c218.x = 2 / side_meters` so the CPU-built `regionDecalInfo` matrices and the PS
    /// `regionDecalSetupSHParams` projection agree on the half extent. The `.rdata` retail cell
    /// `0x00D2A4B0` stays untouched because another `1/1024` reader shares it.
    pub inv_half_extent_bits: AtomicU32,
    /// Active `side_meters` as `f32` bits (`2048.0f` for vanilla).
    ///
    /// This is the process-owned city width. The `cTerrainPage::StampTheMaps` half-extent and
    /// ortho-align stubs and the two control-map ortho readers
    /// ([`super::RegionSeam::ControlExtentX`] / [`super::RegionSeam::ControlExtentY`]) address this
    /// word directly, so every profile mutation re-publishes it in one atomic store and no retail
    /// `.text`/data cell is ever written with a city dimension. The retail environment cells
    /// themselves stay untouched at their `2048 m` page-lattice values (see
    /// [`super::terrain_page`]).
    pub side_meters_f32_bits: AtomicU32,
    /// Active city map width expressed in retail page units (`side_meters / 2048`).
    ///
    /// `1.0` for vanilla and `4.0` for the `8 km` profile. The
    /// [`super::RegionSeam::StampWidth`] stub loads this word and then executes the untouched retail
    /// `divss xmm0, [esp+50h]` (`1 / (1 << mip)`), so the resulting source-overlap bound is the
    /// city map width divided by the actual `2048 << mip` page size. It is the width of the source
    /// patch the write-back stamps, never the page-lattice unit itself (which stays `2048`).
    pub stamp_cull_width_bits: AtomicU32,
    /// Active `physics_face` (`256` for vanilla).
    pub physics_face: AtomicU32,
    /// Active `cTerrainHeightMap::Init` height/normal RTT side (`256` for vanilla,
    /// `profile.height_rt_side()` for custom cities: the **Vanilla `8 m/px`** density, `1024` at
    /// `8 km`, matching the `f0_side` original-height raster).
    pub terrain_height_rt_side: AtomicU32,
    /// Terrain-mesh density factor for the visible `SC::cTerrainRegion` LOD grid (`1`, `2` or `4`),
    /// published from the renderer preset at loader bootstrap before any city/region grid init.
    ///
    /// Read by the [`super::RegionSeam::TerrainRegionGridScale`] clamp-site stub (`0x007F_BB66`),
    /// which scales the region's retail `60`/`40` X/Z cell counts when a field equals its retail
    /// base: `1` -> 61×61/41×41, `2` -> 121×121/81×81, `4` -> 241×241/161×161. The stub is gated
    /// on the profile-level `custom_active` flag, so Vanilla/menu replay retail and only custom
    /// cities take the preset factor.
    pub terrain_mesh_scale: AtomicU32,
    /// Side of the engine's terrain control-map render target (`controlMapRT`) in texels.
    ///
    /// Published from the renderer's `controlMapMetersPerPixel` density and the largest custom
    /// city side this session can load (`max(2048 m, declared custom sides) / m/px`): `1024` on a
    /// Vanilla-only session at the default retail `2 m/px`, `4096` for an `8 km` city at `2 m/px`,
    /// `2048` at `4 m/px`. The declaration pass also pre-publishes it from the declared manifest
    /// extents before the D3D9 device is created (see
    /// [`RegionEnvironmentRegistry::pre_publish_declared_control_map_rt_side`]), because the
    /// render-target-manager loop creates the control family as soon as the device exists. Read by
    /// the render-target-manager stub
    /// ([`crate::hooks::domains::region::RegionSeam::ControlMapRtSide`]) so the control map keeps
    /// the configured texel density at any city size instead of staying at the retail graph
    /// record size (`1024 px` at `2 km`, `4 m/px` on an `8 km` city).
    pub control_map_rt_side: AtomicU32,
    /// City-width factor for the stock road-stamp control-map mip chain
    /// (`controlMapRT_Mip1..5` and `controlMapDepth_Mip1..3`): `1` for the retail `2048 m` city,
    /// `4` for the `8 km` profile (see [`super::terrain_page::control_mip_scale_for_side`]).
    ///
    /// These stock render-script mip records are separate from the base control family and are
    /// not sized by [`Self::control_map_rt_side`]. The render-target-manager stub multiplies their
    /// retail `512 >> level` sides by this factor while both descriptor dimensions are still
    /// retail, keeping Vanilla's `8 m/px` road-height stamp density instead of degrading to `32 m`
    /// cells at `8 km`.
    pub control_mip_scale: AtomicU32,
    /// Active `f0_shift` (`8` for vanilla `256×256`).
    pub f0_shift: AtomicU8,
    /// Active `[eco_side, eco_side]` pair (`[128, 128]` for vanilla).
    pub eco_side_pair: [AtomicU32; 2],
    /// Active `cCameraControllerGlide` target constraint scale (`0.996f` for vanilla).
    pub camera_constrain_scale_bits: AtomicU32,
    /// Active shader slot `730` (`flatteningExpansion`) `[1.0, 0.0, 1/side, 0.5]` vector.
    pub flattening_slot_730_bits: [AtomicU32; 4],
    /// Active `cEcoGame` `PlayArea` bounding box
    /// `[min_x, min_y, min_z, max_x, max_y, max_z]` in meters (`±1024` on every axis for vanilla).
    ///
    /// Written by the [`super::RegionSeam::EcoGameBounds`] stub into the `cEcoGame` `PlayArea`
    /// mirror, from which retail `InitGame` derives the six play-cell fields at `+0x434`.
    pub play_area_bounds: [AtomicU32; 6],
    /// Active profile `environment_id` (`0` when no environment is active), read by the
    /// `cEcoGame::InitGame` instance gate.
    ///
    /// `cEcoGame::Read` stores the EGB environment in `[cEcoGame+0x3D4]` before `InitGame`, so the
    /// gate compares that field with this value and keeps the retail bytes for any other instance
    /// (notably the region game, whose state environment differs from the city profile). The high
    /// half is compared to zero in the stub because the EGB field is only 32 bits, so an id that
    /// does not fit a `u32` fails closed to the vanilla path.
    pub environment_id: AtomicU64,
    /// Second provisioned environment accepted for the active profile (`0` when none).
    ///
    /// A declared custom region's saved state carries the template's **region** environment group,
    /// which is not the city environment the profile was registered for, but its eco maps have the
    /// same custom dimensions. [`RegionEnvironmentRegistry::provision_environment_alias`] records
    /// that region group on the profile, so the emitted instance gate accepts either id while a
    /// genuinely foreign state still replays retail.
    pub alternate_environment_id: AtomicU64,
    /// EGB environment of the most recently initialized `cEcoGame` instance (`[cEcoGame+0x3D4]`).
    ///
    /// The shared instance gate writes this field on **every** `cEcoGame::InitGame` (city and
    /// region game alike), which is what makes the city context observable to the process-wide
    /// terrain sites: they have no `cEcoGame` instance to read. The city instance publishes the
    /// profile's city environment and the region game publishes its own authored environment, so
    /// comparing this value with [`Self::environment_id`] is the second level of the two-level
    /// custom-dimension gate described on [`RegionEnvironmentRegistry::is_city_custom_active`].
    pub city_environment: AtomicU32,
    /// Whether [`Self::city_environment`] was published by at least one `cEcoGame::InitGame`.
    ///
    /// Guards the two-level gate against a profile whose `environment_id` is `0`: before any
    /// `cEcoGame` initialized, `city_environment` is `0` too, and that must not count as a match.
    pub city_environment_known: AtomicBool,
    /// Shared declared-region alias of the active custom profile (`0` when none).
    ///
    /// The **render/stamp** gate compares the published `cEcoGame` environment against this word
    /// in addition to [`Self::environment_id`] and [`Self::alternate_environment_id`]. A declared
    /// custom profile is provisioned for its region alias even when several installed profiles
    /// share it (the Schema-4 donor site-0 group), and the city's own region-view state initializes
    /// under that alias. The state/tile-read gate deliberately never reads this word: it stays
    /// closed for an ambiguous shared alias so it keeps its fail-closed state layout. Only the
    /// `StampTheMaps` write-back sites read it. Cleared on every active-profile change and clear
    /// by `RegionEnvironmentRegistry::refresh_active`.
    pub render_alias_environment: AtomicU32,
}

// The emitted stubs address each scalar word directly (never through a struct displacement), so
// the layout only has to stay stable across compilation targets. Lock the size and the offsets of
// the gate words the stubs read at compile time.
const _: () = {
    assert!(std::mem::size_of::<ActiveRegionScalars>() == 128);
    assert!(std::mem::offset_of!(ActiveRegionScalars, environment_id) == 96);
    assert!(std::mem::offset_of!(ActiveRegionScalars, alternate_environment_id) == 104);
    assert!(std::mem::offset_of!(ActiveRegionScalars, city_environment) == 112);
    assert!(std::mem::offset_of!(ActiveRegionScalars, city_environment_known) == 116);
    assert!(std::mem::offset_of!(ActiveRegionScalars, render_alias_environment) == 120);
};

impl ActiveRegionScalars {
    const fn vanilla() -> Self {
        Self {
            half_extent_bits: AtomicU32::new(1024.0f32.to_bits()),
            negative_half_extent_bits: AtomicU32::new((-1024.0f32).to_bits()),
            inv_half_extent_bits: AtomicU32::new((1.0f32 / 1024.0f32).to_bits()),
            side_meters_f32_bits: AtomicU32::new(2048.0f32.to_bits()),
            // The vanilla city map is exactly one retail page wide, so `side / page unit` is `1.0`.
            stamp_cull_width_bits: AtomicU32::new(1.0f32.to_bits()),
            physics_face: AtomicU32::new(256),
            terrain_height_rt_side: AtomicU32::new(256),
            terrain_mesh_scale: AtomicU32::new(1),
            // 2048 m / 2 m/px (the retail Vanilla default density) = the retail 1024 px control
            // map. The renderer config and the declared custom city sides re-publish it through
            // `refresh_active` / `refresh_control_map_rt_side`.
            control_map_rt_side: AtomicU32::new(
                simoder_formats::VANILLA_CITY_SIDE_METERS
                    / simoder_formats::DEFAULT_CONTROL_MAP_METERS_PER_PIXEL,
            ),
            control_mip_scale: AtomicU32::new(1),
            f0_shift: AtomicU8::new(8),
            eco_side_pair: [AtomicU32::new(128), AtomicU32::new(128)],
            camera_constrain_scale_bits: AtomicU32::new(CAMERA_CONSTRAIN_SCALE.to_bits()),
            flattening_slot_730_bits: [
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(0.0f32.to_bits()),
                AtomicU32::new((1.0f32 / 2048.0f32).to_bits()),
                AtomicU32::new(0.5f32.to_bits()),
            ],
            play_area_bounds: [
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new((-PLAY_AREA_HALF_EXTENT).to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
                AtomicU32::new(PLAY_AREA_HALF_EXTENT.to_bits()),
            ],
            environment_id: AtomicU64::new(0),
            alternate_environment_id: AtomicU64::new(0),
            city_environment: AtomicU32::new(0),
            city_environment_known: AtomicBool::new(false),
            render_alias_environment: AtomicU32::new(0),
        }
    }

    /// Set generic optional camera limit overrides (`None` fields restore retail defaults).
    /// Preserved across [`Self::apply`].
    pub(crate) fn set_camera_limits_override(&self, mut limits: CameraLimitsOverride) {
        limits.constrain_scale = limits
            .constrain_scale
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.1, 64.0));
        limits.min_zoom = limits.min_zoom.filter(|v| v.is_finite() && *v > 0.0);
        limits.max_zoom = limits.max_zoom.filter(|v| v.is_finite() && *v > 0.0);
        if let (Some(min_z), Some(max_z)) = (limits.min_zoom, limits.max_zoom)
            && min_z >= max_z
        {
            limits.min_zoom = None;
            limits.max_zoom = None;
        }
        limits.min_pitch = limits
            .min_pitch
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 90.0));
        limits.max_pitch = limits
            .max_pitch
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 90.0));
        if let (Some(min_p), Some(max_p)) = (limits.min_pitch, limits.max_pitch)
            && min_p > max_p
        {
            limits.min_pitch = None;
            limits.max_pitch = None;
        }

        let constrain_bits = limits.constrain_scale.map(f32::to_bits).unwrap_or(0);
        CAMERA_CONSTRAIN_OVERRIDE_BITS.store(constrain_bits, Ordering::Release);
        *CAMERA_LIMITS_OVERRIDE.lock() = limits;
        self.camera_constrain_scale_bits.store(
            if constrain_bits != 0 {
                constrain_bits
            } else {
                CAMERA_CONSTRAIN_SCALE.to_bits()
            },
            Ordering::Release,
        );
    }

    fn apply(&self, profile: &CityDimensionProfile) {
        let flat = profile.flattening_slot_730();
        let side = profile.side_meters() as f32;
        let half = profile.half_extent_meters();
        let side_bits = side.to_bits();
        let previous_side = self.side_meters_f32_bits.load(Ordering::Relaxed);
        let previous_height_rt_side = self.terrain_height_rt_side.load(Ordering::Relaxed);
        let height_rt_side = profile.height_rt_side();
        self.half_extent_bits
            .store(half.to_bits(), Ordering::Release);
        self.negative_half_extent_bits
            .store((-half).to_bits(), Ordering::Release);
        self.inv_half_extent_bits
            .store((1.0f32 / half).to_bits(), Ordering::Release);
        self.side_meters_f32_bits
            .store(side_bits, Ordering::Release);
        self.stamp_cull_width_bits.store(
            (side / super::terrain_page::PAGE_LATTICE_METERS).to_bits(),
            Ordering::Release,
        );
        self.physics_face
            .store(profile.physics_face(), Ordering::Release);
        self.terrain_height_rt_side
            .store(height_rt_side, Ordering::Release);
        self.f0_shift.store(profile.f0_shift(), Ordering::Release);
        self.eco_side_pair[0].store(profile.eco_side(), Ordering::Release);
        self.eco_side_pair[1].store(profile.eco_side(), Ordering::Release);
        let override_bits = CAMERA_CONSTRAIN_OVERRIDE_BITS.load(Ordering::Acquire);
        let active_camera_bits = if override_bits != 0 {
            override_bits
        } else {
            CAMERA_CONSTRAIN_SCALE.to_bits()
        };
        self.camera_constrain_scale_bits
            .store(active_camera_bits, Ordering::Release);
        for (slot, val) in self.flattening_slot_730_bits.iter().zip(flat) {
            slot.store(val.to_bits(), Ordering::Release);
        }
        for (slot, val) in self.play_area_bounds.iter().zip(play_area_bounds(profile)) {
            slot.store(val.to_bits(), Ordering::Release);
        }
        // One bounded line per side change confirms the `cRegionDecals` extent family the six
        // `RegionDecal*` redirects read (`-half`, `+half`, `side`, `1/half`). The scalars are
        // published on every target; the line is compiled into the shipped loader only.
        if previous_side != side_bits {
            log_region_decal_extents(side, half);
        }
        // One bounded line per near height/normal RTT side change confirms the H6/H7 pair and the
        // 1:1 control-map density at the live A/B. The scalars are published on every target; the
        // line is compiled into the shipped loader only.
        if previous_height_rt_side != height_rt_side {
            log_terrain_height_rt_side(profile.side_meters(), height_rt_side, profile.f0_side());
        }
    }

    /// Snapshot the six `PlayArea` floats the [`super::RegionSeam::EcoGameBounds`] stub writes.
    pub fn play_area_bounds(&self) -> [f32; 6] {
        std::array::from_fn(|index| {
            f32::from_bits(self.play_area_bounds[index].load(Ordering::Acquire))
        })
    }
}

/// Emit one bounded `REGION_DECAL` extents line per side change on the shipped loader target.
///
/// The loader log owner is Windows-only and absent from the host test build, so the line is
/// compiled only for the shipped artifact; the published scalars are asserted on every target.
fn log_region_decal_extents(side: f32, half: f32) {
    #[cfg(all(windows, not(test)))]
    crate::win32_loader::emit_log(
        simoder_core::LogLevel::Info,
        simoder_core::LogSourceType::Loader,
        "simoder.region",
        &format!(
            "REGION_DECAL extents side={} half={} z={} inv_half={}",
            side as u32,
            half,
            2.0 * half,
            1.0 / half
        ),
    );
    #[cfg(not(all(windows, not(test))))]
    let _ = (side, half);
}

/// Publish the renderer preset's terrain-mesh density factor and emit one bounded
/// `REGION_TERRAIN_MESH` line with the derived grid edges.
///
/// Called once from `chunk_renderer::runtime::initialize_chunk_renderer` at loader bootstrap,
/// before the region/city grid clamp runs. `1` keeps the retail counts (Low), `2` (Balanced /
/// Custom) yields 121×121/81×81, `4` (High / Ultra) yields 241×241/161×161; values are clamped to
/// `1..=4` so the 16-bit index ceiling cannot be exceeded. Vanilla/menu still replay retail
/// through the stub's profile-level `custom_active` gate.
pub fn set_terrain_mesh_scale(scale: u32) {
    let clamped = scale.clamp(1, super::terrain_mesh::TERRAIN_REGION_MAX_SCALE);
    let scalars = crate::global_region_registry().active_scalars();
    scalars.terrain_mesh_scale.store(clamped, Ordering::Release);
    log_terrain_mesh_scale(clamped);
}

/// Emit one `REGION_TERRAIN_MESH region-grid` line for the published preset factor.
fn log_terrain_mesh_scale(scale: u32) {
    let path = if scale > 1 { "scaled" } else { "base" };
    let (grid_x, grid_z) = super::terrain_mesh::region_grid_edges(scale);
    let cells_x = grid_x.saturating_sub(1);
    let cells_z = grid_z.saturating_sub(1);
    let index16 = super::terrain_mesh::region_grid_fits_index16(scale);
    #[cfg(all(windows, not(test)))]
    crate::win32_loader::emit_log(
        simoder_core::LogLevel::Info,
        simoder_core::LogSourceType::Loader,
        "simoder.region",
        &format!(
            "REGION_TERRAIN_MESH region-grid path={path} scale={scale} base_cells={}x{} \
             cells={cells_x}x{cells_z} grid_x={grid_x} grid_z={grid_z} index16={index16}",
            super::terrain_mesh::TERRAIN_REGION_BASE_X_CELLS,
            super::terrain_mesh::TERRAIN_REGION_BASE_Z_CELLS,
        ),
    );
    #[cfg(not(all(windows, not(test))))]
    let _ = (path, scale, cells_x, cells_z, grid_x, grid_z, index16);
}

/// Emit one bounded `REGION_HEIGHT_RT` line per near height/normal RTT side change.
///
/// Confirms the `cTerrainHeightMap::Init` height **and** normal RTT side (the paired H6/H7
/// `push [terrain_height_rt_side]` seams) and its texel density against the control-map density;
/// `f0_side` is the unchanged authored F0 raster side (`side / 8`). The loader log owner is
/// Windows-only and absent from the host test build, so the line is compiled only for the shipped
/// artifact; the published scalars are asserted on every target.
fn log_terrain_height_rt_side(side_meters: u32, height_rt_side: u32, f0_side: u32) {
    #[cfg(all(windows, not(test)))]
    crate::win32_loader::emit_log(
        simoder_core::LogLevel::Info,
        simoder_core::LogSourceType::Loader,
        "simoder.region",
        &format!(
            "REGION_HEIGHT_RT height_normal_side={height_rt_side} side={side_meters} \
             meters_per_px={} f0_side={f0_side}",
            side_meters / height_rt_side.max(1)
        ),
    );
    #[cfg(not(all(windows, not(test))))]
    let _ = (side_meters, height_rt_side, f0_side);
}

/// Emit one bounded `CONTROL_MIP_CHAIN` line per declared-reference road-stamp mip factor change.
///
/// The factor is derived from the session's largest declared custom reference, not from the city
/// currently loaded: a Vanilla `2048 m` city loaded in a session that declared an `8 km` city
/// keeps the factor-4 chain (wider than retail for that city), and a compiled-surface lane that
/// pre-expands the stock mips is skipped by the extent guard. The line therefore reports the
/// declared-reference expectation (`reference_m` / `stock_mip1` / `stamp_cell_m`), not the
/// loaded city's actual density; see `docs/architecture/region-engine.md`. Compiled into the
/// shipped loader only.
fn log_control_mip_scale(reference_meters: u32, factor: u32) {
    let mip1 = super::terrain_page::CONTROL_MIP_RETAIL_MIP1_SIDE * factor;
    let stamp_meters = reference_meters / mip1;
    let path = if factor > 1 { "scaled" } else { "retail" };
    #[cfg(all(windows, not(test)))]
    crate::win32_loader::emit_log(
        simoder_core::LogLevel::Info,
        simoder_core::LogSourceType::Loader,
        "simoder.region",
        &format!(
            "CONTROL_MIP_CHAIN scope=declared-reference path={path} factor={factor} \
             reference_m={reference_meters} stock_mip1={mip1} stamp_cell_m={stamp_meters}"
        ),
    );
    #[cfg(not(all(windows, not(test))))]
    let _ = (path, factor, reference_meters, mip1, stamp_meters);
}

/// Emit one bounded `Info` line per promoted `pending_next_load` region reload on the shipped
/// loader target.
fn log_promoted_region_reloads(promoted_owners: &[String]) {
    #[cfg(all(windows, not(test)))]
    for owner in promoted_owners {
        crate::win32_loader::emit_log(
            simoder_core::LogLevel::Info,
            simoder_core::LogSourceType::Mod,
            owner,
            &format!(
                "Applied staged pending_next_load region declaration for mod '{owner}' on city transition"
            ),
        );
    }
    #[cfg(not(all(windows, not(test))))]
    let _ = promoted_owners;
}

/// Emit one bounded `Warning` line when a staged `pending_next_load` reload could not be promoted
/// due to a cross-owner collision on the shipped loader target.
fn log_pending_reload_promotion_failed(owner: &str, error: &str) {
    #[cfg(all(windows, not(test)))]
    crate::win32_loader::emit_log(
        simoder_core::LogLevel::Warning,
        simoder_core::LogSourceType::Mod,
        owner,
        &format!(
            "Failed promoting staged pending_next_load region declaration for mod '{owner}': {error}"
        ),
    );
    #[cfg(not(all(windows, not(test))))]
    let _ = (owner, error);
}

/// Process-owned scalar word addresses for the six `cRegionDecals` extent redirects.
///
/// Each entry is `(seam, target_va)`: the loader writes `target_va` into the seam's
/// [`RegionSeam::imm32_offset`] operand, replacing the retail `.rdata` cell address. The targets
/// are the lock-free [`ActiveRegionScalars`] words the active profile publishes
/// (`side_meters`, `half_extent`, `negative_half_extent`, `inv_half_extent`). No retail data cell
/// (`0x00D23738`, `0x00D037FC`, `0x00D229EC`, `0x00D2B5BC`, `0x00D2A4B0`) is ever written. The
/// mapping is pure and safe so the redirect image can be asserted on the host without a live
/// process.
pub fn region_decal_redirect_targets(scalars: &ActiveRegionScalars) -> [(RegionSeam, u32); 6] {
    let half = (&raw const scalars.half_extent_bits) as u32;
    [
        (
            RegionSeam::RegionDecalBoxDepth,
            (&raw const scalars.side_meters_f32_bits) as u32,
        ),
        (
            RegionSeam::RegionDecalBoxMin,
            (&raw const scalars.negative_half_extent_bits) as u32,
        ),
        (RegionSeam::RegionDecalBoxMax, half),
        (RegionSeam::RegionDecalTransformOffset, half),
        (RegionSeam::RegionDecalTransformMatrixOffset, half),
        (
            RegionSeam::RegionDecalTransformScale,
            (&raw const scalars.inv_half_extent_bits) as u32,
        ),
    ]
}

#[derive(Debug, Clone)]
struct RegisteredProfile {
    owner: String,
    profile: CityDimensionProfile,
    /// The declared region's own environment group accepted alongside the city environment.
    region_environment: Option<u64>,
    /// Whether a region declaration provisioned this environment as a declared custom city whose
    /// dimensions happen to equal the retail `2048 m` profile (the Schema 4 `2 km` city class).
    declared_custom: bool,
    /// Declaration identity and authored raster metadata recorded when registered from a region
    /// declaration, used by hybrid live hot-reload structural diffing.
    identity: Option<DeclaredCityIdentity>,
}

impl RegisteredProfile {
    /// Whether this entry is a custom city environment for the instance gate and the city scope.
    ///
    /// A registered environment is custom when its dimensions differ from the retail `2048 m`
    /// profile **or** a region declaration provisioned it as a declared city at the retail side
    /// (a `2 km` custom city: authored state, rasters and environment, retail-sized maps).
    /// Dimension equality alone does not make a **declared** city vanilla: its emitted instance
    /// gate must accept the environment so the profile-derived bounds/grid override the authored
    /// state metadata (`city-scope custom=true env=… side=2048`). A plain vanilla selection
    /// registered through [`RegionEnvironmentRegistry::register_profile`] with
    /// [`CityDimensionProfile::vanilla`] stays non-custom, so a declared vanilla environment keeps
    /// the retail path.
    const fn is_custom(&self) -> bool {
        self.declared_custom || !self.profile.is_vanilla()
    }
}

/// Resolution of the registered **declared** custom profile(s) while no city is active.
///
/// Cold shader-cache compilation (`CreatePixelShaderCache` / `copyControlMapToHeightMap`) runs
/// after the mod's region declaration registered its profiles (schema4-mount) but before the
/// game arms `activateRegionEnvironment` or publishes a city scope. The registry accessor lets the
/// runtime copy-control selector find that declared profile without guessing: exactly one
/// registered non-vanilla profile is safe to use; none or more than one fails closed to the game's
/// original bytecode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredCustomProfile {
    /// No registered non-vanilla profile (pure vanilla session).
    None,
    /// Exactly one registered non-vanilla profile (the usual single-region mod).
    Single(CityDimensionProfile),
    /// More than one registered non-vanilla profile; the cold selector cannot choose safely.
    Ambiguous,
}

#[derive(Default)]
struct RegistryState {
    profiles: BTreeMap<u64, RegisteredProfile>,
    active_env: Option<u64>,
    /// Region-mod reloads deferred to the next city load / return to menu, keyed by `mod_id`.
    pending_reloads: BTreeMap<String, PendingRegionReload>,
    /// Typed status of the most recent region-mod hot-reload per `mod_id`.
    reload_statuses: BTreeMap<String, RegionReloadStatus>,
    /// Loader runtime-state directory recorded by the last region-declaration pass, used to read
    /// `allocation-state.toon` during Schema 4 live hot-reloads.
    runtime_state_dir: Option<PathBuf>,
}

/// Resolution of one EGB environment against the registry's city profiles and region aliases.
enum StateEnvironmentResolution<'a> {
    /// The environment names exactly one profile: its own `environment_id` or its unique region
    /// alias.
    Profile(u64, &'a RegisteredProfile),
    /// More than one profile provisioned the same declared region alias (for example every
    /// Schema-4 region bakes the shared site-0 donor group `0x6BEC5DFF`). The alias cannot name
    /// one profile, so it must not open custom dimensions or adopt another region's scope.
    SharedAlias,
    /// No profile owns this environment or aliases it.
    Unregistered,
}

/// Resolve `environment` to a unique profile or report that its alias is shared.
///
/// A profile's own `environment_id` is always unambiguous and wins over any alias. A region alias
/// is only usable when exactly one profile provisioned it; a shared donor alias is ambiguous and
/// fails closed instead of selecting the first profile in `BTreeMap` order.
fn resolve_state_environment(
    state: &RegistryState,
    environment: u64,
) -> StateEnvironmentResolution<'_> {
    if let Some(entry) = state.profiles.get(&environment) {
        return StateEnvironmentResolution::Profile(environment, entry);
    }
    let mut owners = state
        .profiles
        .iter()
        .filter(|(_, entry)| entry.region_environment == Some(environment));
    let Some((environment_id, entry)) = owners.next() else {
        return StateEnvironmentResolution::Unregistered;
    };
    if owners.next().is_some() {
        return StateEnvironmentResolution::SharedAlias;
    }
    StateEnvironmentResolution::Profile(*environment_id, entry)
}

/// Find the profile that uniquely owns `environment`: its own `environment_id` or its region alias.
///
/// The registry keeps one profile per city environment, so this is the single alias→profile
/// resolution both the state-header adopter and the diagnostics probe use. A declared region alias
/// provisioned on more than one profile is **shared** and returns `None`, so it can never resolve
/// to an arbitrary profile's dimensions.
fn state_environment_profile(
    state: &RegistryState,
    environment: u64,
) -> Option<(u64, &RegisteredProfile)> {
    match resolve_state_environment(state, environment) {
        StateEnvironmentResolution::Profile(environment_id, entry) => Some((environment_id, entry)),
        StateEnvironmentResolution::SharedAlias | StateEnvironmentResolution::Unregistered => None,
    }
}

/// Which accepted environment set one EGB city environment matched for the active profile.
///
/// The instance gate, the process-wide city gates and the `REGION_ECO_READ` diagnostic all compare
/// an instance/state environment against the **active** profile's accepted set: its own
/// `environment_id` first (the city environment the profile was registered under) and, failing
/// that, the declared region's provisioned alias ([`RegionEnvironmentRegistry::provision_environment_alias`]).
/// The variant names which comparison matched, so a rejected load can print
/// `env_match=profile|alias|none` beside the accepted-set verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceEnvironmentMatch {
    /// The environment equals the active profile's own `environment_id`.
    Profile,
    /// The environment equals an alias provisioned by the active profile.
    Alias,
    /// The environment is outside the active profile's accepted set (fail closed).
    None,
}

/// Serialized map layout of the state whose EGB environment the instance gate is reading.
///
/// A custom region's site-0 state is either the package bootstrap written by a build before the
/// resource-lane upscale (`128 x 128` retail region maps) or a profile-side state carrying the
/// active profile's `eco_side` maps (this build's mount overlay, or the engine's own save). The
/// instance-gate adopter resolves which layout the region on disk uses before adopting the state
/// environment ([`RegionEnvironmentRegistry::adopt_state_environment_with_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateEnvironmentLayout {
    /// The state carries the profile's `eco_side` maps; the owning profile opens the instance.
    Profile,
    /// The state carries an earlier-build `128 x 128` retail region bootstrap; a provisioned region
    /// alias keeps this instance retail and the city instance opens the profile.
    AliasBootstrap,
}

/// How the instance gate lays out a shared-alias region site-`0` read.
///
/// A declared-region alias claimed by more than one profile (the Schema-4 donor site-0 group
/// `0x6BEC5DFF`) cannot identify one region's profile, so it must never adopt another region's
/// scope. An **existing** profile-side site-0 state (saved side above retail, selected by the
/// authoritative active region) can still be read with the dimensions it was serialized at:
///
/// - [`Self::ActiveProfile`]: the already-active profile has the saved state's `eco_side`; its
///   alternate environment is armed for this read while the profile selection, city scope and all
///   render spaces stay untouched.
/// - [`Self::ProvisionedProfile`]: no city was active; a profile sharing the alias with the saved
///   state's `eco_side` is previewed through the scalars and alternate environment only, leaving
///   the city scope and render spaces untouched until the city's own state initializes.
/// - [`Self::Retail`]: every other case (fresh retail `128 x 128` state, unknown side, a
///   non-authoritative source such as `NewestRegionState`, or a side mismatch) keeps the retail
///   layout and changes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedAliasSiteLayout {
    /// Replay retail dimensions; no registry state changed.
    Retail,
    /// The active profile's `eco_side` matches the saved state side; only its alternate environment
    /// was armed for this read.
    ActiveProfile,
    /// No city was active; the matching profile's scalars and alternate environment were published
    /// for this read only, without touching the city scope or render spaces.
    ProvisionedProfile,
}

impl SharedAliasSiteLayout {
    /// Stable token for the `region-alias` log line.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retail => "retail",
            Self::ActiveProfile => "profile-active",
            Self::ProvisionedProfile => "profile-provisioned",
        }
    }
}

/// One reversible profile entry captured in [`OwnerProfileSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotProfileEntry {
    environment_id: u64,
    profile: CityDimensionProfile,
    region_environment: Option<u64>,
    declared_custom: bool,
    identity: Option<DeclaredCityIdentity>,
}

/// Opaque reversible snapshot of one owner's profiles, reload staging state, and registry selection.
///
/// Produced by [`RegionEnvironmentRegistry::snapshot_owner`] and consumed by the reload
/// transaction, so a rejected publication restores the profile set (including `declared_custom`
/// and declaration identity), any staged `pending_next_load` entry, the reload status, and the
/// selected `environment_id`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnerProfileSnapshot {
    profiles: Vec<SnapshotProfileEntry>,
    active_env: Option<u64>,
    pending_reload: Option<PendingRegionReload>,
    reload_status: Option<RegionReloadStatus>,
}

/// Thread-safe, owner-scoped registry of per-`environment_id` custom city dimension profiles.
///
/// Tracks whether a non-vanilla profile is currently active in an [`AtomicBool`] so
/// vanilla `2048 m` hook fast-paths avoid taking the mutex.
///
/// Every registry mutation re-derives the lock-free [`ActiveRegionScalars`] block, which is the
/// single publisher of the process-owned city width the native operand redirects read.
pub struct RegionEnvironmentRegistry {
    custom_active: AtomicBool,
    scalars: ActiveRegionScalars,
    instance_scalars: InstanceInitScalars,
    city_view_active: AtomicBool,
    state: Mutex<RegistryState>,
    /// Largest custom city side declared by the enabled Schema 4 manifests, pre-published before
    /// the declaration pass validates and synthesizes packages.
    ///
    /// `0` until the boot pre-scan runs; `max(2048 m, largest declared city)` afterwards. It is a
    /// process-lifetime lower bound on the reference side so the control-map RT family is created
    /// at the declared side even when the engine's first render-target-manager loop runs while the
    /// declaration pass is still validating/synthesizing. A failed declaration therefore keeps the
    /// pre-sized (safe, larger) control family rather than recreating the family mid-session.
    declared_boot_reference_meters: AtomicU32,
    /// Expected control-map RT side resolved from the declared manifests before device creation.
    ///
    /// `0` until [`Self::pre_publish_declared_control_map_rt_side`] or
    /// [`Self::mark_control_map_rt_side_resolved`] runs; used by the bounded
    /// `control-map-rt-created side=<created> expected=<expected>` boot diagnostic.
    declared_expected_control_map_rt_side: AtomicU32,
    /// Whether the declaration pass resolved (or fail-closed settled) the control-map RT side.
    ///
    /// [`Self::wait_for_declared_control_map_rt_side`] waits on this before the D3D9 device is
    /// handed back to the game.
    declared_control_map_rt_side_resolved: AtomicBool,
    /// Pending/loaded city environment published by the load-time city-scope decision.
    ///
    /// `Some` only while the loader knows which city it is entering (saved-state scan or the
    /// declaring template's single-city declaration). A bare `activateRegionEnvironment` call at
    /// startup leaves this `None`, so an armed profile alone never opens a custom transform.
    city_scope_environment: AtomicU32,
    /// Whether [`Self::city_scope_environment`] was published for a city being loaded.
    city_scope_known: AtomicBool,
    /// [`CityScopeSource`] that last published [`Self::city_scope_environment`], as its one-byte
    /// discriminant (`0` while no city is in scope). Diagnostics only.
    city_scope_source: AtomicU8,
}

impl Default for RegionEnvironmentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Rejection text for a cross-owner environment collision.
///
/// One `environment_id` can only carry one dimension profile, so two mods cannot both drive the
/// same city environment. The message names the owning mod and states both resolutions: enable only
/// one of the declaring mods, or author the colliding package with a distinct city environment id.
fn environment_already_owned(environment_id: u64, owner: &str) -> String {
    format!(
        "region environment {environment_id} (0x{environment_id:08X}) is already owned by '{owner}'; \
         a city environment can only have one dimension profile, so enable only one of the mods \
         that declare it, or rebuild the other package with a distinct city environment id"
    )
}

/// Stable one-byte discriminant for [`CityScopeSource`] in the diagnostics atomic.
fn scope_source_code(source: CityScopeSource) -> u8 {
    match source {
        CityScopeSource::LoadDispatch => 1,
        CityScopeSource::CityObservation => 2,
        CityScopeSource::TemplateDeclaration => 3,
        CityScopeSource::InstanceGate => 4,
    }
}

/// Decode the [`scope_source_code`] discriminant (`0`/unknown = no publisher).
fn scope_source_from_code(code: u8) -> Option<CityScopeSource> {
    match code {
        1 => Some(CityScopeSource::LoadDispatch),
        2 => Some(CityScopeSource::CityObservation),
        3 => Some(CityScopeSource::TemplateDeclaration),
        4 => Some(CityScopeSource::InstanceGate),
        _ => None,
    }
}

impl RegionEnvironmentRegistry {
    /// Create an empty registry with no active custom environment.
    pub const fn new() -> Self {
        Self {
            custom_active: AtomicBool::new(false),
            scalars: ActiveRegionScalars::vanilla(),
            instance_scalars: InstanceInitScalars::vanilla(),
            city_view_active: AtomicBool::new(false),
            state: Mutex::new(RegistryState {
                profiles: BTreeMap::new(),
                active_env: None,
                pending_reloads: BTreeMap::new(),
                reload_statuses: BTreeMap::new(),
                runtime_state_dir: None,
            }),
            declared_boot_reference_meters: AtomicU32::new(0),
            declared_expected_control_map_rt_side: AtomicU32::new(0),
            declared_control_map_rt_side_resolved: AtomicBool::new(false),
            city_scope_environment: AtomicU32::new(0),
            city_scope_known: AtomicBool::new(false),
            city_scope_source: AtomicU8::new(0),
        }
    }

    /// Borrow the lock-free [`ActiveRegionScalars`] block read by x86 detours.
    #[inline]
    pub fn active_scalars(&self) -> &ActiveRegionScalars {
        &self.scalars
    }

    /// Borrow the per-instance [`InstanceInitScalars`] block read by `cEcoGame::InitGame` stubs.
    #[inline]
    pub fn instance_scalars(&self) -> &InstanceInitScalars {
        &self.instance_scalars
    }

    /// Record whether the UI is currently showing a live loaded city (`ingame.hud`).
    #[inline]
    pub fn set_city_view_active(&self, active: bool) {
        self.city_view_active.store(active, Ordering::Release);
    }

    /// Whether the UI is currently showing a live loaded city (`ingame.hud`).
    #[inline]
    pub fn is_city_view_active(&self) -> bool {
        self.city_view_active.load(Ordering::Acquire)
    }

    /// Return the active custom city `(environment_id, profile)` when `environment` belongs to a
    /// different city initializing in the background while the player is already in `CityView`.
    ///
    /// Returns `None` when no custom city is active, when `CityView` is inactive (loading,
    /// region view, main menu), or when `environment` matches the active city or its own region
    /// alias.
    pub fn is_background_neighbor_init(
        &self,
        environment: u32,
    ) -> Option<(u64, CityDimensionProfile)> {
        if environment == 0 || !self.is_city_view_active() {
            return None;
        }
        let state = self.state.lock();
        let active_env = state.active_env?;
        let active_entry = state.profiles.get(&active_env)?;
        if !active_entry.is_custom() {
            return None;
        }
        let env = u64::from(environment);
        if env == active_env || active_entry.region_environment == Some(env) {
            return None;
        }
        Some((active_env, active_entry.profile))
    }

    /// Derive the runtime `f0_side` for `regionStampHeightFromControlPS` (`R7_STAMP_BODY`).
    ///
    /// Pure vanilla sessions (`reference <= 2048`) return `None` so retail shaders stay untouched.
    /// Custom sessions return `(reference / 8).clamp(256, 2048)`, matching
    /// [`CityDimensionProfile::f0_side`] (`512` at 4 km, `1024` at 8 km, `2048` at 16 km).
    pub fn runtime_stamp_f0_side(&self) -> Option<u32> {
        let scoped = self
            .active_city_scope_profile()
            .filter(|profile| !profile.is_vanilla())
            .map(|profile| profile.side_meters())
            .unwrap_or(0);
        let state = self.state.lock();
        let active = state
            .active_env
            .and_then(|id| state.profiles.get(&id))
            .filter(|entry| entry.is_custom())
            .map(|entry| entry.profile.side_meters())
            .unwrap_or(0);
        let largest_declared = state
            .profiles
            .values()
            .filter(|entry| entry.is_custom())
            .map(|entry| entry.profile.side_meters())
            .max()
            .unwrap_or(0);
        drop(state);
        let boot_declared = self.declared_boot_reference_meters.load(Ordering::Acquire);
        let reference = scoped.max(active).max(largest_declared).max(boot_declared);
        (reference > VANILLA_CITY_SIDE_METERS).then(|| (reference / 8).clamp(256, 2048))
    }

    /// Borrow the lock-free custom-active [`AtomicBool`] flag read by x86 detours.
    #[inline]
    pub fn custom_active_flag(&self) -> &AtomicBool {
        &self.custom_active
    }

    /// The session's published control-map render-target side in texels.
    ///
    /// This is the single source the runtime `copyControlMapToHeightMap` selector and the
    /// compiled-surface mount lane both read: `publish_control_map_rt_side` derives it
    /// from the renderer density and the **largest** declared custom city side, so a `4 km` city
    /// in a `4 km + 8 km` session sees the `4096 px` family it actually samples, not its own
    /// `2048 px` profile side. `1024` means no custom control-map side is published (Vanilla or a
    /// dimensionally-vanilla `2 km` city), which keeps the retail bytes.
    #[inline]
    pub fn published_control_map_rt_side(&self) -> u32 {
        self.scalars.control_map_rt_side.load(Ordering::Acquire)
    }

    /// Fast lock-free check used by native hooks to bypass custom paths for vanilla `2048 m`.
    ///
    /// This is the **profile-level** gate: it only says that a non-vanilla
    /// [`CityDimensionProfile`] is selected, not that the running `cEcoGame` instance is the city
    /// the profile was authored for. Almost every native site needs both levels and calls
    /// [`Self::is_city_custom_active`] instead. Two seams consult the profile level directly because
    /// they run before `cEcoGame::InitGame` publishes the city environment: the Bullet
    /// collision-extents seam ([`super::RegionSeam::CollisionAddTerrain`]) and the compiled
    /// vertex-shader cache seam ([`super::RegionSeam::CreateVertexShaderCache`], whose emitted gate
    /// adds the published-city comparison as soon as that context exists). See [`super::stubs`] for
    /// both emitted gates and their documented trade-offs.
    #[inline]
    pub fn is_custom_active(&self) -> bool {
        self.custom_active.load(Ordering::Acquire)
    }

    /// The single two-level custom-dimension decision every gated site consults.
    ///
    /// A custom `CityDimensionProfile` may only scale the **city** it was authored for. The first
    /// level is [`Self::is_custom_active`] (a non-vanilla profile is selected); the second is the
    /// `cEcoGame` context: the profile's `environment_id` (or the provisioned alternate environment
    /// recorded by [`Self::provision_environment_alias`]) must equal the EGB environment of the
    /// most recently initialized `cEcoGame` instance ([`ActiveRegionScalars::city_environment`]).
    ///
    /// `cEcoGame::Read` stores the loaded state's EGB environment in `[cEcoGame+0x3D4]` and then
    /// calls `cEcoGame::InitGame`, which the shared instance gate observes: the city instance
    /// publishes the city environment (`0xE11F2425` for the measured custom city) and the region
    /// game publishes its own authored environment (`0x6BEC5DFF`, measured). Consequently a custom
    /// profile is active for the city and inactive for the region map view, whose terrain paths
    /// run through the same process-wide sites without ever seeing a `cEcoGame` instance.
    ///
    /// The high half of the profile id must be zero because the EGB field is `u32`, and a profile
    /// whose id is `0` never matches before the first `InitGame` publishes a real environment
    /// ([`ActiveRegionScalars::city_environment_known`]). This is the exact decision the emitted
    /// x86 gate in [`super::stubs`] reproduces, so no site carries its own variant.
    #[inline]
    pub fn is_city_custom_active(&self) -> bool {
        if !self.is_custom_active() {
            return false;
        }
        if !self.scalars.city_environment_known.load(Ordering::Acquire) {
            return false;
        }
        let city_environment = self.scalars.city_environment.load(Ordering::Acquire);
        self.instance_environment_match(city_environment) != InstanceEnvironmentMatch::None
    }

    /// Name how one EGB city environment matches the active profile's accepted set.
    ///
    /// This is the single comparison both the emitted city gates ([`super::stubs`]) and the
    /// `REGION_ECO_READ` diagnostic describe: [`InstanceEnvironmentMatch::Profile`] is the active
    /// profile's own `environment_id`, [`InstanceEnvironmentMatch::Alias`] is an environment alias
    /// that **the same profile** provisioned for a declared region, and
    /// [`InstanceEnvironmentMatch::None`] is every other id (fail closed to retail).
    ///
    /// The alias word is published only for the selected profile
    /// ([`ActiveRegionScalars::alternate_environment_id`]), so an inactive profile's alias can
    /// never match: switching the selection drops the previous city's alias from the comparison.
    #[inline]
    pub fn instance_environment_match(&self, environment: u32) -> InstanceEnvironmentMatch {
        let accepts =
            |environment_id: u64| u32::try_from(environment_id).is_ok_and(|id| environment == id);
        if accepts(self.scalars.environment_id.load(Ordering::Acquire)) {
            InstanceEnvironmentMatch::Profile
        } else if accepts(
            self.scalars
                .alternate_environment_id
                .load(Ordering::Acquire),
        ) {
            InstanceEnvironmentMatch::Alias
        } else {
            InstanceEnvironmentMatch::None
        }
    }

    /// The active custom profile, but only while [`Self::is_city_custom_active`] holds.
    ///
    /// The `flatScale` setter detour uses this accessor instead of [`Self::active_profile`], so it
    /// falls back to the retail argument in the region map view and every other non-city context.
    pub fn active_city_profile(&self) -> Option<CityDimensionProfile> {
        if !self.is_city_custom_active() {
            return None;
        }
        self.active_profile()
    }

    /// Activate the profile a declared custom region provisioned for a loaded state's environment.
    ///
    /// `cEcoGame::Read` stores the loaded state's EGB environment in `[cEcoGame+0x3D4]` before it
    /// calls `cEcoGame::InitGame`, so the shared instance gate can observe the environment of the
    /// state it is initializing **before** any UI observation reports the city. A UI-click load
    /// never runs [`super::activation::adopt_load_dispatch_decision`], so without this call the
    /// gate would compare that environment with a previously selected profile and replay the
    /// retail dimensions, failing the state read (`REGION_ECO_READ result=0` =>
    /// `SC_CITY_LOAD_FAILED_ERROR 102`).
    ///
    /// The environment is accepted only when a declared custom region **provisioned** it: either
    /// as a registered profile's own `environment_id` or as that profile's declared region alias
    /// ([`Self::provision_environment_alias`]). A registered vanilla profile, an unprovisioned
    /// (vanilla or foreign) id, and the pre-init `0` leave the selection untouched, so the
    /// instance gate's existing comparison still fails closed to the retail path and a vanilla
    /// city cannot leak the previous city's dimensions.
    ///
    /// The load-time city scope is republished here with the accepted id: a UI-click load has no
    /// earlier dispatch publication, so the state read that follows `InitGame` would otherwise see
    /// the **previous** city's scope (or a cleared one) while the instance gate already applies the
    /// new city's dimensions, leaving a half-published state.
    ///
    /// The scope is the **owning profile's** city environment, never the accepted id itself: when
    /// the state header carries a provisioned region alias, publishing that alias made the scope a
    /// profile-less id (`side=vanilla` in the probes) while the instance gate applied the profile's
    /// custom dimensions — the inconsistent scope that failed the second-region UI load. Resolving
    /// the alias to its owner keeps `is_city_scope_custom` and `active_city_scope_profile` on the
    /// same profile as `is_city_custom_active` for every instance of this load. A profile other than
    /// the current scope **replaces** the scope rather than merging; an unprovisioned or
    /// declared-vanilla id clears it so the previous city's custom lanes can never stay armed
    /// (fail closed). The later UI observation still re-adopts the same environment as an
    /// idempotent confirmation and re-mounts the overlay/shader lanes when the scope profile changed.
    ///
    /// Returns the profile this call activated, or `None` when the state environment was already
    /// accepted or is not a provisioned custom environment.
    pub fn adopt_state_environment(&self, environment: u32) -> Option<CityDimensionProfile> {
        self.adopt_state_environment_with_layout(environment, StateEnvironmentLayout::Profile)
    }

    /// Adopt a state-header environment knowing which serialized map layout that state carries.
    ///
    /// A custom region's site-0 state has two layouts:
    ///
    /// - A region created by a build **before** the resource-lane upscale copies the declared
    ///   package's regional site-0 bootstrap, which is the retail `128 x 128` layout. Its region
    ///   instance must stay retail so the per-map serialized-cell-count check matches; the following
    ///   city instance (whose state carries the profile environment and `eco_side` maps) activates
    ///   the profile.
    /// - A **profile-side region state** — the mount overlay this build's declaration pass prepares
    ///   (`crate::resource_bridge::region_bootstrap`) or the engine's own save of a loaded region —
    ///   carries the active profile's `eco_side` maps under the provisioned region alias, so the
    ///   alias gate opens with the profile dimensions.
    ///
    /// [`StateEnvironmentLayout::AliasBootstrap`] therefore only keeps the **alias** case retail:
    /// the active profile scalars and any stale scope are cleared, while the registered profile
    /// stays available for the city instance that follows. A profile's own `environment_id`
    /// always adopts regardless of the layout hint, so the hint can only ever narrow an alias.
    ///
    /// Returns the profile this call activated, or `None` when the state environment was already
    /// accepted, kept retail for an earlier-build alias bootstrap, or is not a provisioned custom
    /// environment.
    pub fn adopt_state_environment_with_layout(
        &self,
        environment: u32,
        layout: StateEnvironmentLayout,
    ) -> Option<CityDimensionProfile> {
        if environment == 0 {
            return None;
        }
        let environment = u64::from(environment);
        // A shared declared-region alias (the Schema-4 donor site-0 group provisioned on more than
        // one profile) cannot identify a region or city. Leave the active profile, city scope and
        // dimension scalars untouched so a site-0 state read never clobbers the city that is
        // currently active; the instance gate keeps the state on the retail layout.
        if matches!(
            resolve_state_environment(&self.state.lock(), environment),
            StateEnvironmentResolution::SharedAlias
        ) {
            return None;
        }
        if layout == StateEnvironmentLayout::AliasBootstrap {
            let mut state = self.state.lock();
            let is_custom_alias = state_environment_profile(&state, environment).is_some_and(
                |(environment_id, entry)| environment_id != environment && entry.is_custom(),
            );
            if is_custom_alias {
                if state.active_env.take().is_some() {
                    self.refresh_active(&mut state);
                }
                drop(state);
                self.set_city_scope(None, CityScopeSource::InstanceGate);
                return None;
            }
        }
        let mut state = self.state.lock();
        let is_active_or_own_alias = state.active_env.is_some_and(|active| {
            active == environment
                || state
                    .profiles
                    .get(&active)
                    .is_some_and(|entry| entry.region_environment == Some(environment))
        });
        let mut promoted = if !is_active_or_own_alias {
            self.promote_pending_reloads_locked(&mut state, Some(environment), false)
        } else {
            Vec::new()
        };
        let found = state_environment_profile(&state, environment)
            .map(|(environment_id, entry)| (environment_id, entry.is_custom(), entry.profile));
        match found {
            Some((environment_id, true, profile)) => {
                // An id that maps to the already-active profile only refreshes the scope; it must
                // stay an idempotent confirmation for a repeated `InitGame` of the same load. The
                // scalars are re-derived from the profile so a temporary shared-alias alternate
                // environment armed for a region site-0 read is cleared by the city's own state.
                let adopted = if state.active_env == Some(environment_id) {
                    self.refresh_active(&mut state);
                    None
                } else {
                    state.active_env = Some(environment_id);
                    self.refresh_active(&mut state);
                    Some(profile)
                };
                drop(state);
                log_promoted_region_reloads(&promoted);
                // Publish the owning profile's city environment, never the accepted alias, so the
                // load-time scope and the instance gate name the same profile. A
                // stale/previous scope is replaced rather than merged.
                self.set_city_scope(
                    u32::try_from(environment_id).ok(),
                    CityScopeSource::InstanceGate,
                );
                adopted
            }
            // Unknown or declared-vanilla: the state header cannot open the gate, so fail closed by
            // clearing both the active profile scalars (including ungated `flattening_slot_730_bits`)
            // and the city scope so a vanilla city never inherits a custom city's `1/side` divisor.
            Some(_) | None => {
                if state.active_env.take().is_some() {
                    self.refresh_active(&mut state);
                }
                promoted.extend(self.promote_pending_reloads_locked(&mut state, None, true));
                drop(state);
                log_promoted_region_reloads(&promoted);
                self.set_city_scope(None, CityScopeSource::InstanceGate);
                None
            }
        }
    }

    /// Prepare the instance gate for an existing shared-alias region site-`0` state.
    ///
    /// `alias_environment` is the shared declared-region alias (for example `0x6BEC5DFF`),
    /// `saved_side` is the first serialized EcoMap side of the region's own site-0 state read from
    /// disk, and `source` names which save evidence selected it. The read is opened only for an
    /// authoritative [`AliasStateSource::ActiveRegionState`] or [`AliasStateSource::FreshRegionState`]
    /// decision whose `saved_side` matches a registered custom profile sharing the alias. A retail
    /// `128`-side state also matches when the shared alias has a `2 km` custom profile (for example
    /// a Schema-4 conversion of a retail 2 km region, or a 2 km city in a mixed-size region); a
    /// region with only larger profiles still needs a profile-side (`> 128`) state:
    ///
    /// - An already-active custom profile whose `eco_side` equals `saved_side` keeps its profile
    ///   selection, city scope and scalar side untouched; only its alternate environment is armed
    ///   for this read ([`SharedAliasSiteLayout::ActiveProfile`]).
    /// - With no active profile, a published city scope whose profile's `eco_side` matches
    ///   `saved_side`, or else a registered profile sharing the alias with that `eco_side`, is
    ///   previewed by publishing its scalars and arming its alternate environment for this read
    ///   only ([`SharedAliasSiteLayout::ProvisionedProfile`]). A published scope naming a different
    ///   side is never clobbered.
    /// - Every other case — a fresh `128 x 128` bootstrap, an unknown side, a non-active-region
    ///   source such as [`AliasStateSource::NewestRegionState`], an alias that is not shared, or a
    ///   side mismatch — returns [`SharedAliasSiteLayout::Retail`] and changes nothing.
    ///
    /// The next accepted city environment re-derives the profile scalars and clears the temporary
    /// alternate environment through `RegionEnvironmentRegistry::refresh_active`. This method
    /// never publishes a city scope, never defers the spare-uniform upload and never switches the
    /// chunk renderer world space.
    pub fn prepare_shared_alias_site_state(
        &self,
        alias_environment: u32,
        saved_side: Option<u32>,
        source: AliasStateSource,
    ) -> SharedAliasSiteLayout {
        let Some(saved_side) = saved_side.filter(|side| *side >= RETAIL_CITY_STATE_MAP_SIDE) else {
            return SharedAliasSiteLayout::Retail;
        };
        if alias_environment == 0
            || !matches!(
                source,
                AliasStateSource::ActiveRegionState | AliasStateSource::FreshRegionState
            )
        {
            return SharedAliasSiteLayout::Retail;
        }
        let alias = u64::from(alias_environment);
        let mut state = self.state.lock();
        let is_shared_alias = !state.profiles.contains_key(&alias)
            && state
                .profiles
                .values()
                .filter(|entry| entry.region_environment == Some(alias))
                .count()
                > 1;
        if !is_shared_alias {
            return SharedAliasSiteLayout::Retail;
        }
        if let Some(active) = state.active_env {
            let Some(entry) = state.profiles.get(&active) else {
                return SharedAliasSiteLayout::Retail;
            };
            if entry.is_custom() && entry.profile.eco_side() == saved_side {
                // Arm only the alternate environment: the active profile, its scope and its
                // scalar side stay exactly as they are so an active city is never clobbered.
                self.scalars
                    .alternate_environment_id
                    .store(alias, Ordering::Release);
                return SharedAliasSiteLayout::ActiveProfile;
            }
            // A mixed-size region keeps the retail 128-side regional site-0 state so the native
            // region view renders its roads, ramps, rail and bridges. When a larger city profile
            // is active (for example the 8 km city), preview the 2 km profile sharing this alias
            // for the site-0 read only; the next accepted city environment restores the active
            // city profile through `refresh_active`. Without a 128 profile the state cannot be
            // read at this side, so keep the fail-closed retail layout.
            if saved_side == RETAIL_CITY_STATE_MAP_SIDE {
                let Some((environment_id, _)) = state.profiles.iter().find(|(_, candidate)| {
                    candidate.region_environment == Some(alias)
                        && candidate.is_custom()
                        && candidate.profile.eco_side() == saved_side
                }) else {
                    return SharedAliasSiteLayout::Retail;
                };
                let target = *environment_id;
                state.active_env = Some(target);
                self.refresh_active(&mut state);
                self.scalars
                    .alternate_environment_id
                    .store(alias, Ordering::Release);
                return SharedAliasSiteLayout::ProvisionedProfile;
            }
            return SharedAliasSiteLayout::Retail;
        }
        let target = match self.city_scope() {
            Some(scope) => match state_environment_profile(&state, u64::from(scope)) {
                Some((environment_id, entry))
                    if entry.is_custom() && entry.profile.eco_side() == saved_side =>
                {
                    environment_id
                }
                // A published scope names a different-size city. A retail 128-side mixed region
                // still opens through its 2 km profile; the scope id itself is not rewritten.
                _ if saved_side == RETAIL_CITY_STATE_MAP_SIDE => {
                    let Some((environment_id, _)) = state.profiles.iter().find(|(_, candidate)| {
                        candidate.region_environment == Some(alias)
                            && candidate.is_custom()
                            && candidate.profile.eco_side() == saved_side
                    }) else {
                        return SharedAliasSiteLayout::Retail;
                    };
                    *environment_id
                }
                _ => return SharedAliasSiteLayout::Retail,
            },
            None => {
                let Some((environment_id, _)) = state.profiles.iter().find(|(_, entry)| {
                    entry.region_environment == Some(alias)
                        && entry.is_custom()
                        && entry.profile.eco_side() == saved_side
                }) else {
                    return SharedAliasSiteLayout::Retail;
                };
                *environment_id
            }
        };
        state.active_env = Some(target);
        self.refresh_active(&mut state);
        // `refresh_active` publishes the unique alias only; this shared alias is armed for the
        // site-0 read and cleared by the next accepted city environment.
        self.scalars
            .alternate_environment_id
            .store(alias, Ordering::Release);
        SharedAliasSiteLayout::ProvisionedProfile
    }

    /// Look up the custom profile for a background `shared_alias` (`site-0`) `InitGame` while the
    /// player is live in `CityView`, without mutating any registry or global scalar state.
    ///
    /// Returns `Some(profile)` only when `alias_environment` is a shared alias, `source` is
    /// authoritative (`ActiveRegionState` or `FreshRegionState`), `saved_side` is strictly larger
    /// than the retail `128`-side site-0 layout, and a custom profile sharing the alias matches
    /// `saved_side`. Returns `None` for retail `128`-side site-0 states (which keep the vanilla
    /// `EcoGameGrid` replay), non-authoritative sources, and unmatched sides.
    pub fn shared_alias_background_profile(
        &self,
        alias_environment: u32,
        saved_side: Option<u32>,
        source: AliasStateSource,
    ) -> Option<CityDimensionProfile> {
        let saved_side = saved_side.filter(|&side| side > RETAIL_CITY_STATE_MAP_SIDE)?;
        if alias_environment == 0
            || !matches!(
                source,
                AliasStateSource::ActiveRegionState | AliasStateSource::FreshRegionState
            )
        {
            return None;
        }
        let alias = u64::from(alias_environment);
        let state = self.state.lock();
        let is_shared_alias = !state.profiles.contains_key(&alias)
            && state
                .profiles
                .values()
                .filter(|entry| entry.region_environment == Some(alias))
                .count()
                > 1;
        if !is_shared_alias {
            return None;
        }
        state
            .profiles
            .values()
            .find(|entry| {
                entry.region_environment == Some(alias)
                    && entry.is_custom()
                    && entry.profile.eco_side() == saved_side
            })
            .map(|entry| entry.profile)
    }

    /// Resolve a state-header environment to the profile that uniquely provisioned it.
    ///
    /// Returns `(profile_environment_id, profile)` when `environment` is a registered profile's own
    /// `environment_id` or that profile's provisioned declared-region alias
    /// ([`Self::provision_environment_alias`]); `None` for the pre-init `0` and an unprovisioned id.
    /// A declared-region alias shared by more than one profile (the Schema-4 donor site-0 group) is
    /// ambiguous and also returns `None`; use [`Self::state_environment_is_shared_alias`] to tell
    /// the shared alias apart from an unregistered environment.
    /// A registered [`CityDimensionProfile::vanilla`] profile is still returned, so callers that
    /// require a custom profile check [`Self::state_environment_is_custom`] (a declared `2 km`
    /// custom city is dimensionally vanilla yet custom). Read-only: the instance-gate adopter uses
    /// it to name the alias→profile mapping in its `city-scope` line and the `REGION_ECO_READ`
    /// probe uses it to report which profile owns the published scope.
    pub fn state_environment_owner(&self, environment: u32) -> Option<(u64, CityDimensionProfile)> {
        if environment == 0 {
            return None;
        }
        let state = self.state.lock();
        state_environment_profile(&state, u64::from(environment))
            .map(|(environment_id, entry)| (environment_id, entry.profile))
    }

    /// Number of profiles that provisioned `environment` as their declared-region alias.
    ///
    /// A profile's own `environment_id` is not an alias and reports `0`. More than one profile
    /// sharing the same alias means the alias is ambiguous: the Schema-4 donor site-0 group
    /// `0x6BEC5DFF` is provisioned on every city profile of every installed region, so it cannot
    /// identify one region's dimensions. Returns `0` for the pre-init `0` and unregistered ids.
    pub fn state_environment_alias_profile_count(&self, environment: u32) -> usize {
        let environment = u64::from(environment);
        if environment == 0 {
            return 0;
        }
        let state = self.state.lock();
        if state.profiles.contains_key(&environment) {
            return 0;
        }
        state
            .profiles
            .values()
            .filter(|entry| entry.region_environment == Some(environment))
            .count()
    }

    /// Whether `environment` is a declared-region alias claimed by more than one profile.
    ///
    /// A shared alias is ambiguous and must neither open custom dimensions nor clobber an active
    /// city's profile/scope.
    pub fn state_environment_is_shared_alias(&self, environment: u32) -> bool {
        self.state_environment_alias_profile_count(environment) > 1
    }

    /// Whether `environment` belongs to a custom city profile (declared or non-vanilla dimensions).
    ///
    /// The instance-gate adopter and the region-bootstrap overlay must accept a **declared** `2 km`
    /// custom city even though its dimensions equal the retail `2048 m` profile, while a plain
    /// registered vanilla selection stays non-custom. `false` for `0`, unregistered ids and a
    /// shared/ambiguous declared-region alias (see [`Self::state_environment_is_shared_alias`]).
    pub fn state_environment_is_custom(&self, environment: u32) -> bool {
        if environment == 0 {
            return false;
        }
        let state = self.state.lock();
        state_environment_profile(&state, u64::from(environment))
            .is_some_and(|(_, entry)| entry.is_custom())
    }

    /// Every EGB environment the registry knows, sorted ascending.
    ///
    /// Includes each registered profile's own `environment_id` and every declared-region alias
    /// provisioned for it ([`Self::provision_environment_alias`]). An empty list means no mod
    /// registered a profile (a pure-vanilla session); load diagnostics use this list to name the
    /// registered environments in an unknown-environment warning.
    pub fn registered_environment_ids(&self) -> Vec<u64> {
        let state = self.state.lock();
        let mut environments: Vec<u64> = state.profiles.keys().copied().collect();
        environments.extend(
            state
                .profiles
                .values()
                .filter_map(|entry| entry.region_environment),
        );
        environments.sort_unstable();
        environments.dedup();
        environments
    }

    /// Publish the environment of the city the loader is entering (`None` = no city in scope).
    ///
    /// This is the **third** level of the city gate: the profile level
    /// ([`Self::is_custom_active`]) says a mod armed dimensions at startup, the published
    /// `cEcoGame` level ([`Self::is_city_custom_active`]) only exists after `InitGame`, and this
    /// load-time scope says which city the loader is provisioning **before** its shaders and
    /// resources are created. `source` is recorded so diagnostics can name the publisher. Returns
    /// whether the scope **value** changed.
    pub fn set_city_scope(&self, environment: Option<u32>, source: CityScopeSource) -> bool {
        let previous = self.city_scope();
        match environment {
            Some(environment) => {
                self.city_scope_environment
                    .store(environment, Ordering::Release);
                self.city_scope_source
                    .store(scope_source_code(source), Ordering::Release);
                self.city_scope_known.store(true, Ordering::Release);
            }
            None => {
                self.city_view_active.store(false, Ordering::Release);
                self.city_scope_known.store(false, Ordering::Release);
                self.city_scope_environment.store(0, Ordering::Release);
                self.city_scope_source.store(0, Ordering::Release);
            }
        }
        previous != environment
    }

    /// Environment of the city currently being loaded or rendered, when one is known.
    pub fn city_scope(&self) -> Option<u32> {
        self.city_scope_known
            .load(Ordering::Acquire)
            .then(|| self.city_scope_environment.load(Ordering::Acquire))
    }

    /// Which publisher last set [`Self::city_scope`] (`None` when no city is in scope).
    ///
    /// Diagnostics only: the probe line names the scope publisher so a failed load proves whether
    /// the scope came from the load dispatch, the instance gate, the template declaration or the
    /// periodic UI observation.
    pub fn city_scope_source(&self) -> Option<CityScopeSource> {
        if !self.city_scope_known.load(Ordering::Acquire) {
            return None;
        }
        scope_source_from_code(self.city_scope_source.load(Ordering::Acquire))
    }

    /// Whether the city in scope is the custom profile's city.
    ///
    /// A profile armed by `activateRegionEnvironment` alone is **not** city-scoped: the startup
    /// declaration does not name a city, so every custom transform stays on the retail path until
    /// the loader publishes the entered city's environment. This is the gate every resource,
    /// shader and data-lane substitution consults.
    #[inline]
    pub fn is_city_scope_custom(&self) -> bool {
        if !self.is_custom_active() {
            return false;
        }
        let Some(environment) = self.city_scope() else {
            return false;
        };
        self.instance_environment_match(environment) != InstanceEnvironmentMatch::None
    }

    /// The active custom profile, but only while the city being loaded is its city.
    ///
    /// Resource substitution, shader rewrites and data-lane patches use this accessor instead of
    /// [`Self::active_profile`], so a custom profile that is merely armed for a later city can
    /// never rewrite a vanilla city's shaders or resources.
    pub fn active_city_scope_profile(&self) -> Option<CityDimensionProfile> {
        if !self.is_city_scope_custom() {
            return None;
        }
        self.active_profile()
    }

    /// `flatScale` value the `TerrainScaleSetter` detour forwards to the retail setter.
    ///
    /// The profile half extent applies only when the two-level gate holds; every other context
    /// (no profile, vanilla profile, region map view) forwards the retail argument unchanged so
    /// the retail terrain scale is what the game already asked for.
    pub fn terrain_scale_override(&self, retail: f32) -> f32 {
        self.active_city_profile()
            .map_or(retail, |profile| profile.half_extent_meters())
    }

    /// Currently selected `environment_id` (`None` when no environment is activated).
    ///
    /// An activated [`CityDimensionProfile::vanilla`] profile is a legal selection, so this
    /// accessor may return `Some` while [`Self::is_custom_active`] is `false` and
    /// [`Self::active_profile`] is `None`.
    #[inline]
    pub fn active_environment_id(&self) -> Option<u64> {
        self.state.lock().active_env
    }

    /// Re-derive the lock-free scalars and custom-active flag from the stored state.
    ///
    /// Every registry mutation funnels through this helper so the native fast-path flag can
    /// never disagree with the active `environment_id` after a profile is replaced, pruned,
    /// or removed while active.
    fn refresh_active(&self, state: &mut RegistryState) {
        let active = state
            .active_env
            .and_then(|id| state.profiles.get(&id))
            .map(|entry| {
                // A declared-region alias is only published for the instance gate when the active
                // profile is its sole owner. When several profiles share the donor site-0 group
                // (multi-region / multi-city Schema-4 sessions), the alias is ambiguous and must
                // not open custom dimensions for another region's state.
                let unique_alias = entry.region_environment.filter(|alias| {
                    state
                        .profiles
                        .values()
                        .filter(|other| other.region_environment == Some(*alias))
                        .count()
                        == 1
                });
                (
                    entry.profile,
                    unique_alias,
                    entry.region_environment,
                    entry.is_custom(),
                )
            });
        // The render/stamp gate accepts the active custom profile's declared-region alias even when
        // several profiles share it and even for a fresh `128`-side region state. The value is
        // derived only from the active profile, so switching or clearing the selection always
        // clears it; `alternate_environment_id` keeps its unique-alias-only contract.
        let render_alias = match state.active_env.and_then(|id| state.profiles.get(&id)) {
            Some(entry) if entry.is_custom() => entry
                .region_environment
                .and_then(|alias| u32::try_from(alias).ok())
                .filter(|alias| *alias != 0)
                .unwrap_or(0),
            _ => 0,
        };
        let alternate = match active {
            Some((profile, region_environment, _, is_custom)) => {
                self.scalars.apply(&profile);
                self.custom_active.store(is_custom, Ordering::Release);
                region_environment.unwrap_or(0)
            }
            None => {
                state.active_env = None;
                self.scalars.apply(&CityDimensionProfile::vanilla());
                self.custom_active.store(false, Ordering::Release);
                0
            }
        };
        // Publish the selected environment for the `InitGame` instance gate; `0` when no
        // environment is selected. Stored after the profile scalars so a concurrent reader that
        // sees a non-zero id also sees the matching dimension values.
        self.scalars
            .environment_id
            .store(state.active_env.unwrap_or(0), Ordering::Release);
        self.scalars
            .alternate_environment_id
            .store(alternate, Ordering::Release);
        self.scalars
            .render_alias_environment
            .store(render_alias, Ordering::Release);
        self.publish_control_map_rt_side(state);
    }

    /// Re-publish the control-map render-target side from the renderer density and the largest
    /// declared custom city side.
    ///
    /// Called when the renderer config is armed and on every registry mutation via
    /// `refresh_active`, because the engine creates the shared control-map RT before a
    /// city is selected. The boot pre-scan of the declared manifests runs earlier through
    /// [`Self::pre_publish_declared_control_map_rt_side`].
    pub fn refresh_control_map_rt_side(&self) {
        let state = self.state.lock();
        self.publish_control_map_rt_side(&state);
    }

    /// Pre-publish the control-map RT side from the declared city extents before the declaration
    /// pass validates and synthesizes packages.
    ///
    /// The engine's render-target-manager loop runs as soon as the D3D9 device exists, on the game
    /// thread, while the loader worker is still loading declarations. Without this early publish
    /// the loop reads the Vanilla default (`1024 px` at the retail `2 m/px`) and creates the
    /// `controlMapRT`/`controlMapRT2`/`controlMap4Cpu`/`controlMapDepth` family at the wrong side;
    /// the city load then re-creates the RTs from those descriptors without re-registering them.
    /// Publishing the declared extents first makes the first loop create the family at the declared
    /// side (`2048` for a `4 km` city, `4096` for an `8 km` city, `1024` Vanilla-only).
    ///
    /// `declared_reference_meters` is `max(2048 m, largest declared custom city side)` from the
    /// cheap manifest pre-scan; the side is `control_map_side(declared_reference_meters)`, clamped
    /// to the D3D9 texture limit. The reference only ever grows within the session
    /// (`fetch_max`), so a later pass with a smaller declaration cannot shrink a pre-sized family.
    /// The method is idempotent and marks the side resolved so the device-creation gate stops
    /// waiting. Returns the published side.
    pub fn pre_publish_declared_control_map_rt_side(&self, declared_reference_meters: u32) -> u32 {
        let reference = declared_reference_meters.max(VANILLA_CITY_SIDE_METERS);
        self.declared_boot_reference_meters
            .fetch_max(reference, Ordering::AcqRel);
        {
            let state = self.state.lock();
            self.publish_control_map_rt_side(&state);
        }
        let published = self.scalars.control_map_rt_side.load(Ordering::Acquire);
        self.declared_expected_control_map_rt_side
            .fetch_max(published, Ordering::AcqRel);
        self.declared_control_map_rt_side_resolved
            .store(true, Ordering::Release);
        published
    }

    /// Mark the boot control-map side resolved without a custom declaration.
    ///
    /// Used when mods are disabled or the bootstrap worker exits before the declaration pass; the
    /// current (Vanilla default) side is the expectation, so the device-creation gate does not wait
    /// out its full timeout. Fail closed: the published scalar is never changed here.
    pub fn mark_control_map_rt_side_resolved(&self) {
        let published = self.scalars.control_map_rt_side.load(Ordering::Acquire);
        self.declared_expected_control_map_rt_side
            .fetch_max(published, Ordering::AcqRel);
        self.declared_control_map_rt_side_resolved
            .store(true, Ordering::Release);
    }

    /// Whether the declaration pass resolved (or fail-closed settled) the control-map RT side.
    #[inline]
    pub fn declared_control_map_rt_side_resolved(&self) -> bool {
        self.declared_control_map_rt_side_resolved
            .load(Ordering::Acquire)
    }

    /// Expected control-map RT side for the created-vs-expected boot diagnostic.
    ///
    /// The higher of the declared boot expectation and the currently published side, so a family
    /// created before a later profile published a larger side is still reported as a mismatch
    /// (`side=<created> expected=<expected>`). Always at least the published side (`1024` on a
    /// fresh registry at the retail `2 m/px`).
    pub fn expected_control_map_rt_side(&self) -> u32 {
        self.declared_expected_control_map_rt_side
            .load(Ordering::Acquire)
            .max(self.scalars.control_map_rt_side.load(Ordering::Acquire))
    }

    /// Wait up to `timeout` for the declaration pass to resolve the control-map RT side.
    ///
    /// Called on the game thread before the D3D9 device becomes usable
    /// ([`super::control_map_boot::await_control_map_rt_side_before_device`]), so the first
    /// render-target-manager loop always sees the declared side. Returns `true` once resolved and
    /// `false` when the timeout elapsed (the caller logs the fail-closed line and keeps the current
    /// side). The wait is short: the pre-scan only reads the declared city extents and runs before
    /// the declaration pass's validation/synthesis.
    pub fn wait_for_declared_control_map_rt_side(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if self.declared_control_map_rt_side_resolved() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Store the control-map RT side for the largest custom city this session can load.
    ///
    /// The target is `max(2048 m, largest declared custom side, boot-pre-scanned declared side) /
    /// controlMapMetersPerPixel`, clamped to the D3D9 `8192 px` texture limit. With the default
    /// retail `2 m/px` that is `1024 px` for a Vanilla-only session, `2048 px` for a `4 km` city
    /// and `4096 px` for an `8 km` city; `4`/`8 m/px` coarsen both and `1 m/px` refines them.
    fn publish_control_map_rt_side(&self, state: &RegistryState) {
        let largest_declared = state
            .profiles
            .values()
            .filter(|entry| entry.is_custom())
            .map(|entry| entry.profile.side_meters())
            .max()
            .unwrap_or(0);
        let boot_declared = self.declared_boot_reference_meters.load(Ordering::Acquire);
        let reference = largest_declared
            .max(simoder_formats::VANILLA_CITY_SIDE_METERS)
            .max(boot_declared);
        let side = control_map_side(reference);
        let previous = self
            .scalars
            .control_map_rt_side
            .swap(side, Ordering::Release);
        // The road-stamp mip chain (`controlMapRT_Mip1..5` / `controlMapDepth_Mip1..3`) follows
        // the same declared reference as the base control family, so the first manager loop
        // already resolves the wider stock mip records together with the base targets.
        let mip_scale = super::terrain_page::control_mip_scale_for_side(reference);
        let previous_mip_scale = self
            .scalars
            .control_mip_scale
            .swap(mip_scale, Ordering::Release);
        #[cfg(all(windows, not(test)))]
        if previous != side || previous_mip_scale != mip_scale {
            crate::win32_loader::emit_log(
                simoder_core::LogLevel::Info,
                simoder_core::LogSourceType::Loader,
                "simoder.region",
                &format!(
                    "control-map-rt: side={side}px density={} m/px reference={reference}m \
                     mip_scale={mip_scale} (largest declared custom city, default 2048 m)",
                    control_map_meters_per_pixel()
                ),
            );
        }
        #[cfg(not(all(windows, not(test))))]
        let _ = (previous, previous_mip_scale);
        if previous_mip_scale != mip_scale {
            log_control_mip_scale(reference, mip_scale);
        }
    }

    /// Provision the declared region's own environment group as an accepted second id.
    ///
    /// A declared custom region's saved state is stamped with the template's **region**
    /// environment group (measured `0x6BEC5DFF` for the OpenSCP HalfCoast package), not with the
    /// city environment the profile is registered under (`0xE11F2425`). Both states carry the same
    /// custom eco dimensions, so the instance gate must accept either id. The alias is validated
    /// fail-closed: it must be non-zero, differ from the primary id, and have no profile of its own
    /// (a real profile under that id keeps ownership). Returns `false` when the alias is not
    /// accepted, with `reason` describing the concrete rejection for the loader log.
    ///
    /// # Errors
    ///
    /// Returns the rejection text when `environment_id` is not owned by `owner`, the alias is
    /// zero or equal to the primary id, or another profile already owns the alias.
    pub fn provision_environment_alias(
        &self,
        owner: &str,
        environment_id: u64,
        region_environment: u64,
    ) -> Result<(), String> {
        if region_environment == 0 {
            return Err("region environment alias is zero".to_string());
        }
        if region_environment == environment_id {
            return Ok(());
        }
        let mut state = self.state.lock();
        let Some(entry) = state.profiles.get(&environment_id) else {
            return Err(format!(
                "region environment {environment_id} (0x{environment_id:08X}) has no registered profile"
            ));
        };
        if entry.owner != owner {
            return Err(environment_already_owned(environment_id, &entry.owner));
        }
        if let Some(other) = state.profiles.get(&region_environment) {
            return Err(format!(
                "region environment {region_environment} (0x{region_environment:08X}) already has \
                 a profile owned by '{}'; the declared region group cannot also alias city \
                 environment {environment_id}",
                other.owner
            ));
        }
        if let Some(entry) = state.profiles.get_mut(&environment_id) {
            entry.region_environment = Some(region_environment);
        }
        self.refresh_active(&mut state);
        Ok(())
    }

    /// Register or replace the [`CityDimensionProfile`] for `environment_id` under `owner`.
    ///
    /// The registry is a dynamic map with no fixed per-owner or global profile count cap; this
    /// rejects cross-owner overwrites and fails only on actual allocation exhaustion.
    pub fn register_profile(
        &self,
        owner: &str,
        environment_id: u64,
        profile: CityDimensionProfile,
    ) -> Result<(), String> {
        self.register_profile_with_context(owner, environment_id, profile, false, None)
    }

    /// Register or replace a **declared region city** profile under `owner`.
    ///
    /// The region declaration path ([`super::region_apply::apply_region`]) uses this entry point:
    /// every city a region declares is a custom city, including the Schema 4 `2 km` class whose
    /// derived dimensions equal the retail `2048 m` profile. The entry is therefore marked
    /// *declared custom* so the instance gate accepts its environment and overrides the authored
    /// state metadata with the profile-derived values (`city-scope custom=true … side=2048`), even
    /// though the dimensions themselves are retail. Plain profile registrations
    /// ([`Self::register_profile`]) keep the dimension-based rule, so a deliberately declared
    /// [`CityDimensionProfile::vanilla`] selection stays non-custom.
    pub fn register_declared_city_profile(
        &self,
        owner: &str,
        environment_id: u64,
        profile: CityDimensionProfile,
    ) -> Result<(), String> {
        self.register_profile_with_context(owner, environment_id, profile, true, None)
    }

    /// Register or replace a **declared region city** profile under `owner` together with its
    /// [`DeclaredCityIdentity`] metadata for hybrid live hot-reload structural diffing.
    pub fn register_declared_city_profile_with_identity(
        &self,
        owner: &str,
        environment_id: u64,
        profile: CityDimensionProfile,
        identity: DeclaredCityIdentity,
    ) -> Result<(), String> {
        self.register_profile_with_context(owner, environment_id, profile, true, Some(identity))
    }

    /// Attach or update the Schema 4 authored raster class `(rasterWidth, rasterHeight)` on an
    /// already-registered declared city profile owned by `owner`.
    pub fn set_declared_city_raster_class(
        &self,
        owner: &str,
        environment_id: u64,
        raster_class: (u32, u32),
    ) {
        let mut state = self.state.lock();
        if let Some(entry) = state.profiles.get_mut(&environment_id)
            && entry.owner == owner
        {
            entry
                .identity
                .get_or_insert_with(DeclaredCityIdentity::default)
                .raster_class = Some(raster_class);
        }
    }

    /// Record the loader runtime-state directory used by the latest region-declaration pass so
    /// Schema 4 live hot-reloads can read persisted `allocation-state.toon` pins.
    pub fn record_runtime_state_dir(&self, runtime_state_dir: &Path) {
        self.state.lock().runtime_state_dir = Some(runtime_state_dir.to_path_buf());
    }

    /// Return the last recorded loader runtime-state directory, if any.
    pub fn runtime_state_dir(&self) -> Option<PathBuf> {
        self.state.lock().runtime_state_dir.clone()
    }

    /// Shared registration body: `declared_custom` marks a declared region city (see
    /// [`Self::register_declared_city_profile`]).
    fn register_profile_with_context(
        &self,
        owner: &str,
        environment_id: u64,
        profile: CityDimensionProfile,
        declared_custom: bool,
        identity: Option<DeclaredCityIdentity>,
    ) -> Result<(), String> {
        // Resolve the side-based default variant before storing: explicit declarations
        // (`source=config`) pass through unchanged; a default profile applies the renderer preset
        // override (e.g., `Low` -> `Minimal`) when armed, or materializes its side-based default.
        let profile = if profile.layer_variant_source() == simoder_formats::LayerVariantSource::Default
            && let Some(override_variant) = layer_variant_override()
        {
            profile.with_layer_variant(override_variant)
        } else {
            profile
                .resolve_layer_variant()
                .map_err(|error| format!("invalid layer-variant side: {error}"))?
        };
        let mut state = self.state.lock();
        if let Some(existing) = state.profiles.get(&environment_id)
            && existing.owner != owner
        {
            return Err(environment_already_owned(environment_id, &existing.owner));
        }

        state.profiles.insert(
            environment_id,
            RegisteredProfile {
                owner: owner.to_string(),
                profile,
                region_environment: None,
                declared_custom,
                identity,
            },
        );
        self.refresh_active(&mut state);
        Ok(())
    }

    /// Validate and replace all profiles owned by `owner` under an already-held [`RegistryState`]
    /// lock, merging declared region profiles (`declared_custom = true`) with any distinct
    /// scripted profiles (`declared_custom = false`).
    fn apply_owner_profiles_locked(
        state: &mut RegistryState,
        owner: &str,
        declared_profiles: &[DeclaredRegionProfile],
        scripted_profiles: &[(u64, CityDimensionProfile)],
    ) -> Result<usize, String> {
        let mut resolved_declared: BTreeMap<u64, DeclaredRegionProfile> = BTreeMap::new();
        for entry in declared_profiles {
            let profile = entry
                .profile
                .resolve_layer_variant()
                .map_err(|error| format!("invalid layer-variant side: {error}"))?;
            resolved_declared.insert(
                entry.environment_id,
                DeclaredRegionProfile {
                    environment_id: entry.environment_id,
                    profile,
                    region_environment: entry.region_environment,
                    identity: entry.identity.clone(),
                },
            );
        }

        let mut resolved_scripted: BTreeMap<u64, CityDimensionProfile> = BTreeMap::new();
        for &(environment_id, profile) in scripted_profiles {
            if resolved_declared.contains_key(&environment_id) {
                continue;
            }
            let profile = profile
                .resolve_layer_variant()
                .map_err(|error| format!("invalid layer-variant side: {error}"))?;
            resolved_scripted.insert(environment_id, profile);
        }

        for &environment_id in resolved_declared.keys().chain(resolved_scripted.keys()) {
            if let Some(existing) = state.profiles.get(&environment_id)
                && existing.owner != owner
            {
                return Err(environment_already_owned(environment_id, &existing.owner));
            }
        }

        let retained_aliases: BTreeMap<u64, Option<u64>> = state
            .profiles
            .iter()
            .filter(|(_, entry)| entry.owner == owner)
            .map(|(&environment_id, entry)| (environment_id, entry.region_environment))
            .collect();
        state.profiles.retain(|_, entry| entry.owner != owner);

        let total = resolved_declared.len() + resolved_scripted.len();
        for (environment_id, declared) in resolved_declared {
            state.profiles.insert(
                environment_id,
                RegisteredProfile {
                    owner: owner.to_string(),
                    profile: declared.profile,
                    // Trust the validated declaration's alias directly (legacy reloads already
                    // preserve existing aliases; Schema 4 computes `Some`/`None` authoritatively
                    // so a dropped alias is cleared instead of resurrected).
                    region_environment: declared.region_environment,
                    declared_custom: true,
                    identity: Some(declared.identity),
                },
            );
        }
        for (environment_id, profile) in resolved_scripted {
            state.profiles.insert(
                environment_id,
                RegisteredProfile {
                    owner: owner.to_string(),
                    profile,
                    region_environment: retained_aliases.get(&environment_id).copied().flatten(),
                    declared_custom: false,
                    identity: None,
                },
            );
        }
        Ok(total)
    }

    /// Atomically replace the complete profile set owned by `owner`.
    ///
    /// Validates the post-replacement set under a single lock before any mutation: duplicate
    /// `environment_id` entries collapse to the last value (matching [`Self::register_profile`]
    /// update semantics), and no entry may collide with another owner. The registry is a dynamic
    /// map with no fixed per-owner or global count cap.
    ///
    /// On success the profiles a hot-reloaded generation no longer registers are pruned, so an
    /// obsolete `environment_id` can never stay registered forever, and the active scalars are
    /// re-derived: a replaced active profile re-applies its new dimensions and a pruned active
    /// profile restores the vanilla `2048 m` fast-path.
    ///
    /// # Errors
    ///
    /// Returns the validation error without mutating any state, so a caller that commits other
    /// authoring effects afterwards can still fail atomically.
    pub fn replace_owner_profiles(
        &self,
        owner: &str,
        entries: &[(u64, CityDimensionProfile)],
    ) -> Result<(), String> {
        let mut state = self.state.lock();
        Self::apply_owner_profiles_locked(&mut state, owner, &[], entries)?;
        self.refresh_active(&mut state);
        Ok(())
    }

    /// Inspect the currently active loaded city owned by `owner`, if any.
    ///
    /// Returns `None` when no city is active (`active_env == None`) or when the currently active
    /// city belongs to a different owner.
    pub fn active_city_for_owner(&self, owner: &str) -> Option<LiveActiveCityProfile> {
        let state = self.state.lock();
        Self::active_city_for_owner_locked(&state, owner)
    }

    /// Inspect the currently active **declared** region city (`declared_custom == true`) owned by
    /// `owner`, if any.
    ///
    /// Used when a mod no longer ships a region declaration (`region.toon` / `schemaVersion = 4`
    /// removed) so an active declared city is never silently pruned back to vanilla `2048 m`.
    pub fn active_declared_city_for_owner(&self, owner: &str) -> Option<LiveActiveCityProfile> {
        let state = self.state.lock();
        Self::active_declared_city_for_owner_locked(&state, owner)
    }

    /// Lock-held helper implementing [`Self::active_city_for_owner`].
    fn active_city_for_owner_locked(
        state: &RegistryState,
        owner: &str,
    ) -> Option<LiveActiveCityProfile> {
        let active_env = state.active_env?;
        let entry = state.profiles.get(&active_env)?;
        if entry.owner != owner {
            return None;
        }
        Some(LiveActiveCityProfile {
            environment_id: active_env,
            profile: entry.profile,
            region_environment: entry.region_environment,
            identity: entry.identity.clone(),
        })
    }

    /// Lock-held helper implementing [`Self::active_declared_city_for_owner`].
    fn active_declared_city_for_owner_locked(
        state: &RegistryState,
        owner: &str,
    ) -> Option<LiveActiveCityProfile> {
        let active_env = state.active_env?;
        let entry = state.profiles.get(&active_env)?;
        if entry.owner != owner || !entry.declared_custom {
            return None;
        }
        Some(LiveActiveCityProfile {
            environment_id: active_env,
            profile: entry.profile,
            region_environment: entry.region_environment,
            identity: entry.identity.clone(),
        })
    }

    /// Snapshot declared `"{region_id}/{city_id}" -> environment_id` pins currently registered for
    /// `owner`, plus all `environment_id`s occupied by foreign owners.
    ///
    /// Used by Schema 4 live hot-reload to preserve existing city environment allocations and
    /// prevent cross-owner collisions when allocating newly added cities.
    pub fn schema4_reload_environment_pins(
        &self,
        owner: &str,
    ) -> (BTreeMap<String, u32>, Vec<u32>) {
        let state = self.state.lock();
        let mut owner_pins = BTreeMap::new();
        let mut foreign_envs = Vec::new();
        for (&env_id, entry) in &state.profiles {
            let Ok(env_u32) = u32::try_from(env_id) else {
                continue;
            };
            if entry.owner == owner {
                if let Some(identity) = &entry.identity
                    && !identity.region_id.is_empty()
                    && !identity.city_id.is_empty()
                {
                    owner_pins.insert(
                        format!("{}/{}", identity.region_id, identity.city_id),
                        env_u32,
                    );
                }
            } else {
                foreign_envs.push(env_u32);
            }
        }
        (owner_pins, foreign_envs)
    }

    /// Return the owner of `environment_id` when a *different* owner already registered it.
    pub fn foreign_environment_owner(&self, owner: &str, environment_id: u64) -> Option<String> {
        let state = self.state.lock();
        state
            .profiles
            .get(&environment_id)
            .filter(|entry| entry.owner != owner)
            .map(|entry| entry.owner.clone())
    }

    /// Return the currently registered region alias for `(owner, environment_id)`, if any.
    pub fn owner_environment_alias(&self, owner: &str, environment_id: u64) -> Option<u64> {
        let state = self.state.lock();
        state
            .profiles
            .get(&environment_id)
            .filter(|entry| entry.owner == owner)
            .and_then(|entry| entry.region_environment)
    }

    /// Atomically commit one reload draft's [`RegionDraftAction`] plus scripted `entries`.
    ///
    /// - [`RegionDraftAction::ScriptedOnly`]: if `owner` currently owns an active **declared**
    ///   city (e.g. `region.toon` or `schemaVersion = 4` was removed while the city is loaded),
    ///   preserves the live city untouched and stages `ActiveCityRemoved` as `pending_next_load`
    ///   instead of silently degrading scalars to vanilla `2048 m`; otherwise exact-replaces
    ///   `owner`'s scripted profiles and clears any stale pending/reload status.
    /// - [`RegionDraftAction::ApplyDeclaredLive`] and [`RegionDraftAction::StagePendingNextLoad`]:
    ///   symmetrically re-verify `active_city_for_owner_locked` under the single registry lock so
    ///   concurrent city load, unload, or switch (`A -> B`) between evaluation and publication
    ///   always produces an exact, race-free decision (`AppliedLive`, `AppliedLiveSessionSafe`, or
    ///   `PendingNextLoad` for the *currently* active city).
    ///
    /// Returns `Ok(Some(pending))` when the reload was staged as `pending_next_load` (so the
    /// caller can emit the structured [`super::REGION_RELOAD_PENDING_NEXT_LOAD`] notice after the
    /// full publish transaction succeeds), or `Ok(None)` when applied live.
    ///
    /// # Errors
    ///
    /// Returns a validation or cross-owner collision error without mutating registry state.
    pub fn commit_region_reload(
        &self,
        owner: &str,
        generation: u64,
        action: RegionDraftAction,
        scripted_entries: &[(u64, CityDimensionProfile)],
    ) -> Result<Option<PendingRegionReload>, String> {
        let mut state = self.state.lock();
        match action {
            RegionDraftAction::ScriptedOnly => {
                if let Some(active) = Self::active_declared_city_for_owner_locked(&state, owner) {
                    let declaration = if active
                        .identity
                        .as_ref()
                        .and_then(|identity| identity.raster_class)
                        .is_some()
                    {
                        RegionDeclarationKind::Schema4Manifest
                    } else {
                        RegionDeclarationKind::LegacyRegionToon
                    };
                    return self.stage_pending_reload_locked(
                        &mut state,
                        PendingRegionReload::new(
                            owner,
                            generation,
                            declaration,
                            active.to_snapshot(),
                            vec![StructuralChangeField::ActiveCityRemoved],
                            Vec::new(),
                            scripted_entries.to_vec(),
                        ),
                    );
                }
                Self::apply_owner_profiles_locked(&mut state, owner, &[], scripted_entries)?;
                state.pending_reloads.remove(owner);
                state.reload_statuses.remove(owner);
                self.refresh_active(&mut state);
                Ok(None)
            }
            RegionDraftAction::ApplyDeclaredLive {
                declaration,
                declared_profiles,
                preserved_active_city: _,
            } => self.commit_declared_profiles_locked(
                &mut state,
                owner,
                generation,
                declaration,
                declared_profiles,
                scripted_entries,
            ),
            RegionDraftAction::StagePendingNextLoad(pending) => self
                .commit_declared_profiles_locked(
                    &mut state,
                    owner,
                    generation,
                    pending.declaration,
                    pending.declared_profiles,
                    scripted_entries,
                ),
        }
    }

    /// Unified lock-held commit path for both [`RegionDraftAction::ApplyDeclaredLive`] and
    /// [`RegionDraftAction::StagePendingNextLoad`].
    ///
    /// Always re-reads `active_city_for_owner_locked` under the mutex so concurrent city loads,
    /// unloads, or `A -> B` switches between evaluation and commit are handled symmetrically.
    fn commit_declared_profiles_locked(
        &self,
        state: &mut RegistryState,
        owner: &str,
        generation: u64,
        declaration: RegionDeclarationKind,
        declared_profiles: Vec<DeclaredRegionProfile>,
        scripted_entries: &[(u64, CityDimensionProfile)],
    ) -> Result<Option<PendingRegionReload>, String> {
        let live_active = Self::active_city_for_owner_locked(state, owner);
        if let Some(active) = &live_active {
            let changed_fields = diff_active_city_structural_changes(active, &declared_profiles);
            if !changed_fields.is_empty() {
                return self.stage_pending_reload_locked(
                    state,
                    PendingRegionReload::new(
                        owner,
                        generation,
                        declaration,
                        active.to_snapshot(),
                        changed_fields,
                        declared_profiles,
                        scripted_entries.to_vec(),
                    ),
                );
            }
        }

        let profile_count = Self::apply_owner_profiles_locked(
            state,
            owner,
            &declared_profiles,
            scripted_entries,
        )?;
        state.pending_reloads.remove(owner);
        let status = match live_active {
            Some(active) => RegionReloadStatus::AppliedLiveSessionSafe {
                generation,
                preserved_environment_id: active.environment_id,
                profile_count,
            },
            None => RegionReloadStatus::AppliedLive {
                generation,
                profile_count,
            },
        };
        state.reload_statuses.insert(owner.to_owned(), status);
        self.refresh_active(state);
        Ok(None)
    }

    /// Validate cross-owner uniqueness and stage one [`PendingRegionReload`] under the mutex
    /// without mutating live profiles or active city scalars.
    fn stage_pending_reload_locked(
        &self,
        state: &mut RegistryState,
        pending: PendingRegionReload,
    ) -> Result<Option<PendingRegionReload>, String> {
        Self::validate_no_foreign_collision_locked(
            state,
            &pending.mod_id,
            &pending.declared_profiles,
            &pending.scripted_profiles,
        )?;
        let owner = pending.mod_id.clone();
        state.pending_reloads.insert(owner.clone(), pending.clone());
        state.reload_statuses.insert(
            owner,
            RegionReloadStatus::PendingNextLoad(pending.clone()),
        );
        Ok(Some(pending))
    }

    /// Validate that none of the staged declared or scripted environments collide with another
    /// owner's live profiles.
    fn validate_no_foreign_collision_locked(
        state: &RegistryState,
        owner: &str,
        declared_profiles: &[DeclaredRegionProfile],
        scripted_profiles: &[(u64, CityDimensionProfile)],
    ) -> Result<(), String> {
        for entry in declared_profiles {
            if let Some(existing) = state.profiles.get(&entry.environment_id)
                && existing.owner != owner
            {
                return Err(environment_already_owned(
                    entry.environment_id,
                    &existing.owner,
                ));
            }
        }
        for &(environment_id, _) in scripted_profiles {
            if let Some(existing) = state.profiles.get(&environment_id)
                && existing.owner != owner
            {
                return Err(environment_already_owned(environment_id, &existing.owner));
            }
        }
        Ok(())
    }

    /// Return the staged `pending_next_load` reload for `owner`, if one is waiting.
    pub fn pending_reload(&self, owner: &str) -> Option<PendingRegionReload> {
        self.state.lock().pending_reloads.get(owner).cloned()
    }

    /// Return every currently staged `pending_next_load` reload across all owners, ordered by mod
    /// id.
    pub fn pending_reloads(&self) -> Vec<PendingRegionReload> {
        self.state.lock().pending_reloads.values().cloned().collect()
    }

    /// Return the typed status of the most recent region-mod hot-reload for `owner`, if any.
    pub fn region_reload_status(&self, owner: &str) -> Option<RegionReloadStatus> {
        self.state.lock().reload_statuses.get(owner).cloned()
    }

    /// Clear any staged `pending_next_load` entry for `owner` (used after a full declaration pass
    /// freshly applied `owner`), keeping `reload_statuses` strictly consistent with
    /// `pending_reloads`.
    pub(crate) fn clear_pending_reload(&self, owner: &str) {
        let mut state = self.state.lock();
        state.pending_reloads.remove(owner);
        Self::clear_pending_status_locked(&mut state, owner);
    }

    /// Remove a stale [`RegionReloadStatus::PendingNextLoad`] entry for `owner` so
    /// `reload_statuses` can never report a pending reload absent from `pending_reloads`.
    fn clear_pending_status_locked(state: &mut RegistryState, owner: &str) {
        if matches!(
            state.reload_statuses.get(owner),
            Some(RegionReloadStatus::PendingNextLoad(_))
        ) {
            state.reload_statuses.remove(owner);
        }
    }

    /// Promote all staged `pending_next_load` reloads whose protected active city is no longer
    /// active, returning the promoted owner mod ids.
    pub fn apply_pending_reloads(&self) -> Vec<String> {
        let mut state = self.state.lock();
        let promoted = self.promote_pending_reloads_locked(&mut state, None, true);
        drop(state);
        log_promoted_region_reloads(&promoted);
        promoted
    }

    /// Promote eligible staged `pending_next_load` reloads right before activating
    /// `target_environment`.
    ///
    /// - When `force_all` is `true` (e.g. a fresh [`CityScopeSource::LoadDispatch`]), every staged
    ///   reload promotes before the new city activates.
    /// - When no city is currently active (`active_env == None`), every staged reload promotes.
    /// - When transitioning from an active city to a *different* `target_environment`, staged
    ///   reloads whose protected active city is not `target_environment` promote.
    /// - When re-confirming the *same* already-active city (`active_env == Some(target)` with
    ///   `!force_all`), the active city's staged reload stays deferred so an in-session
    ///   observation tick never mutates the live city.
    pub(crate) fn promote_pending_reloads_before_activation(
        &self,
        target_environment: u64,
        force_all: bool,
    ) -> Vec<String> {
        let mut state = self.state.lock();
        let promoted =
            self.promote_pending_reloads_locked(&mut state, Some(target_environment), force_all);
        drop(state);
        log_promoted_region_reloads(&promoted);
        promoted
    }

    /// Lock-held promotion of eligible `pending_reloads`.
    fn promote_pending_reloads_locked(
        &self,
        state: &mut RegistryState,
        target_environment: Option<u64>,
        force_all: bool,
    ) -> Vec<String> {
        if state.pending_reloads.is_empty() {
            return Vec::new();
        }
        let eligible_owners: Vec<String> = state
            .pending_reloads
            .iter()
            .filter(|(_, pending)| {
                if force_all || state.active_env.is_none() {
                    return true;
                }
                match (state.active_env, target_environment) {
                    (Some(active), Some(target)) if active != target => {
                        pending.active_city.environment_id != target
                    }
                    _ => false,
                }
            })
            .map(|(owner, _)| owner.clone())
            .collect();

        if eligible_owners.is_empty() {
            return Vec::new();
        }

        let mut promoted = Vec::new();
        for owner in eligible_owners {
            let Some(pending) = state.pending_reloads.remove(&owner) else {
                continue;
            };
            match Self::apply_owner_profiles_locked(
                state,
                &owner,
                &pending.declared_profiles,
                &pending.scripted_profiles,
            ) {
                Ok(profile_count) => {
                    state.reload_statuses.insert(
                        owner.clone(),
                        RegionReloadStatus::PromotedOnNextLoad {
                            generation: pending.generation,
                            profile_count,
                        },
                    );
                    promoted.push(owner);
                }
                Err(error) => {
                    Self::clear_pending_status_locked(state, &owner);
                    log_pending_reload_promotion_failed(&owner, &error);
                }
            }
        }
        if !promoted.is_empty() {
            self.refresh_active(state);
        }
        promoted
    }

    /// Return every `(environment_id, profile)` owned by `owner` for read-only introspection.
    ///
    /// The reload transaction uses [`Self::snapshot_owner`] instead, because restoring the
    /// profiles alone would not restore the selected `environment_id`.
    pub fn owner_profiles(&self, owner: &str) -> Vec<(u64, CityDimensionProfile)> {
        self.state
            .lock()
            .profiles
            .iter()
            .filter(|(_, entry)| entry.owner == owner)
            .map(|(&environment_id, entry)| (environment_id, entry.profile))
            .collect()
    }

    /// Capture the complete reversible state a failed publication must restore.
    ///
    /// The snapshot carries the owner's profiles (including `declared_custom` and declaration
    /// identity), any staged `pending_next_load` reload, the reload status, **and** the
    /// registry's selected `environment_id`, so a rolled-back reload leaves zero side effects.
    pub fn snapshot_owner(&self, owner: &str) -> OwnerProfileSnapshot {
        let state = self.state.lock();
        OwnerProfileSnapshot {
            profiles: state
                .profiles
                .iter()
                .filter(|(_, entry)| entry.owner == owner)
                .map(|(&environment_id, entry)| SnapshotProfileEntry {
                    environment_id,
                    profile: entry.profile,
                    region_environment: entry.region_environment,
                    declared_custom: entry.declared_custom,
                    identity: entry.identity.clone(),
                })
                .collect(),
            active_env: state.active_env,
            pending_reload: state.pending_reloads.get(owner).cloned(),
            reload_status: state.reload_statuses.get(owner).cloned(),
        }
    }

    /// Restore a [`Self::snapshot_owner`] snapshot after a failed publication.
    ///
    /// Capacity is not re-validated: restoring a previously accepted set can only return the
    /// registry to a size it already held, and the caller holds no partially applied entries
    /// for `owner` at this point.
    ///
    /// The snapshot selection is reinstated only when the aborted commit left no selection: a
    /// concurrent activation of another owner's environment must not be overwritten. A concurrent
    /// [`Self::clear_active_environment`] in the same window would be undone; the host lane
    /// serializes reload publication against activation and clearing, so this is not reachable
    /// through the exposed API today.
    pub(crate) fn restore_owner(&self, owner: &str, snapshot: &OwnerProfileSnapshot) {
        let mut state = self.state.lock();
        state.profiles.retain(|_, entry| entry.owner != owner);
        for entry in &snapshot.profiles {
            state.profiles.insert(
                entry.environment_id,
                RegisteredProfile {
                    owner: owner.to_string(),
                    profile: entry.profile,
                    region_environment: entry.region_environment,
                    declared_custom: entry.declared_custom,
                    identity: entry.identity.clone(),
                },
            );
        }
        match &snapshot.pending_reload {
            Some(pending) => {
                state
                    .pending_reloads
                    .insert(owner.to_owned(), pending.clone());
            }
            None => {
                state.pending_reloads.remove(owner);
            }
        }
        match &snapshot.reload_status {
            Some(status) => {
                state
                    .reload_statuses
                    .insert(owner.to_owned(), status.clone());
            }
            None => {
                state.reload_statuses.remove(owner);
            }
        }
        if state.active_env.is_none()
            && let Some(previous) = snapshot.active_env
            && state.profiles.contains_key(&previous)
        {
            state.active_env = Some(previous);
        }
        self.refresh_active(&mut state);
    }

    /// Remove `environment_id` if owned by `owner`; clears active state if it was active.
    pub fn unregister_profile(&self, owner: &str, environment_id: u64) -> bool {
        let mut state = self.state.lock();
        if state
            .profiles
            .get(&environment_id)
            .is_none_or(|entry| entry.owner != owner)
        {
            return false;
        }
        state.profiles.remove(&environment_id);
        self.refresh_active(&mut state);
        true
    }

    /// Remove all profiles and staged pending reloads owned by `owner` (called on mod
    /// revocation/unload).
    pub fn unregister_owner_profiles(&self, owner: &str) -> usize {
        let mut state = self.state.lock();
        let before = state.profiles.len();
        state.profiles.retain(|_, entry| entry.owner != owner);
        state.pending_reloads.remove(owner);
        state.reload_statuses.remove(owner);
        self.refresh_active(&mut state);
        before - state.profiles.len()
    }

    /// Activate `environment_id` if registered, returning its [`CityDimensionProfile`].
    pub fn activate_environment(&self, environment_id: u64) -> Option<CityDimensionProfile> {
        let mut state = self.state.lock();
        let profile = state.profiles.get(&environment_id)?.profile;
        state.active_env = Some(environment_id);
        self.refresh_active(&mut state);
        Some(profile)
    }

    /// Deactivate the current custom environment, restore the vanilla `2048 m` fast-path, and
    /// promote any staged `pending_next_load` region reloads now that no city is active.
    pub fn clear_active_environment(&self) {
        let mut state = self.state.lock();
        state.active_env = None;
        self.refresh_active(&mut state);
        let promoted = self.promote_pending_reloads_locked(&mut state, None, true);
        drop(state);
        log_promoted_region_reloads(&promoted);
    }

    /// Return the currently active [`CityDimensionProfile`], or `None` for vanilla `2048 m`.
    ///
    /// A declared `2 km` custom city is returned too: its dimensions equal retail, but it is an
    /// active custom city scope (see [`Self::is_custom_active`]).
    pub fn active_profile(&self) -> Option<CityDimensionProfile> {
        if !self.is_custom_active() {
            return None;
        }
        let state = self.state.lock();
        let id = state.active_env?;
        state.profiles.get(&id).map(|e| e.profile)
    }

    /// Data-raster table of the active custom profile, or `None` on the vanilla fast path.
    ///
    /// This is the "resolved" half of the data-raster policy: once a
    /// custom environment is active, the loader can log and validate authored raster sizes from
    /// this table instead of assuming a fixed retail layout. Vanilla returns `None` because retail
    /// package bytes are not resized or validated by this policy.
    pub fn active_raster_resolutions(&self) -> Option<RasterResolutions> {
        self.active_profile()
            .map(|profile| profile.raster_resolutions())
    }

    /// Look up any registered profile by `environment_id`.
    pub fn get_profile(&self, environment_id: u64) -> Option<CityDimensionProfile> {
        self.state
            .lock()
            .profiles
            .get(&environment_id)
            .map(|e| e.profile)
    }

    /// Resolve the registered non-vanilla profile(s) without requiring an active environment.
    ///
    /// Region declarations register their profile(s) at mount (before the game arms
    /// `activateRegionEnvironment`), so a cold shader compile can see the declared custom
    /// profile while [`Self::active_profile`] and the city scope are still `None`. Vanilla
    /// profiles are ignored; zero/many custom profiles fail closed.
    pub fn declared_custom_profile(&self) -> DeclaredCustomProfile {
        let state = self.state.lock();
        let mut custom = state
            .profiles
            .values()
            .map(|entry| entry.profile)
            .filter(|profile| !profile.is_vanilla());
        let Some(first) = custom.next() else {
            return DeclaredCustomProfile::None;
        };
        if custom.next().is_some() {
            DeclaredCustomProfile::Ambiguous
        } else {
            DeclaredCustomProfile::Single(first)
        }
    }

    /// Resolve the control-map render-target side the cold/runtime
    /// `copyControlMapToHeightMap` selector should serve, or the bounded skip reason keeping the
    /// game's original bytecode.
    ///
    /// The neutral 4-tap body is parameterised by the control-map RT side (see
    /// [`copy_control_map_control_side_for_runtime`](super::shader_ps30::copy_control_map_control_side_for_runtime)),
    /// and the render-target family is created once per session at the side published through
    /// [`Self::pre_publish_declared_control_map_rt_side`] / [`Self::refresh_control_map_rt_side`]
    /// ([`ActiveRegionScalars::control_map_rt_side`]). That published side is the **largest**
    /// declared custom city side and never shrinks, so one registered profile's own side can be
    /// smaller than the RT a multi-profile session actually samples (for example `4 km + 8 km`
    /// publishes and creates `4096`). The selector therefore resolves the published side, not a
    /// profile; the profile predicates only decide whether the city is custom.
    ///
    /// Order of precedence:
    /// 1. A **published** city scope always decides: a custom scope → the published side; a
    ///    published non-custom (vanilla) city → `Err("vanilla")` even when a custom mod is
    ///    declared, so a vanilla city never gets the custom 4-tap body.
    /// 2. Otherwise the armed active profile (region state/`activateRegionEnvironment`) → the
    ///    published side (a declared `2 km` custom profile publishes `1024`, which the selector
    ///    maps to its existing `vanilla` skip).
    /// 3. Otherwise any declared/registered non-vanilla profile(s) (after mount) → the published
    ///    side when it is a custom side (`> 1024`); several with no published custom side fail
    ///    closed with `Err("ambiguous")` (unreachable while `refresh_active` publishes the
    ///    largest custom side), one with no published custom side is `Err("no-profile")`.
    /// 4. Otherwise the cold-compile declaration pre-scan (zero profiles registered, before
    ///    mount): the published side when [`Self::declared_control_map_rt_side_resolved`] and it
    ///    is a custom side (`> 1024`); an unresolved pre-scan or a vanilla-only session keeps
    ///    `Err("no-profile")`, so the game's original bytecode runs until a side is published.
    pub fn copy_control_runtime_control_side(&self) -> Result<u32, &'static str> {
        let published = self.scalars.control_map_rt_side.load(Ordering::Acquire);
        if self.city_scope().is_some() {
            return if self.active_city_scope_profile().is_some() {
                Ok(published)
            } else {
                Err("vanilla")
            };
        }
        if self.active_profile().is_some() {
            return Ok(published);
        }
        match self.declared_custom_profile() {
            DeclaredCustomProfile::Single(_) => {
                if published > 1024 {
                    Ok(published)
                } else {
                    Err("no-profile")
                }
            }
            DeclaredCustomProfile::Ambiguous => {
                if published > 1024 {
                    Ok(published)
                } else {
                    Err("ambiguous")
                }
            }
            DeclaredCustomProfile::None => {
                if self.declared_control_map_rt_side_resolved() && published > 1024 {
                    Ok(published)
                } else {
                    Err("no-profile")
                }
            }
        }
    }
}

#[cfg(test)]
mod copy_control_profile_tests {
    use super::*;

    fn profile_8k() -> CityDimensionProfile {
        CityDimensionProfile::new(8192, 512, 1024, 512, 2048).expect("valid 8 km profile")
    }

    fn profile_4k() -> CityDimensionProfile {
        CityDimensionProfile::new(4096, 256, 512, 512, 2048).expect("valid 4 km profile")
    }

    fn resolved(profile: CityDimensionProfile) -> CityDimensionProfile {
        profile.resolve_layer_variant().expect("profile resolves")
    }

    fn register_pair(
        registry: &RegionEnvironmentRegistry,
        first: (u64, CityDimensionProfile),
        second: (u64, CityDimensionProfile),
    ) {
        registry
            .register_declared_city_profile("mod.a", first.0, first.1)
            .expect("first profile registers");
        registry
            .register_declared_city_profile("mod.b", second.0, second.1)
            .expect("second profile registers");
    }

    /// Cold `CreatePixelShaderCache` compile before mount: the declaration pre-scan has already
    /// published the session side, so the selector resolves it even with zero registered
    /// profiles; registration then keeps the same side.
    #[test]
    fn cold_compile_uses_published_pre_scan_side_before_profiles_or_arm() {
        let registry = RegionEnvironmentRegistry::new();
        assert_eq!(
            registry.copy_control_runtime_control_side(),
            Err("no-profile")
        );

        assert_eq!(
            registry
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            1
        );
        assert_eq!(
            registry.pre_publish_declared_control_map_rt_side(8192),
            4096
        );
        assert_eq!(
            registry
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            4
        );
        assert_eq!(
            registry.declared_custom_profile(),
            DeclaredCustomProfile::None
        );
        assert_eq!(
            registry.city_scope(),
            None,
            "cold compile has no city scope"
        );
        assert_eq!(
            registry.active_profile(),
            None,
            "cold compile has no active env"
        );
        assert_eq!(registry.copy_control_runtime_control_side(), Ok(4096));

        let profile = profile_8k();
        registry
            .register_profile("mod.schema4-superflat", 0x534D_0000, profile)
            .expect("declared profile registers");
        assert!(
            !registry.is_custom_active(),
            "declaration alone does not arm"
        );

        let expected = resolved(profile);
        assert_eq!(expected.layer_variant().as_str(), "balanced");
        assert_eq!(
            registry.declared_custom_profile(),
            DeclaredCustomProfile::Single(expected)
        );
        assert_eq!(expected.layer_resolutions().control_rt_side, 4096);
        assert_eq!(registry.copy_control_runtime_control_side(), Ok(4096));
    }

    /// An unresolved pre-scan and a vanilla-only session keep the original bytecode (`no-profile`);
    /// a declared 2 km custom profile publishes the vanilla side and maps to the existing `vanilla`
    /// skip once armed.
    #[test]
    fn unresolved_and_vanilla_only_stay_no_profile_and_2km_maps_to_vanilla() {
        let unresolved = RegionEnvironmentRegistry::new();
        assert_eq!(
            unresolved.copy_control_runtime_control_side(),
            Err("no-profile")
        );

        let vanilla = RegionEnvironmentRegistry::new();
        assert_eq!(vanilla.pre_publish_declared_control_map_rt_side(2048), 1024);
        assert_eq!(
            vanilla
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            1
        );
        assert_eq!(
            vanilla.copy_control_runtime_control_side(),
            Err("no-profile")
        );

        let vanilla_only = RegionEnvironmentRegistry::new();
        vanilla_only
            .register_profile("mod.vanilla", 0x534D_0000, CityDimensionProfile::vanilla())
            .expect("vanilla profile registers");
        assert_eq!(
            vanilla_only.declared_custom_profile(),
            DeclaredCustomProfile::None
        );
        assert_eq!(
            vanilla_only.copy_control_runtime_control_side(),
            Err("no-profile")
        );

        let declared_2km = RegionEnvironmentRegistry::new();
        declared_2km
            .register_declared_city_profile("mod.2km", 0x534D_0000, CityDimensionProfile::vanilla())
            .expect("2 km custom profile registers");
        assert_eq!(
            declared_2km.declared_custom_profile(),
            DeclaredCustomProfile::None
        );
        assert_eq!(
            declared_2km
                .active_scalars()
                .control_map_rt_side
                .load(Ordering::Acquire),
            1024
        );
        assert_eq!(
            declared_2km
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            1
        );
        assert_eq!(
            declared_2km.copy_control_runtime_control_side(),
            Err("no-profile")
        );
        declared_2km.activate_environment(0x534D_0000);
        assert_eq!(declared_2km.copy_control_runtime_control_side(), Ok(1024));
        assert_eq!(
            crate::region_engine::shader_ps30::copy_control_map_control_side_for_runtime(
                1024, true
            ),
            None,
            "a 2 km custom profile keeps the vanilla skip"
        );
    }

    /// The road-stamp mip factor follows the largest declared custom reference (pre-published before
    /// the first RT-manager loop), never shrinks back from a later smaller declaration, and a
    /// Vanilla-only/2 km session keeps factor `1` (retail mip chain).
    #[test]
    fn control_mip_scale_follows_the_declared_reference_and_vanilla_stays_retail() {
        let fresh = RegionEnvironmentRegistry::new();
        assert_eq!(
            fresh
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            1
        );
        assert_eq!(fresh.pre_publish_declared_control_map_rt_side(4096), 2048);
        assert_eq!(
            fresh
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            2
        );
        assert_eq!(fresh.pre_publish_declared_control_map_rt_side(8192), 4096);
        assert_eq!(
            fresh
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            4
        );
        // A later smaller declaration cannot shrink the boot reference.
        let _ = fresh.pre_publish_declared_control_map_rt_side(2048);
        assert_eq!(
            fresh
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            4
        );

        let mixed = RegionEnvironmentRegistry::new();
        mixed
            .register_profile("mod.4k", 0x4444_0000, profile_4k())
            .expect("4 km registers");
        mixed
            .register_profile("mod.8k", 0x8888_0000, profile_8k())
            .expect("8 km registers");
        assert_eq!(
            mixed
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            4
        );
        mixed.activate_environment(0x4444_0000);
        assert_eq!(
            mixed
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            4,
            "activating the smaller city keeps the largest declared reference"
        );

        let vanilla_only = RegionEnvironmentRegistry::new();
        vanilla_only
            .register_profile("mod.vanilla", 0x2048_0000, CityDimensionProfile::vanilla())
            .expect("vanilla registers");
        assert_eq!(
            vanilla_only
                .active_scalars()
                .control_mip_scale
                .load(Ordering::Acquire),
            1
        );
    }

    /// A published non-custom (vanilla) city scope keeps the original bytecode even when a custom
    /// mod is declared; a published custom scope or armed profile selects the published side.
    #[test]
    fn published_scope_and_armed_profile_select_the_published_side() {
        let registry = RegionEnvironmentRegistry::new();
        let profile = profile_8k();
        registry
            .register_profile("mod.schema4-superflat", 0x534D_0000, profile)
            .expect("declared profile registers");
        assert_eq!(registry.copy_control_runtime_control_side(), Ok(4096));

        registry.set_city_scope(Some(0x2222_3333), CityScopeSource::LoadDispatch);
        assert_eq!(
            registry.copy_control_runtime_control_side(),
            Err("vanilla"),
            "a published non-custom city scope must not receive the custom body"
        );

        registry.activate_environment(0x534D_0000);
        registry.set_city_scope(Some(0x534D_0000), CityScopeSource::LoadDispatch);
        assert_eq!(registry.copy_control_runtime_control_side(), Ok(4096));
        assert_eq!(
            crate::region_engine::shader_ps30::copy_control_map_control_side_for_runtime(
                4096, true
            ),
            Some(4096)
        );

        let armed = RegionEnvironmentRegistry::new();
        armed
            .register_profile("mod.schema4-superflat", 0x534D_0000, profile_8k())
            .expect("profile registers");
        armed.activate_environment(0x534D_0000);
        assert_eq!(armed.city_scope(), None);
        assert_eq!(armed.copy_control_runtime_control_side(), Ok(4096));
    }

    /// Several declared custom profiles resolve to the session's published RT side:
    /// `4 km + 8 km` publishes `4096` for both registration orders and for a custom scope on either
    /// city; `8 km + 8 km` -> `4096`; `4 km + 4 km` -> `2048`.
    #[test]
    fn multi_profile_sessions_use_the_session_published_side() {
        for (first, second, label) in [
            (
                (0xE11F_2425_u64, profile_4k()),
                (0x534D_0000_u64, profile_8k()),
                "4 km then 8 km",
            ),
            (
                (0xE11F_2425_u64, profile_8k()),
                (0x534D_0000_u64, profile_4k()),
                "8 km then 4 km",
            ),
        ] {
            let registry = RegionEnvironmentRegistry::new();
            registry.pre_publish_declared_control_map_rt_side(8192);
            register_pair(&registry, first, second);
            assert_eq!(
                registry.declared_custom_profile(),
                DeclaredCustomProfile::Ambiguous,
                "{label}"
            );
            assert_eq!(
                registry
                    .active_scalars()
                    .control_map_rt_side
                    .load(Ordering::Acquire),
                4096,
                "{label} session RT side"
            );
            assert_eq!(
                registry.copy_control_runtime_control_side(),
                Ok(4096),
                "{label}"
            );

            registry.activate_environment(first.0);
            registry.set_city_scope(Some(first.0 as u32), CityScopeSource::LoadDispatch);
            assert_eq!(
                registry.copy_control_runtime_control_side(),
                Ok(4096),
                "{label} custom scope keeps the session RT side"
            );
        }

        let both_8k = RegionEnvironmentRegistry::new();
        register_pair(
            &both_8k,
            (0xE11F_2425, profile_8k()),
            (0x534D_0000, profile_8k()),
        );
        assert_eq!(both_8k.copy_control_runtime_control_side(), Ok(4096));

        let both_4k = RegionEnvironmentRegistry::new();
        register_pair(
            &both_4k,
            (0xE11F_2425, profile_4k()),
            (0x534D_0000, profile_4k()),
        );
        assert_eq!(both_4k.copy_control_runtime_control_side(), Ok(2048));
        assert_eq!(
            crate::region_engine::shader_ps30::copy_control_map_control_side_for_runtime(
                2048, true
            ),
            Some(2048)
        );
    }

    /// Selector-level regression: a 4+8 km multi-profile session resolves the
    /// published 4096 control side, maps it to `Some(4096)`, and the selector path's validated
    /// 4096 neutral-4tap body exists (non-null cached pointer, canonical 572-byte instruction
    /// stream); Vanilla/2 km maps to no custom body.
    #[test]
    fn multi_profile_published_side_selects_validated_4096_body() {
        use crate::region_engine::shader_ps30::{
            copy_control_map_control_side_for_runtime, copy_control_map_float32_ps30_bytes,
            copy_control_map_instruction_bytes, validated_copy_control_map_ptr,
        };

        let registry = RegionEnvironmentRegistry::new();
        registry.pre_publish_declared_control_map_rt_side(8192);
        register_pair(
            &registry,
            (0xE11F_2425, profile_4k()),
            (0x534D_0000, profile_8k()),
        );
        let selected = registry
            .copy_control_runtime_control_side()
            .expect("multi-profile session resolves the published side");
        assert_eq!(selected, 4096);
        assert_eq!(
            copy_control_map_control_side_for_runtime(selected, true),
            Some(4096)
        );

        let pointer = validated_copy_control_map_ptr(4096).expect("4096 body validates");
        assert!(!pointer.is_null());
        let (body, _) = copy_control_map_float32_ps30_bytes(4096).expect("4096 body bytes");
        assert_eq!(&body[4..], &copy_control_map_instruction_bytes(4096)[..]);
        assert_eq!(copy_control_map_control_side_for_runtime(1024, true), None);
    }
}

#[cfg(test)]
mod shared_alias_site_state_tests {
    use super::*;

    const REGION_ALIAS: u32 = 0xD6DF_3270;
    const ENV_2KM: u32 = 0x534D_0000;
    const ENV_4KM: u32 = 0x534D_0001;
    const ENV_8KM: u32 = 0x534D_0002;

    fn registry_with_mixed_region(include_two_km: bool) -> RegionEnvironmentRegistry {
        let registry = RegionEnvironmentRegistry::new();
        if include_two_km {
            registry
                .register_declared_city_profile(
                    "mod.poznan",
                    u64::from(ENV_2KM),
                    CityDimensionProfile::vanilla(),
                )
                .expect("2 km profile registers");
        }
        registry
            .register_declared_city_profile(
                "mod.poznan",
                u64::from(ENV_4KM),
                CityDimensionProfile::new(4096, 256, 512, 512, 2048).expect("4 km profile"),
            )
            .expect("4 km profile registers");
        registry
            .register_declared_city_profile(
                "mod.poznan",
                u64::from(ENV_8KM),
                CityDimensionProfile::new(8192, 512, 1024, 512, 2048).expect("8 km profile"),
            )
            .expect("8 km profile registers");
        for environment in [ENV_2KM, ENV_4KM, ENV_8KM] {
            if registry.get_profile(u64::from(environment)).is_some() {
                registry
                    .provision_environment_alias(
                        "mod.poznan",
                        u64::from(environment),
                        u64::from(REGION_ALIAS),
                    )
                    .expect("region alias provisions");
            }
        }
        registry
    }

    /// A mixed-size region keeps the retail 128-side site-0 state so the 3D region view renders
    /// roads/ramps/rail. With the 8 km city active, the shared-alias read previews the 2 km
    /// profile for the site-0 read only; the next city environment restores the 8 km profile.
    #[test]
    fn eight_km_active_opens_a_128_side_mixed_region_through_the_two_km_profile() {
        let registry = registry_with_mixed_region(true);
        assert_eq!(
            registry.state_environment_alias_profile_count(REGION_ALIAS),
            3
        );
        assert_eq!(
            registry
                .activate_environment(u64::from(ENV_8KM))
                .map(|profile| profile.eco_side()),
            Some(512)
        );
        let layout = registry.prepare_shared_alias_site_state(
            REGION_ALIAS,
            Some(128),
            AliasStateSource::ActiveRegionState,
        );
        assert_eq!(layout, SharedAliasSiteLayout::ProvisionedProfile);
        assert_eq!(registry.active_environment_id(), Some(u64::from(ENV_2KM)));
        assert_eq!(
            registry.active_profile().map(|profile| profile.eco_side()),
            Some(128)
        );
        assert_eq!(
            registry
                .active_scalars()
                .alternate_environment_id
                .load(Ordering::Acquire),
            u64::from(REGION_ALIAS)
        );
        // The next accepted city environment restores the city profile and clears the preview.
        assert_eq!(
            registry
                .activate_environment(u64::from(ENV_8KM))
                .map(|profile| profile.eco_side()),
            Some(512)
        );
        assert_eq!(registry.active_environment_id(), Some(u64::from(ENV_8KM)));
    }

    /// Without a 2 km profile the region has no 128-side profile to open the retail region state
    /// through; the read keeps the fail-closed retail layout and does not disturb the active city.
    #[test]
    fn mixed_region_without_a_two_km_profile_stays_fail_closed() {
        let registry = registry_with_mixed_region(false);
        assert_eq!(
            registry.state_environment_alias_profile_count(REGION_ALIAS),
            2
        );
        assert_eq!(
            registry
                .activate_environment(u64::from(ENV_8KM))
                .map(|profile| profile.eco_side()),
            Some(512)
        );
        let layout = registry.prepare_shared_alias_site_state(
            REGION_ALIAS,
            Some(128),
            AliasStateSource::ActiveRegionState,
        );
        assert_eq!(layout, SharedAliasSiteLayout::Retail);
        assert_eq!(registry.active_environment_id(), Some(u64::from(ENV_8KM)));
        assert_eq!(
            registry.active_profile().map(|profile| profile.eco_side()),
            Some(512)
        );
    }
}

#[cfg(test)]
mod hybrid_reload_transaction_tests {
    use super::*;
    use crate::region_engine::reload_state::ActiveCitySnapshot;

    const OWNER: &str = "mod.hybrid";
    const ENV_A: u64 = 0x534D_0100;
    const ENV_B: u64 = 0x534D_0101;
    const ENV_NEW: u64 = 0x534D_0102;
    const ALIAS: u64 = 0x6BEC_5DFF;

    fn profile_8k() -> CityDimensionProfile {
        CityDimensionProfile::new(8192, 512, 1024, 1024, 4096)
            .unwrap()
            .resolve_layer_variant()
            .unwrap()
    }

    fn profile_4k() -> CityDimensionProfile {
        CityDimensionProfile::new(4096, 256, 512, 512, 2048)
            .unwrap()
            .resolve_layer_variant()
            .unwrap()
    }

    fn declared_entry(
        env: u64,
        profile: CityDimensionProfile,
        city_id: &str,
        alias: Option<u64>,
    ) -> DeclaredRegionProfile {
        DeclaredRegionProfile {
            environment_id: env,
            profile,
            region_environment: alias,
            identity: DeclaredCityIdentity {
                region_id: "testregion".into(),
                city_id: city_id.into(),
                raster_class: Some((1024, 1024)),
                declared_rasters: BTreeMap::new(),
            },
        }
    }

    /// AUD-69-001: `ScriptedOnly` must never prune an active declared city to vanilla 2048 m;
    /// when no declared city is active, `ScriptedOnly` clears stale pending/reload status.
    #[test]
    fn scripted_only_protects_active_declared_city_and_clears_stale_status_when_idle() {
        let registry = RegionEnvironmentRegistry::new();
        registry
            .register_declared_city_profile_with_identity(
                OWNER,
                ENV_A,
                profile_8k(),
                DeclaredCityIdentity {
                    region_id: "superflat".into(),
                    city_id: "box-a".into(),
                    raster_class: None,
                    declared_rasters: BTreeMap::new(),
                },
            )
            .unwrap();
        registry.activate_environment(ENV_A).unwrap();

        let staged = registry
            .commit_region_reload(OWNER, 2, RegionDraftAction::ScriptedOnly, &[])
            .unwrap()
            .expect("active declared city must stage ActiveCityRemoved instead of pruning");
        assert_eq!(
            staged.changed_fields,
            vec![StructuralChangeField::ActiveCityRemoved]
        );
        assert_eq!(registry.active_environment_id(), Some(ENV_A));
        assert_eq!(registry.active_profile().map(|p| p.side_meters()), Some(8192));
        assert!(registry.pending_reload(OWNER).is_some());

        // Return to menu -> promotes removal.
        registry.clear_active_environment();
        assert_eq!(registry.get_profile(ENV_A), None);
        assert!(matches!(
            registry.region_reload_status(OWNER),
            Some(RegionReloadStatus::PromotedOnNextLoad { generation: 2, profile_count: 0 })
        ));

        // Subsequent ScriptedOnly commit while idle clears stale reload_status completely.
        assert!(
            registry
                .commit_region_reload(OWNER, 3, RegionDraftAction::ScriptedOnly, &[])
                .unwrap()
                .is_none()
        );
        assert_eq!(registry.pending_reload(OWNER), None);
        assert_eq!(registry.region_reload_status(OWNER), None);
    }

    /// AUD-69-002: `promote_pending_reloads_locked` on foreign collision `Err` and
    /// `clear_pending_reload` must both clear `PendingNextLoad` from `reload_statuses`.
    #[test]
    fn pending_reloads_and_reload_statuses_stay_invariant_on_promotion_error_and_clear() {
        // Path 1: promotion fails due to a foreign owner claiming ENV_NEW while reload was pending.
        let registry = RegionEnvironmentRegistry::new();
        registry
            .register_declared_city_profile(OWNER, ENV_A, profile_8k())
            .unwrap();
        registry.activate_environment(ENV_A).unwrap();

        let pending_action = RegionDraftAction::StagePendingNextLoad(PendingRegionReload::new(
            OWNER,
            2,
            RegionDeclarationKind::LegacyRegionToon,
            ActiveCitySnapshot {
                environment_id: ENV_A,
                region_id: None,
                city_id: None,
                preserved_profile: profile_8k(),
            },
            vec![StructuralChangeField::CityDimensions],
            vec![
                declared_entry(ENV_A, profile_4k(), "a", None),
                declared_entry(ENV_NEW, profile_4k(), "new", None),
            ],
            Vec::new(),
        ));
        assert!(
            registry
                .commit_region_reload(OWNER, 2, pending_action, &[])
                .unwrap()
                .is_some()
        );
        // Another mod claims ENV_NEW before unload.
        registry
            .register_declared_city_profile("mod.foreign", ENV_NEW, profile_4k())
            .unwrap();

        // Unload triggers promotion; promotion fails on ENV_NEW collision and must clear BOTH
        // `pending_reloads` and stale `PendingNextLoad` from `reload_statuses`.
        registry.clear_active_environment();
        assert_eq!(registry.pending_reload(OWNER), None);
        assert_eq!(
            registry.region_reload_status(OWNER),
            None,
            "failed promotion must not leave reload_statuses stuck at PendingNextLoad"
        );
        assert_eq!(
            registry.get_profile(ENV_A).map(|p| p.side_meters()),
            Some(8192),
            "failed promotion keeps previous live profile intact"
        );

        // Path 2: `clear_pending_reload` (full declaration pass) clears stale `PendingNextLoad`.
        registry.activate_environment(ENV_A).unwrap();
        let pending_again = RegionDraftAction::ApplyDeclaredLive {
            declaration: RegionDeclarationKind::LegacyRegionToon,
            declared_profiles: vec![declared_entry(ENV_A, profile_4k(), "a", None)],
            preserved_active_city: None,
        };
        assert!(
            registry
                .commit_region_reload(OWNER, 3, pending_again, &[])
                .unwrap()
                .is_some()
        );
        assert!(matches!(
            registry.region_reload_status(OWNER),
            Some(RegionReloadStatus::PendingNextLoad(_))
        ));
        registry.clear_pending_reload(OWNER);
        assert_eq!(registry.pending_reload(OWNER), None);
        assert_eq!(registry.region_reload_status(OWNER), None);
    }

    /// AUD-69-003: symmetric lock re-verification handles concurrent unload, load, and `A -> B`
    /// city switches cleanly for both `StagePendingNextLoad` and `ApplyDeclaredLive`.
    #[test]
    fn commit_region_reload_re_evaluates_concurrent_unload_and_city_switch_under_lock() {
        let registry = RegionEnvironmentRegistry::new();
        let entry_a_8k = declared_entry(ENV_A, profile_8k(), "a", Some(ALIAS));
        let entry_b_8k = declared_entry(ENV_B, profile_8k(), "b", Some(ALIAS));
        let entry_a_4k = declared_entry(ENV_A, profile_4k(), "a", Some(ALIAS));
        let entry_b_4k = declared_entry(ENV_B, profile_4k(), "b", Some(ALIAS));

        // Seed both A (8k) and B (8k).
        registry
            .commit_region_reload(
                OWNER,
                1,
                RegionDraftAction::ApplyDeclaredLive {
                    declaration: RegionDeclarationKind::Schema4Manifest,
                    declared_profiles: vec![entry_a_8k.clone(), entry_b_8k.clone()],
                    preserved_active_city: None,
                },
                &[],
            )
            .unwrap();

        // Case 1: StagePendingNextLoad planned while A was active, but A unloaded before commit.
        let stale_pending = RegionDraftAction::StagePendingNextLoad(PendingRegionReload::new(
            OWNER,
            2,
            RegionDeclarationKind::Schema4Manifest,
            ActiveCitySnapshot {
                environment_id: ENV_A,
                region_id: Some("testregion".into()),
                city_id: Some("a".into()),
                preserved_profile: profile_8k(),
            },
            vec![StructuralChangeField::CityDimensions],
            vec![entry_a_4k.clone(), entry_b_8k.clone()],
            Vec::new(),
        ));
        assert!(
            registry
                .commit_region_reload(OWNER, 2, stale_pending, &[])
                .unwrap()
                .is_none(),
            "concurrent unload before commit must apply live immediately"
        );
        assert_eq!(registry.pending_reload(OWNER), None);
        assert_eq!(registry.get_profile(ENV_A).map(|p| p.side_meters()), Some(4096));
        assert_eq!(
            registry.region_reload_status(OWNER),
            Some(RegionReloadStatus::AppliedLive {
                generation: 2,
                profile_count: 2,
            })
        );

        // Case 2: StagePendingNextLoad planned while A was active, then switched A -> B before
        // commit while BOTH A and B changed structurally -> pending must record active_city = B,
        // so switching B -> A later promotes cleanly!
        registry.activate_environment(ENV_B).unwrap();
        let switched_pending = RegionDraftAction::StagePendingNextLoad(PendingRegionReload::new(
            OWNER,
            3,
            RegionDeclarationKind::Schema4Manifest,
            ActiveCitySnapshot {
                environment_id: ENV_A,
                region_id: Some("testregion".into()),
                city_id: Some("a".into()),
                preserved_profile: profile_4k(),
            },
            vec![StructuralChangeField::CityDimensions],
            vec![entry_a_8k.clone(), entry_b_4k.clone()],
            Vec::new(),
        ));
        let committed_pending = registry
            .commit_region_reload(OWNER, 3, switched_pending, &[])
            .unwrap()
            .expect("B is active and changed structurally, so commit must defer for B");
        assert_eq!(
            committed_pending.active_city.environment_id, ENV_B,
            "active_city must reflect currently active city B, not stale evaluated city A"
        );
        // Switching B -> A via CityObservation promotes because pending protects B != A!
        let promoted = registry.promote_pending_reloads_before_activation(ENV_A, false);
        assert_eq!(promoted, vec![OWNER.to_owned()]);
        assert_eq!(registry.get_profile(ENV_A).map(|p| p.side_meters()), Some(8192));
        assert_eq!(registry.get_profile(ENV_B).map(|p| p.side_meters()), Some(4096));

        // Case 3: ApplyDeclaredLive with preserved_active_city = Some(ENV_B), but city unloaded
        // before commit -> status must report AppliedLive (not stale AppliedLiveSessionSafe).
        registry.clear_active_environment();
        let unloaded_live = RegionDraftAction::ApplyDeclaredLive {
            declaration: RegionDeclarationKind::Schema4Manifest,
            declared_profiles: vec![entry_a_8k, entry_b_4k],
            preserved_active_city: Some(ENV_B),
        };
        assert!(
            registry
                .commit_region_reload(OWNER, 4, unloaded_live, &[])
                .unwrap()
                .is_none()
        );
        assert_eq!(
            registry.region_reload_status(OWNER),
            Some(RegionReloadStatus::AppliedLive {
                generation: 4,
                profile_count: 2,
            })
        );
    }

    /// AUD-69-006: dropping `region_environment` (`Some -> None`) in a reloaded declaration clears
    /// the stored alias instead of resurrecting the previous alias.
    #[test]
    fn reload_clears_dropped_region_environment_alias() {
        let registry = RegionEnvironmentRegistry::new();
        registry
            .commit_region_reload(
                OWNER,
                1,
                RegionDraftAction::ApplyDeclaredLive {
                    declaration: RegionDeclarationKind::Schema4Manifest,
                    declared_profiles: vec![declared_entry(ENV_A, profile_8k(), "a", Some(ALIAS))],
                    preserved_active_city: None,
                },
                &[],
            )
            .unwrap();
        assert_eq!(registry.owner_environment_alias(OWNER, ENV_A), Some(ALIAS));

        // Reload drops the alias (`None`) while no city is active.
        registry
            .commit_region_reload(
                OWNER,
                2,
                RegionDraftAction::ApplyDeclaredLive {
                    declaration: RegionDeclarationKind::Schema4Manifest,
                    declared_profiles: vec![declared_entry(ENV_A, profile_8k(), "a", None)],
                    preserved_active_city: None,
                },
                &[],
            )
            .unwrap();
        assert_eq!(
            registry.owner_environment_alias(OWNER, ENV_A),
            None,
            "dropped region_environment alias must not be resurrected"
        );
    }

    #[test]
    fn background_neighbor_init_is_isolated_only_during_city_view() {
        let registry = RegionEnvironmentRegistry::new();
        let poznan_8k = profile_8k();
        let neighbor_4k = CityDimensionProfile::new(4096, 256, 512, 512, 2048).unwrap();
        registry
            .register_declared_city_profile(OWNER, 0x534D_000B, poznan_8k)
            .unwrap();
        registry
            .provision_environment_alias(OWNER, 0x534D_000B, 0x6BEC_5DFF)
            .unwrap();
        registry
            .register_declared_city_profile(OWNER, 0x534D_000D, neighbor_4k)
            .unwrap();
        registry.adopt_state_environment(0x534D_000B);
        registry.set_city_view_active(true);

        // Neighbor initializing during CityView is isolated; active scalars & scope stay 8 km.
        let kept = registry.is_background_neighbor_init(0x534D_000D);
        assert_eq!(kept.map(|(env, p)| (env, p.side_meters())), Some((0x534D_000B, 8192)));
        registry.instance_scalars().apply_profile(&neighbor_4k);
        assert!(registry.instance_scalars().accepted.load(Ordering::Acquire));
        assert_eq!(
            registry.instance_scalars().eco_side_pair[0].load(Ordering::Acquire),
            256
        );
        assert_eq!(
            f32::from_bits(
                registry.instance_scalars().play_area_bounds[3].load(Ordering::Acquire)
            ),
            2048.0
        );
        assert_eq!(registry.city_scope(), Some(0x534D_000B));
        assert_eq!(
            f32::from_bits(registry.active_scalars().side_meters_f32_bits.load(Ordering::Acquire)),
            8192.0
        );

        // Active city and its own region alias are never treated as background neighbors.
        assert!(registry.is_background_neighbor_init(0x534D_000B).is_none());
        assert!(registry.is_background_neighbor_init(0x6BEC_5DFF).is_none());

        // Leaving CityView unlocks normal city switching.
        registry.set_city_view_active(false);
        assert!(registry.is_background_neighbor_init(0x534D_000D).is_none());

        // Clearing city scope also clears city_view_active.
        registry.set_city_view_active(true);
        registry.set_city_scope(None, CityScopeSource::CityObservation);
        assert!(!registry.is_city_view_active());
    }

    #[test]
    fn runtime_stamp_f0_side_scales_from_active_or_declared_custom_cities() {
        let registry = RegionEnvironmentRegistry::new();
        assert_eq!(registry.runtime_stamp_f0_side(), None);

        registry.pre_publish_declared_control_map_rt_side(4096);
        assert_eq!(registry.runtime_stamp_f0_side(), Some(512));

        registry
            .register_declared_city_profile(OWNER, 0x534D_000B, profile_8k())
            .unwrap();
        assert_eq!(registry.runtime_stamp_f0_side(), Some(1024));
    }
}
