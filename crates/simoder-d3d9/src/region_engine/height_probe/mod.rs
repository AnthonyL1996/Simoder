//! Safe game-thread live terrain height & water-level probe for MCP.
//!
//! The render thread publishes a snapshot on demand: callers set a pending
//! request, `on_present_before` executes it on the render thread, and the
//! caller receives an owned [`LiveHeightProbeSnapshot`].

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
#[cfg(all(windows, target_arch = "x86", not(test)))]
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

#[cfg(all(windows, target_arch = "x86", not(test)))]
#[allow(unsafe_code)]
mod live_x86;
pub mod world_overlay;

/// Water plane model identifier reported to MCP clients.
pub const WATER_PLANE_MODEL: &str = "per-city-scalar";

/// D3D9 constants for matching live `controlMap*` render targets and `mpEcoTexture`.
const D3DFMT_A8R8G8B8: u32 = 21;
#[cfg(all(windows, target_arch = "x86", not(test)))]
const D3DFMT_L16: u32 = 81;
const D3DUSAGE_RENDERTARGET: u32 = 1;
const D3DPOOL_DEFAULT: u32 = 0;
/// Verified `controlMap*` resource tags from `graph-names.txt` and `sc13modloader.log`.
const TAG_CONTROL_MAP_RT: u32 = 0x092C_FE28;
const TAG_CONTROL_MAP_RT2: u32 = 0x99D4_18CA;
const TAG_CONTROL_MAP_4CPU: u32 = 0x1E53_E618;

#[derive(Clone, Copy)]
struct HeightRtTarget {
    tag: u32,
    _texture: usize,
    _side: u32,
}

/// Coalesced dirty rectangle targeting a specific loaded `cTerrainGfx`'s `mpEcoTexture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EcoDirtyRect {
    /// Owning `cTerrainGfx` pointer at the time of the edit.
    pub terrain_gfx: u32,
    /// Inclusive minimum X texel coordinate.
    pub x0: u32,
    /// Inclusive minimum Y texel coordinate.
    pub y0: u32,
    /// Exclusive maximum X texel coordinate.
    pub x1: u32,
    /// Exclusive maximum Y texel coordinate.
    pub y1: u32,
}

impl EcoDirtyRect {
    /// Merge `other` into `self` if both belong to the same `terrain_gfx`; otherwise replace `self`.
    pub(crate) fn merge(&mut self, other: Self) {
        if self.terrain_gfx != other.terrain_gfx {
            *self = other;
            return;
        }
        self.x0 = self.x0.min(other.x0);
        self.y0 = self.y0.min(other.y0);
        self.x1 = self.x1.max(other.x1);
        self.y1 = self.y1.max(other.y1);
    }
}

/// Map a Store A rectangle `(x0, y0, w, h)` linearly onto an eco-map grid `(ex0, ey0, ew, eh)`.
pub(crate) fn map_store_a_rect_to_eco(
    store_side: u32,
    eco_side: u32,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> Option<(u32, u32, u32, u32)> {
    if store_side == 0 || eco_side == 0 || w == 0 || h == 0 {
        return None;
    }
    let x1 = x0.checked_add(w)?;
    let y1 = y0.checked_add(h)?;
    if x1 > store_side || y1 > store_side {
        return None;
    }
    let ex0 = ((u64::from(x0) * u64::from(eco_side)) / u64::from(store_side)) as u32;
    let ey0 = ((u64::from(y0) * u64::from(eco_side)) / u64::from(store_side)) as u32;
    let ex1 = (((u64::from(x1) * u64::from(eco_side)) + u64::from(store_side) - 1)
        / u64::from(store_side)) as u32;
    let ey1 = (((u64::from(y1) * u64::from(eco_side)) + u64::from(store_side) - 1)
        / u64::from(store_side)) as u32;
    let ex1 = ex1.clamp(ex0.saturating_add(1), eco_side);
    let ey1 = ey1.clamp(ey0.saturating_add(1), eco_side);
    Some((ex0, ey0, ex1 - ex0, ey1 - ey0))
}

/// Convert an averaged Store A `u16` height word to a clamped `GB::cEcoMap` integer cell value.
pub(crate) fn store_a_word_to_eco_cell(avg_u16: u64, max_cell_value: i32) -> i32 {
    if max_cell_value <= 0 {
        return 0;
    }
    let max_u = max_cell_value as u64;
    let clamped = avg_u16.min(65_535);
    let scaled = (clamped * max_u + 32_767) / 65_535;
    scaled.min(max_u) as i32
}

/// Convert a `GB::cEcoMap` cell value to a `D3DFMT_L16` texel matching `SC::cGraphicsMap::Update`.
pub(crate) fn eco_cell_to_l16(cell: i32, max_cell_value: i32) -> u16 {
    if max_cell_value <= 0 {
        return 0;
    }
    let clamped = cell.clamp(0, max_cell_value) as u64;
    let max_u = max_cell_value as u64;
    ((clamped * 65_535) / max_u).min(65_535) as u16
}

static ACTIVE_TEXTURE_TAG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static CONTROL_MAP_TARGETS: Mutex<Vec<HeightRtTarget>> = parking_lot::const_mutex(Vec::new());
static IN_HEIGHT_MAP_REL: AtomicBool = AtomicBool::new(false);
static HEIGHT_MAP_REL_ENTRIES: AtomicU64 = AtomicU64::new(0);
static PENDING_ECO_UPLOAD: Mutex<Option<EcoDirtyRect>> = parking_lot::const_mutex(None);
static ECO_UPLOAD_COUNT: AtomicU64 = AtomicU64::new(0);
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
static LOGGED_ECO_UPLOAD_OK: AtomicBool = AtomicBool::new(false);
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
static LOGGED_ECO_UPLOAD_ERR: AtomicBool = AtomicBool::new(false);
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
static LOGGED_ECO_UPLOAD_MISSING: AtomicBool = AtomicBool::new(false);
/// Number of subsequent frames to keep `GenerateControlMap`, `LazyGenerateControlMapMips`,
/// and `cTerrainPage::Update` (`page + 0x54`) armed after an `mpEcoTexture` upload.
const TERRAIN_RESTAMP_WINDOW_FRAMES: u32 = 3;
static PENDING_TERRAIN_RESTAMP_FRAMES: AtomicU32 = AtomicU32::new(0);

/// Arm the multi-frame terrain restamp window so `Surface 1` → `controlMapRT` → SVT pages
/// update cleanly even when `GenerateControlMap` executes before `UpdateHeightMaps`.
pub(crate) fn arm_terrain_restamp_window() {
    PENDING_TERRAIN_RESTAMP_FRAMES.store(TERRAIN_RESTAMP_WINDOW_FRAMES, Ordering::Release);
}

/// Return `true` while active terrain pages should be marked dirty for immediate restamping.
pub(crate) fn should_restamp_terrain_page() -> bool {
    PENDING_TERRAIN_RESTAMP_FRAMES.load(Ordering::Acquire) > 0
}

/// Decrement the pending restamp window by one frame, returning `true` if frames still remain.
pub(crate) fn advance_terrain_restamp_window() -> bool {
    let mut still_active = false;
    let _ = PENDING_TERRAIN_RESTAMP_FRAMES.fetch_update(
        Ordering::AcqRel,
        Ordering::Acquire,
        |cur| {
            if cur == 0 {
                still_active = false;
                None
            } else {
                let next = cur - 1;
                still_active = next > 0;
                Some(next)
            }
        },
    );
    still_active
}

/// Queue a dirty eco-map rectangle for upload to `mpEcoTexture` on the next `Present`.
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
pub(crate) fn queue_eco_texture_dirty_rect(terrain_gfx: u32, x0: u32, y0: u32, w: u32, h: u32) {
    if terrain_gfx == 0 || w == 0 || h == 0 {
        return;
    }
    let Some(x1) = x0.checked_add(w) else {
        return;
    };
    let Some(y1) = y0.checked_add(h) else {
        return;
    };
    let incoming = EcoDirtyRect {
        terrain_gfx,
        x0,
        y0,
        x1,
        y1,
    };
    let mut slot = PENDING_ECO_UPLOAD.lock();
    if let Some(existing) = slot.as_mut() {
        existing.merge(incoming);
    } else {
        *slot = Some(incoming);
    }
}

/// Swap the active `cTextureManager::CreateTexture` resource tag and return the previous value.
pub(crate) fn swap_active_texture_tag(tag: u32) -> u32 {
    ACTIVE_TEXTURE_TAG.swap(tag, Ordering::AcqRel)
}

/// Mark entry into `cTerrainHeightMap::UpdateHeightMapRel/Abs`.
pub(crate) fn enter_height_map_rel() {
    HEIGHT_MAP_REL_ENTRIES.fetch_add(1, Ordering::Relaxed);
    IN_HEIGHT_MAP_REL.store(true, Ordering::Release);
}

/// No-op render-target observer retained for `device_proxy` observer parity.
///
/// Terrain height edits now flow through native `mpEcoMap` + `mpEcoTexture` + `GenerateControlMap`,
/// so no per-frame `RT0` replay is required.
pub(crate) fn on_set_render_target(_device: usize, _index: u32, _target: usize) {}

/// Upload any queued `mpEcoTexture` dirty rectangle on the D3D9 render thread (`Present`).
#[cfg(all(windows, target_arch = "x86", not(test)))]
fn flush_pending_eco_texture_upload() {
    let Some(req) = PENDING_ECO_UPLOAD.lock().take() else {
        if advance_terrain_restamp_window() {
            let _ = live_x86::mark_control_map_dirty();
        }
        return;
    };
    let Some(eco) = live_x86::resolve_ground_eco_surface() else {
        if !LOGGED_ECO_UPLOAD_MISSING.swap(true, Ordering::AcqRel) {
            crate::win32_loader::emit_log(
                simoder_core::LogLevel::Warning,
                simoder_core::LogSourceType::Loader,
                "simoder.terrain",
                "Eco-texture upload skipped: live ground cTerrainSurface eco map/texture unavailable",
            );
        }
        if advance_terrain_restamp_window() {
            let _ = live_x86::mark_control_map_dirty();
        }
        return;
    };
    if eco.terrain_gfx != req.terrain_gfx {
        if advance_terrain_restamp_window() {
            let _ = live_x86::mark_control_map_dirty();
        }
        return;
    }
    let x0 = req.x0.min(eco.eco_width.saturating_sub(1));
    let y0 = req.y0.min(eco.eco_height.saturating_sub(1));
    let x1 = req.x1.clamp(x0.saturating_add(1), eco.eco_width);
    let y1 = req.y1.clamp(y0.saturating_add(1), eco.eco_height);
    let rect_w = x1 - x0;
    let rect_h = y1 - y0;
    let Some(full_l16) = live_x86::snapshot_eco_map_l16(&eco) else {
        if advance_terrain_restamp_window() {
            let _ = live_x86::mark_control_map_dirty();
        }
        return;
    };
    let outcome = crate::device_proxy::native::upload_l16_texture(
        eco.d3d_tex,
        eco.eco_width,
        eco.eco_height,
        x0,
        y0,
        rect_w,
        rect_h,
        &full_l16,
    );
    if outcome.hr >= 0 {
        ECO_UPLOAD_COUNT.fetch_add(1, Ordering::Relaxed);
        LOGGED_ECO_UPLOAD_MISSING.store(false, Ordering::Release);
        LOGGED_ECO_UPLOAD_ERR.store(false, Ordering::Release);
        if !LOGGED_ECO_UPLOAD_OK.swap(true, Ordering::AcqRel) {
            crate::win32_loader::emit_log(
                simoder_core::LogLevel::Info,
                simoder_core::LogSourceType::Loader,
                "simoder.terrain",
                &format!(
                    "Terrain eco-texture upload active: tex=0x{:08x} side={} pool={} usage=0x{:x}",
                    eco.d3d_tex, eco.eco_width, outcome.pool, outcome.usage
                ),
            );
        }
        arm_terrain_restamp_window();
        let _ = live_x86::mark_control_map_dirty();
    } else if !LOGGED_ECO_UPLOAD_ERR.swap(true, Ordering::AcqRel) {
        crate::win32_loader::emit_log(
            simoder_core::LogLevel::Warning,
            simoder_core::LogSourceType::Loader,
            "simoder.terrain",
            &format!(
                "Terrain eco-texture upload failed: hr=0x{:08x} stage={} pool={} usage=0x{:x} tex=0x{:08x}",
                outcome.hr, outcome.stage, outcome.pool, outcome.usage, eco.d3d_tex
            ),
        );
    }
}

/// Mark exit from `cTerrainHeightMap::UpdateHeightMapRel/Abs` without invoking D3D9 off-thread.
pub(crate) fn exit_height_map_rel() {
    IN_HEIGHT_MAP_REL.store(false, Ordering::Release);
}

fn is_control_map_tag(tag: u32) -> bool {
    matches!(tag, TAG_CONTROL_MAP_RT | TAG_CONTROL_MAP_RT2 | TAG_CONTROL_MAP_4CPU)
}

/// Observe `IDirect3DDevice9::CreateTexture` and capture exact `controlMap*` RTs by tag.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_create_texture(
    texture: usize,
    width: u32,
    height: u32,
    _levels: u32,
    usage: u32,
    format: u32,
    pool: u32,
) {
    let tag = ACTIVE_TEXTURE_TAG.load(Ordering::Acquire);
    if texture == 0 || tag == 0 {
        return;
    }
    if is_control_map_tag(tag)
        && format == D3DFMT_A8R8G8B8
        && pool == D3DPOOL_DEFAULT
        && usage == D3DUSAGE_RENDERTARGET
        && width == height
        && width >= 512
    {
        let mut list = CONTROL_MAP_TARGETS.lock();
        list.retain(|t| t.tag != tag);
        list.push(HeightRtTarget {
            tag,
            _texture: texture,
            _side: width,
        });
    }
}

/// Clear queued eco-texture upload state and release cached staging resources across device resets.
pub(crate) fn on_device_reset() {
    *PENDING_ECO_UPLOAD.lock() = None;
    PENDING_TERRAIN_RESTAMP_FRAMES.store(0, Ordering::Release);
    LOGGED_ECO_UPLOAD_OK.store(false, Ordering::Release);
    LOGGED_ECO_UPLOAD_ERR.store(false, Ordering::Release);
    LOGGED_ECO_UPLOAD_MISSING.store(false, Ordering::Release);
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    crate::device_proxy::native::release_height_staging();
}

/// No-op retained for `chunk_renderer/runtime.rs`; eco-texture uploads run in [`on_present_before`].
pub(crate) fn flush_height_rt_upload(_device: usize) {}

/// Maximum cells accepted in one `api.terrain` rectangle read or write (`128 × 128`).
pub const MAX_HEIGHT_RECT_CELLS: usize = 128 * 128;

/// Generic terrain raster metadata returned by [`live_terrain_info`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TerrainInfo {
    /// Store A `u16` physics raster side (cells per axis).
    pub side: u32,
    /// Horizontal world extent (`flat_scale`, meters).
    pub flat_scale: f32,
    /// Vertical quantization span (`max_scale`, meters).
    pub max_scale: f32,
    /// Vertical zero offset (`height_bias`, meters).
    pub height_bias: f32,
    /// Current per-city sea-level plane (`cTerrainGfx+0x252C4`), if finite.
    pub sea_level: Option<f32>,
}

/// Build a read-only JSON snapshot for the `terrain-probe` diagnostics observation.
pub(crate) fn diagnostics_snapshot(observed_at_unix_ms: u64) -> serde_json::Value {
    let info = live_terrain_info();
    let targets: Vec<serde_json::Value> = CONTROL_MAP_TARGETS
        .lock()
        .iter()
        .map(|t| {
            serde_json::json!({
                "tagHex": format!("0x{:08x}", t.tag),
                "textureHex": format!("0x{:08x}", t._texture),
                "side": t._side,
            })
        })
        .collect();
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    let scbvh = serde_json::Value::from(live_x86::read_scbvh_diagnostics());
    #[cfg(not(all(windows, target_arch = "x86", not(test))))]
    let scbvh = serde_json::Value::Null;

    serde_json::json!({
        "available": true,
        "schemaVersion": 1,
        "observedAtUnixMs": observed_at_unix_ms,
        "terrainLoaded": info.is_some(),
        "rasterSide": info.map(|i| i.side),
        "flatScale": info.map(|i| i.flat_scale),
        "maxScale": info.map(|i| i.max_scale),
        "heightBias": info.map(|i| i.height_bias),
        "seaLevel": info.and_then(|i| i.sea_level),
        "scbvh": scbvh,
        "heightRt": {
            "ecoUploadCount": ECO_UPLOAD_COUNT.load(Ordering::Relaxed),
            "relEntryCount": HEIGHT_MAP_REL_ENTRIES.load(Ordering::Relaxed),
            "controlMapTargets": targets,
        },
    })
}

/// Read live terrain metadata when a city terrain is loaded.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_terrain_info() -> Option<TerrainInfo> {
    live_x86::read_terrain_info()
}

/// Host-test stub for [`live_terrain_info`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_terrain_info() -> Option<TerrainInfo> {
    None
}

/// Read a row-major rectangle of world heights (meters) from Store A.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_read_height_rect(x0: u32, y0: u32, w: u32, h: u32) -> Result<Vec<f32>, &'static str> {
    live_x86::read_height_rect(x0, y0, w, h)
}

/// Host-test stub for [`live_read_height_rect`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_read_height_rect(
    _x0: u32,
    _y0: u32,
    _w: u32,
    _h: u32,
) -> Result<Vec<f32>, &'static str> {
    Err("unsupported-target")
}

/// Read a row-major rectangle of original F0 template heights (meters).
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_read_original_height_rect(
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> Result<Vec<f32>, &'static str> {
    live_x86::read_original_height_rect(x0, y0, w, h)
}

/// Host-test stub for [`live_read_original_height_rect`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_read_original_height_rect(
    _x0: u32,
    _y0: u32,
    _w: u32,
    _h: u32,
) -> Result<Vec<f32>, &'static str> {
    Err("unsupported-target")
}

/// Write a row-major rectangle of world heights (meters) into Store A, sync the matching
/// `mpEcoMap` cells, queue `mpEcoTexture` upload, and mark the control map dirty.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_write_height_rect(
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    heights: &[f32],
    defer_collision: bool,
) -> Result<usize, &'static str> {
    live_x86::write_height_rect(x0, y0, w, h, heights, defer_collision)
}

/// Host-test stub for [`live_write_height_rect`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_write_height_rect(
    _x0: u32,
    _y0: u32,
    _w: u32,
    _h: u32,
    _heights: &[f32],
    _defer_collision: bool,
) -> Result<usize, &'static str> {
    Err("unsupported-target")
}

/// Refresh Bullet `SCBvhHeightField` collision from the live Store A raster.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_flush_collision() -> Result<bool, &'static str> {
    live_x86::flush_collision()
}

/// Host-test stub for [`live_flush_collision`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_flush_collision() -> Result<bool, &'static str> {
    Err("unsupported-target")
}

/// Restore the full Store A physics raster from the region template's original F0 height map.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_reset_to_original() -> Result<usize, &'static str> {
    live_x86::reset_to_original()
}

/// Host-test stub for [`live_reset_to_original`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_reset_to_original() -> Result<usize, &'static str> {
    Err("unsupported-target")
}

/// Raycast the current mouse cursor onto the city terrain/sea plane (`[x, y, z]` meters).
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_raycast_cursor_world() -> Option<[f32; 3]> {
    live_x86::raycast_cursor_world()
}

/// Host-test stub for [`live_raycast_cursor_world`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_raycast_cursor_world() -> Option<[f32; 3]> {
    None
}

/// Read the live per-city sea-level plane (`cTerrainGfx+0x252C4`), if terrain is loaded.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_sea_level_meters() -> Option<f32> {
    live_x86::read_sea_level_meters()
}

/// Host-test stub for [`live_sea_level_meters`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_sea_level_meters() -> Option<f32> {
    None
}

/// Update the live per-city sea-level plane (`cTerrainGfx+0x252C4`), clamped to `[-1024, 1024]`.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn set_live_sea_level_meters(level: f32) -> Result<f32, &'static str> {
    live_x86::write_sea_level_meters(level)
}

/// Host-test stub for [`set_live_sea_level_meters`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn set_live_sea_level_meters(_level: f32) -> Result<f32, &'static str> {
    Err("unsupported-target")
}

/// Mark `cTerrainGfx+0x27A51` (control-map dirty flag) for `GenerateControlMap` refresh.
#[cfg(all(windows, target_arch = "x86", not(test)))]
#[allow(dead_code)]
pub(crate) fn mark_live_control_map_dirty() -> bool {
    live_x86::mark_control_map_dirty()
}

/// Host-test stub for [`mark_live_control_map_dirty`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
#[allow(dead_code)]
pub(crate) fn mark_live_control_map_dirty() -> bool {
    false
}

/// Read the Store A physics `u16` raster side when terrain is loaded.
#[cfg(all(windows, target_arch = "x86", not(test)))]
#[allow(dead_code)]
pub(crate) fn live_physics_raster_side() -> Option<u32> {
    live_x86::read_physics_raster_side()
}

/// Host-test stub for [`live_physics_raster_side`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
#[allow(dead_code)]
pub(crate) fn live_physics_raster_side() -> Option<u32> {
    None
}

/// Decode a raw L16 height word into meters.
pub fn decode_l16_height_meters(word: u16, max_scale: f32, height_bias: f32) -> f32 {
    ((f64::from(word) / 65535.0) as f32) * max_scale + height_bias
}

/// Bilinear tap over a square height grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilinearTap {
    /// Clamped corner indices in `[c00, c10, c01, c11]` order.
    ///
    /// Each tuple is `(col, row)` — i.e. `(x, y)` — so the flat grid offset is
    /// `(row * side + col) * 2` bytes for an L16 word.
    pub corners: [(usize, usize); 4],
    /// Fractional weight along X in `0.0..=1.0`.
    pub fx: f64,
    /// Fractional weight along Y in `0.0..=1.0`.
    pub fy: f64,
}

impl BilinearTap {
    /// Compute a bilinear tap for a world position, or `None` if invalid/out of bounds.
    pub fn compute(world_x: f32, world_y: f32, side: usize, flat_scale: f32) -> Option<Self> {
        if !world_x.is_finite() || !world_y.is_finite() || !flat_scale.is_finite() {
            return None;
        }
        if flat_scale <= 0.0 || !(64..=4096).contains(&side) || !side.is_power_of_two() {
            return None;
        }
        let u = (world_x / flat_scale + 1.0) * 0.5;
        let v = (world_y / flat_scale + 1.0) * 0.5;
        let side_f = side as f32;
        let tx = u * side_f - 0.5;
        let ty = v * side_f - 0.5;
        let x0 = tx.floor() as i32;
        let y0 = ty.floor() as i32;
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let max = side as i32 - 1;
        let inside = |x: i32, y: i32| x >= 0 && y >= 0 && x <= max && y <= max;
        if !inside(x0, y0) && !inside(x1, y0) && !inside(x0, y1) && !inside(x1, y1) {
            return None;
        }
        let clamp = |x: i32, y: i32| (x.clamp(0, max) as usize, y.clamp(0, max) as usize);
        let corners = [clamp(x0, y0), clamp(x1, y0), clamp(x0, y1), clamp(x1, y1)];
        let fx = (f64::from(tx) - f64::from(x0)).clamp(0.0, 1.0);
        let fy = (f64::from(ty) - f64::from(y0)).clamp(0.0, 1.0);
        Some(Self { corners, fx, fy })
    }
}

/// Bilinearly interpolate four L16 words into physics height meters.
pub fn interpolate_physics_height_meters(
    words: [u16; 4],
    fx: f64,
    fy: f64,
    max_scale: f32,
    height_bias: f32,
) -> f32 {
    let h00 = f64::from(words[0]);
    let h10 = f64::from(words[1]);
    let h01 = f64::from(words[2]);
    let h11 = f64::from(words[3]);
    let top = h00 + (h10 - h00) * fx;
    let bottom = h01 + (h11 - h01) * fx;
    let value = top + (bottom - top) * fy;
    ((value / 65535.0) as f32) * max_scale + height_bias
}

/// Physics height sample result.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsHeightSample {
    /// Whether a physics-height sample was obtained.
    pub available: bool,
    /// Grid side length used for the sample, when available.
    pub side: Option<u32>,
    /// Interpolated physics height in meters, when available.
    pub height_meters: Option<f32>,
    /// Why the sample is unavailable.
    pub reason: Option<&'static str>,
}

/// F0 original height sample result.
#[derive(Debug, Clone, PartialEq)]
pub struct F0HeightSample {
    /// Whether an F0 height sample was obtained.
    pub available: bool,
    /// F0 height in meters, when available.
    pub height_meters: Option<f32>,
    /// Why the sample is unavailable.
    pub reason: Option<&'static str>,
}

/// Water level sample result.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterLevelSample {
    /// Whether a water-level sample was obtained.
    pub available: bool,
    /// Water surface level in meters, when available.
    pub water_level_meters: Option<f32>,
    /// Whether the physics path reports the probe point underwater.
    pub is_underwater_physics: Option<bool>,
    /// Whether the F0 path reports the probe point underwater.
    pub is_underwater_f0: Option<bool>,
    /// Why the sample is unavailable.
    pub reason: Option<&'static str>,
}

/// Owned snapshot returned to MCP callers.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveHeightProbeSnapshot {
    /// Whether live height probing succeeded.
    pub available: bool,
    /// Why the snapshot is unavailable.
    pub reason: Option<&'static str>,
    /// Whether terrain is loaded for the active probe.
    pub terrain_loaded: bool,
    /// Whether the regional terrain view is active, when observed.
    pub regional_terrain_view: Option<bool>,
    /// Terrain flat scale used by the probe, when observed.
    pub flat_scale: Option<f32>,
    /// Terrain maximum scale used by the probe, when observed.
    pub max_scale: Option<f32>,
    /// Terrain height bias used by the probe, when observed.
    pub height_bias: Option<f32>,
    /// Physics height sample.
    pub physics: PhysicsHeightSample,
    /// F0 original height sample.
    pub f0_original: F0HeightSample,
    /// Water level sample.
    pub water_level: WaterLevelSample,
}

impl LiveHeightProbeSnapshot {
    /// Build an unavailable snapshot with the given reason.
    pub fn unavailable(reason: &'static str) -> Self {
        Self {
            available: false,
            reason: Some(reason),
            terrain_loaded: false,
            regional_terrain_view: None,
            flat_scale: None,
            max_scale: None,
            height_bias: None,
            physics: PhysicsHeightSample {
                available: false,
                side: None,
                height_meters: None,
                reason: Some(reason),
            },
            f0_original: F0HeightSample {
                available: false,
                height_meters: None,
                reason: Some(reason),
            },
            water_level: WaterLevelSample {
                available: false,
                water_level_meters: None,
                is_underwater_physics: None,
                is_underwater_f0: None,
                reason: Some(reason),
            },
        }
    }
}

static PROBE_PENDING: AtomicBool = AtomicBool::new(false);
static RENDERER_PRESENTED: AtomicBool = AtomicBool::new(false);

struct ProbeSlot {
    request: Option<Option<(f32, f32)>>,
    response: Option<LiveHeightProbeSnapshot>,
}

static PROBE_SLOT: Mutex<ProbeSlot> = Mutex::new(ProbeSlot {
    request: None,
    response: None,
});
static PROBE_READY: Condvar = Condvar::new();
#[cfg(all(windows, target_arch = "x86", not(test)))]
static REQUEST_SERIAL: Mutex<()> = Mutex::new(());

thread_local! {
    static ON_RENDER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct RenderThreadGuard;

impl RenderThreadGuard {
    fn enter() -> Self {
        ON_RENDER_THREAD.with(|flag| flag.set(true));
        Self
    }
}

impl Drop for RenderThreadGuard {
    fn drop(&mut self) {
        ON_RENDER_THREAD.with(|flag| flag.set(false));
    }
}

/// Called on the render thread before present; uploads pending eco-map edits and executes any probe.
pub(crate) fn on_present_before() {
    RENDERER_PRESENTED.store(true, Ordering::Release);
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    flush_pending_eco_texture_upload();
    if !PROBE_PENDING.load(Ordering::Acquire) {
        return;
    }
    let _guard = RenderThreadGuard::enter();
    let sample = {
        let mut slot = PROBE_SLOT.lock();
        slot.request.take()
    };
    let Some(sample) = sample else {
        PROBE_PENDING.store(false, Ordering::Release);
        return;
    };
    let snapshot = execute_on_render_thread(sample);
    {
        let mut slot = PROBE_SLOT.lock();
        slot.response = Some(snapshot);
    }
    PROBE_PENDING.store(false, Ordering::Release);
    PROBE_READY.notify_all();
}

#[cfg(all(windows, target_arch = "x86", not(test)))]
fn execute_on_render_thread(sample: Option<(f32, f32)>) -> LiveHeightProbeSnapshot {
    live_x86::execute_probe(sample)
}

#[cfg(not(all(windows, target_arch = "x86", not(test))))]
fn execute_on_render_thread(_sample: Option<(f32, f32)>) -> LiveHeightProbeSnapshot {
    LiveHeightProbeSnapshot::unavailable("game-thread-probe-unavailable")
}

/// Synchronously report whether retail `cTerrainGfx` currently has a non-regional city terrain
/// loaded (`m_loaded == true && m_regional == false`).
///
/// Returns `Some(true)` in a live city, `Some(false)` when terrain is unloaded or showing Region
/// View, and `None` when the live x86 probe is unavailable (non-x86, tests, or image mismatch).
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
pub(crate) fn live_city_terrain_active() -> Option<bool> {
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    {
        live_x86::live_city_terrain_active()
    }
    #[cfg(not(all(windows, target_arch = "x86", not(test))))]
    {
        None
    }
}

/// Request a live height probe snapshot from the render thread.
pub fn probe_live_height_buffers(sample: Option<(f32, f32)>) -> LiveHeightProbeSnapshot {
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    {
        if ON_RENDER_THREAD.with(|flag| flag.get()) {
            return live_x86::execute_probe(sample);
        }
        if !RENDERER_PRESENTED.load(Ordering::Acquire) {
            return LiveHeightProbeSnapshot::unavailable("renderer-not-active");
        }
        let _serial = REQUEST_SERIAL.lock();
        {
            let mut slot = PROBE_SLOT.lock();
            slot.request = Some(sample);
            slot.response = None;
        }
        PROBE_PENDING.store(true, Ordering::Release);
        let mut slot = PROBE_SLOT.lock();
        let deadline = Instant::now() + Duration::from_millis(250);
        while slot.response.is_none() {
            if PROBE_READY.wait_until(&mut slot, deadline).timed_out() {
                break;
            }
        }
        if let Some(response) = slot.response.take() {
            return response;
        }
        slot.request = None;
        PROBE_PENDING.store(false, Ordering::Release);
        LiveHeightProbeSnapshot::unavailable("probe-timeout")
    }
    #[cfg(not(all(windows, target_arch = "x86", not(test))))]
    {
        let _ = sample;
        LiveHeightProbeSnapshot::unavailable("game-thread-probe-unavailable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_l16_endpoints() {
        assert_eq!(decode_l16_height_meters(0, 100.0, -5.0), -5.0);
        assert!((decode_l16_height_meters(65535, 100.0, -5.0) - 95.0).abs() < 1e-4);
    }

    #[test]
    fn bilinear_center_and_clamp() {
        let tap = BilinearTap::compute(0.0, 0.0, 64, 1.0).unwrap();
        assert_eq!(tap.corners, [(31, 31), (32, 31), (31, 32), (32, 32)]);
        assert!((tap.fx - 0.5).abs() < 1e-6);
        assert!((tap.fy - 0.5).abs() < 1e-6);
        let edge = BilinearTap::compute(-1.0, -1.0, 64, 1.0).unwrap();
        assert_eq!(edge.corners, [(0, 0), (0, 0), (0, 0), (0, 0)]);
        assert!((edge.fx - 0.5).abs() < 1e-6);
        assert!((edge.fy - 0.5).abs() < 1e-6);
    }

    #[test]
    fn bilinear_rejects_invalid() {
        assert!(BilinearTap::compute(2.0, 0.0, 64, 1.0).is_none());
        assert!(BilinearTap::compute(f32::NAN, 0.0, 64, 1.0).is_none());
        assert!(BilinearTap::compute(0.0, 0.0, 63, 1.0).is_none());
        assert!(BilinearTap::compute(0.0, 0.0, 64, 0.0).is_none());
        assert!(BilinearTap::compute(0.0, 0.0, 64, -1.0).is_none());
    }

    #[test]
    fn interpolate_midpoint() {
        let h = interpolate_physics_height_meters([0, 65535, 0, 65535], 0.5, 0.5, 10.0, 1.0);
        assert!((h - 6.0).abs() < 1e-3);
    }

    #[test]
    fn present_idle_is_noop() {
        PROBE_PENDING.store(false, Ordering::Release);
        on_present_before();
        assert!(RENDERER_PRESENTED.load(Ordering::Acquire));
        assert!(!PROBE_PENDING.load(Ordering::Acquire));
    }

    #[test]
    fn eco_rect_mapping_and_merge() {
        assert_eq!(map_store_a_rect_to_eco(1024, 512, 0, 0, 1, 1), Some((0, 0, 1, 1)));
        assert_eq!(
            map_store_a_rect_to_eco(1024, 512, 10, 20, 40, 30),
            Some((5, 10, 20, 15))
        );
        assert_eq!(
            map_store_a_rect_to_eco(1024, 512, 1023, 1023, 1, 1),
            Some((511, 511, 1, 1))
        );
        assert!(map_store_a_rect_to_eco(1024, 512, 1020, 0, 10, 10).is_none());

        let mut a = EcoDirtyRect {
            terrain_gfx: 0x1000,
            x0: 10,
            y0: 20,
            x1: 30,
            y1: 40,
        };
        a.merge(EcoDirtyRect {
            terrain_gfx: 0x1000,
            x0: 5,
            y0: 25,
            x1: 35,
            y1: 50,
        });
        assert_eq!(a.x0, 5);
        assert_eq!(a.y0, 20);
        assert_eq!(a.x1, 35);
        assert_eq!(a.y1, 50);

        a.merge(EcoDirtyRect {
            terrain_gfx: 0x2000,
            x0: 1,
            y0: 2,
            x1: 3,
            y1: 4,
        });
        assert_eq!(
            a,
            EcoDirtyRect {
                terrain_gfx: 0x2000,
                x0: 1,
                y0: 2,
                x1: 3,
                y1: 4,
            }
        );
    }

    #[test]
    fn eco_cell_and_l16_conversion_endpoints() {
        assert_eq!(store_a_word_to_eco_cell(0, 65_535), 0);
        assert_eq!(store_a_word_to_eco_cell(65_535, 65_535), 65_535);
        assert_eq!(store_a_word_to_eco_cell(32_768, 1000), 500);
        assert_eq!(store_a_word_to_eco_cell(99_999, 65_535), 65_535);
        assert_eq!(eco_cell_to_l16(-5, 65_535), 0);
        assert_eq!(eco_cell_to_l16(0, 65_535), 0);
        assert_eq!(eco_cell_to_l16(65_535, 65_535), 65_535);
        assert_eq!(eco_cell_to_l16(500, 1000), 32_767);
    }

    #[test]
    fn terrain_restamp_window_arms_counts_down_and_resets() {
        PENDING_TERRAIN_RESTAMP_FRAMES.store(0, Ordering::Release);
        assert!(!should_restamp_terrain_page());
        assert!(!advance_terrain_restamp_window());

        arm_terrain_restamp_window();
        assert!(should_restamp_terrain_page());
        assert!(advance_terrain_restamp_window()); // 3 -> 2
        assert!(should_restamp_terrain_page());
        assert!(advance_terrain_restamp_window()); // 2 -> 1
        assert!(should_restamp_terrain_page());
        assert!(!advance_terrain_restamp_window()); // 1 -> 0
        assert!(!should_restamp_terrain_page());
        assert!(!advance_terrain_restamp_window());
    }
}
