//! Safe game-thread live terrain height & water-level probe for MCP.
//!
//! The render thread publishes a snapshot on demand: callers set a pending
//! request, `on_present_before` executes it on the render thread, and the
//! caller receives an owned [`LiveHeightProbeSnapshot`].

use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(all(windows, target_arch = "x86", not(test)))]
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

#[cfg(all(windows, target_arch = "x86", not(test)))]
#[allow(unsafe_code)]
mod live_x86;
pub mod world_overlay;

/// Water plane model identifier reported to MCP clients.
pub const WATER_PLANE_MODEL: &str = "per-city-scalar";

/// D3D9 constants for matching the live `cTerrainHeightMap` render target (`T-brush-gpu-re-report.md`).
const D3DFMT_A8R8G8B8: u32 = 21;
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

static ACTIVE_TEXTURE_TAG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static CONTROL_MAP_TARGETS: Mutex<Vec<HeightRtTarget>> = parking_lot::const_mutex(Vec::new());
static HEIGHT_RT_UPLOAD_PENDING: AtomicBool = AtomicBool::new(false);
static IN_HEIGHT_MAP_REL: AtomicBool = AtomicBool::new(false);
static HEIGHT_EDIT_VERSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_UPLOADED_VERSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HEIGHT_MAP_REL_ENTRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_HEIGHT_SURFACE: Mutex<Option<(usize, usize)>> = parking_lot::const_mutex(None);
static HEIGHT_F32_CACHE: Mutex<(u32, u64, Vec<f32>)> = parking_lot::const_mutex((0, 0, Vec::new()));

/// Swap the active `cTextureManager::CreateTexture` resource tag and return the previous value.
pub(crate) fn swap_active_texture_tag(tag: u32) -> u32 {
    ACTIVE_TEXTURE_TAG.swap(tag, Ordering::AcqRel)
}

/// Mark entry into `cTerrainHeightMap::UpdateHeightMapRel/Abs` so `on_set_render_target` captures `[hm+0x38]`.
pub(crate) fn enter_height_map_rel() {
    HEIGHT_MAP_REL_ENTRIES.fetch_add(1, Ordering::Relaxed);
    IN_HEIGHT_MAP_REL.store(true, Ordering::Release);
}

/// Capture the exact live `[hm+0x38]` `IDirect3DSurface9*` bound while `UpdateHeightMapRel/Abs` runs.
pub(crate) fn on_set_render_target(device: usize, index: u32, target: usize) {
    if index == 0 && device != 0 && target != 0 && IN_HEIGHT_MAP_REL.load(Ordering::Acquire) {
        *LAST_HEIGHT_SURFACE.lock() = Some((device, target));
    }
}

/// Synchronously replay any Store A height edit onto the live `[hm+0x38]` surface right after
/// `UpdateHeightMapRel/Abs` finishes, before the terrain mesh vertex shader samples it.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn exit_height_map_rel() {
    IN_HEIGHT_MAP_REL.store(false, Ordering::Release);
    let version = HEIGHT_EDIT_VERSION.load(Ordering::Acquire);
    if version == 0 {
        return;
    }
    let Some((device, surface)) = *LAST_HEIGHT_SURFACE.lock() else {
        return;
    };
    let prev_ver = LAST_UPLOADED_VERSION.load(Ordering::Acquire);
    let needs_staging = version != prev_ver;
    let side = 256u32;
    let mut cache = HEIGHT_F32_CACHE.lock();
    if needs_staging || cache.0 != side || cache.2.len() != (side * side) as usize {
        let Some(data) = live_x86::snapshot_normalized_height_f32(side) else {
            return;
        };
        *cache = (side, version, data);
    }
    let hr = crate::device_proxy::native::upload_height_surface(
        device,
        surface,
        &cache.2,
        side,
        side,
        needs_staging,
    );
    drop(cache);
    if hr >= 0 {
        LAST_UPLOADED_VERSION.store(version, Ordering::Release);
    }
}

/// Host-test stub for [`exit_height_map_rel`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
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

/// Clear pending upload flags across device resets.
///
/// Re-created `controlMap*` targets replace prior entries by tag in [`on_create_texture`];
/// keeping the captured list avoids losing live handles on non-destructive reset callbacks.
pub(crate) fn on_device_reset() {
    HEIGHT_RT_UPLOAD_PENDING.store(false, Ordering::Release);
    *LAST_HEIGHT_SURFACE.lock() = None;
    LAST_UPLOADED_VERSION.store(0, Ordering::Release);
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    crate::device_proxy::native::release_height_staging();
}

/// Bump the height edit version so the next in-frame `UpdateHeightMapRel` replays the Store A edit.
pub(crate) fn request_height_rt_upload() {
    HEIGHT_EDIT_VERSION.fetch_add(1, Ordering::AcqRel);
    HEIGHT_RT_UPLOAD_PENDING.store(true, Ordering::Release);
}

/// Flush any pending height-RT upload on the D3D9 render thread (`Present`).
///
/// NOTE: `GetRenderTargetData`/`UpdateSurface` on live-bound `controlMapRT`/`RT2` at `Present`
/// deadlocks or returns `D3DERR_INVALIDCALL` (`0x8876086C`); disabled until replaced by a safe
/// non-blocking in-frame pass.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn flush_height_rt_upload(_device: usize) {
    let _ = HEIGHT_RT_UPLOAD_PENDING.swap(false, Ordering::AcqRel);
}

/// Host-test stub for [`flush_height_rt_upload`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn flush_height_rt_upload(_device: usize) {
    HEIGHT_RT_UPLOAD_PENDING.store(false, Ordering::Release);
}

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
    let captured = *LAST_HEIGHT_SURFACE.lock();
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
            "capturedDeviceHex": captured.map(|(d, _)| format!("0x{d:08x}")),
            "capturedSurfaceHex": captured.map(|(_, s)| format!("0x{s:08x}")),
            "editVersion": HEIGHT_EDIT_VERSION.load(Ordering::Acquire),
            "lastUploadedVersion": LAST_UPLOADED_VERSION.load(Ordering::Acquire),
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

/// Write a row-major rectangle of world heights (meters) into Store A and mark control map dirty.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) fn live_write_height_rect(
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    heights: &[f32],
) -> Result<usize, &'static str> {
    live_x86::write_height_rect(x0, y0, w, h, heights)
}

/// Host-test stub for [`live_write_height_rect`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub(crate) fn live_write_height_rect(
    _x0: u32,
    _y0: u32,
    _w: u32,
    _h: u32,
    _heights: &[f32],
) -> Result<usize, &'static str> {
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

/// Called on the render thread before present; executes a pending probe if any.
pub(crate) fn on_present_before() {
    RENDERER_PRESENTED.store(true, Ordering::Release);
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
}
