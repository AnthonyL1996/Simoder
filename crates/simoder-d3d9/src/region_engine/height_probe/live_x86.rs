//! Retail x86 live memory probe for CPU physics height, F0 original height, and water level.

use std::ffi::c_void;
use std::sync::OnceLock;

use parking_lot::Mutex;
use serde_json::{Value, json};

use super::{
    BilinearTap, F0HeightSample, LiveHeightProbeSnapshot, PhysicsHeightSample, WaterLevelSample,
    interpolate_physics_height_meters,
};
use crate::win32_hook_util::{main_module_base, read_struct};

/// Expected `SimCity.exe 10.3.6.0` code prologue / byte signature for fail-closed probe safety.
struct ImageSignature {
    _name: &'static str,
    rva: u32,
    expected: &'static [u8],
}

/// Verified `SimCity.exe 10.3.6.0` RVAs and entry bytes consulted by the live height/water probe.
const IMAGE_PREFIXES: &[ImageSignature] = &[
    ImageSignature {
        _name: "cGFxGameGetter",
        rva: 0x0023_82A0,
        expected: &[0xA1, 0xF0, 0x13, 0xFE, 0x00, 0xC3],
    },
    ImageSignature {
        _name: "cTerrainSystemGetter",
        rva: 0x0023_82B0,
        expected: &[0xA1, 0xF4, 0x13, 0xFE, 0x00, 0xC3],
    },
    ImageSignature {
        _name: "cTerrainGfx::PointSamplePhysicsHeight",
        rva: 0x007E_F320,
        expected: &[
            0x83, 0xC1, 0x48, 0xE8, 0xA8, 0xD8, 0xFF, 0xFF, 0x85, 0xC0, 0x75, 0x0F,
        ],
    },
    ImageSignature {
        _name: "cTerrainGfx::PointSampleOriginalHeight",
        rva: 0x007E_FDD0,
        expected: &[
            0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x6A, 0xFF, 0x68, 0xA8, 0x21, 0xC5, 0x00,
        ],
    },
    ImageSignature {
        _name: "cTerrainGfx::GetWaterLevel",
        rva: 0x0024_0450,
        expected: &[
            0x51, 0x80, 0xB9, 0x90, 0x79, 0x02, 0x00, 0x00, 0x74, 0x12, 0xF3, 0x0F, 0x10, 0x81,
            0xC4, 0x52,
        ],
    },
    ImageSignature {
        _name: "cTerrainGfx::OriginalTileExtentLoad",
        rva: 0x007F_A6FC,
        expected: &[
            0xF3, 0x0F, 0x10, 0x05, 0xD4, 0x50, 0xDA, 0x00, 0x83, 0xC4, 0x18,
        ],
    },
];

static IMAGE_MATCH: OnceLock<bool> = OnceLock::new();

fn image_matches(base: u32) -> bool {
    *IMAGE_MATCH.get_or_init(|| {
        IMAGE_PREFIXES.iter().all(|sig| {
            let start = base.wrapping_add(sig.rva) as usize;
            sig.expected
                .iter()
                .enumerate()
                .all(|(i, &byte)| read_struct::<u8>(start.wrapping_add(i)) == Some(byte))
        })
    })
}

/// Resolved Store A physics `u16` raster descriptor.
struct PhysicsRaster {
    side: u32,
    data_begin: u32,
}

static LAST_SCBVH_REFRESH: Mutex<(Option<bool>, &'static str)> =
    parking_lot::const_mutex((None, "never-called"));

fn record_scbvh_refresh(ok: bool, reason: &'static str) -> bool {
    *LAST_SCBVH_REFRESH.lock() = (Some(ok), reason);
    ok
}

/// Safely trigger `SCBvhHeightField::Update(short* data)` (`0x0077_E940`) after a Store A write.
///
/// Follows the exact verified guards from `T-scbvh-collision-re-report.md` Recipe A so a
/// mismatched or uninitialized collision field is skipped cleanly rather than corrupted.
fn refresh_scbvh_from_raster(base: u32, raster: &PhysicsRaster) -> bool {
    let cw = read_struct::<u32>(base.wrapping_add(0x00BD_91F8) as usize).unwrap_or(0);
    if cw == 0 {
        return record_scbvh_refresh(false, "cw-null");
    }
    let body = read_struct::<u32>(cw.wrapping_add(0xB0) as usize).unwrap_or(0);
    if body == 0 {
        return record_scbvh_refresh(false, "body-null");
    }
    let field = read_struct::<u32>(body.wrapping_add(0x94) as usize).unwrap_or(0);
    if field == 0 {
        return record_scbvh_refresh(false, "field-null");
    }
    let (Some(fw), Some(fh), Some(red), Some(hscale_bits)) = (
        read_struct::<u32>(field.wrapping_add(0x60) as usize),
        read_struct::<u32>(field.wrapping_add(0x64) as usize),
        read_struct::<u32>(field.wrapping_add(0x68) as usize),
        read_struct::<u32>(field.wrapping_add(0x7C) as usize),
    ) else {
        return record_scbvh_refresh(false, "field-read-failed");
    };
    if fw != raster.side || fh != raster.side || red != 2 || hscale_bits != 0x3780_0000 {
        return record_scbvh_refresh(false, "dims-or-scale-mismatch");
    }
    for off in [0x30u32, 0x40, 0x88, 0x8C] {
        if read_struct::<u32>(field.wrapping_add(off) as usize).unwrap_or(0) == 0 {
            return record_scbvh_refresh(false, "subptr-null");
        }
    }
    let update_va = base.wrapping_add(0x0037_E940);
    // Verify retail 10.3.6.0 entry prologue: `push ebp; mov ebp, esp; and esp, -16`.
    let expected = [0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0];
    let ok_prefix = expected
        .iter()
        .enumerate()
        .all(|(i, &b)| read_struct::<u8>(update_va.wrapping_add(i as u32) as usize) == Some(b));
    if !ok_prefix {
        return record_scbvh_refresh(false, "prologue-mismatch");
    }
    // SAFETY: `field` passed every Recipe A structural check and `raster.data_begin` holds
    // `side * side` `u16` samples verified by `resolve_physics_raster`.
    let update_fn: unsafe extern "thiscall" fn(usize, usize) =
        unsafe { std::mem::transmute(update_va as usize) };
    unsafe {
        update_fn(field as usize, raster.data_begin as usize);
    }
    record_scbvh_refresh(true, "ok")
}

/// Read-only inspection of the live `SCBvhHeightField` guard chain and last refresh outcome.
pub(super) fn read_scbvh_diagnostics() -> Value {
    let (last_ok, last_reason) = *LAST_SCBVH_REFRESH.lock();
    let Some(base) = main_module_base() else {
        return json!({
            "cwHex": null,
            "bodyHex": null,
            "fieldHex": null,
            "fw": null,
            "fh": null,
            "red": null,
            "hscaleHex": null,
            "ptrsOk": false,
            "prefixOk": false,
            "lastRefreshOk": last_ok,
            "lastRefreshReason": last_reason,
        });
    };
    let cw = read_struct::<u32>(base.wrapping_add(0x00BD_91F8) as usize).unwrap_or(0);
    let body = if cw != 0 {
        read_struct::<u32>(cw.wrapping_add(0xB0) as usize).unwrap_or(0)
    } else {
        0
    };
    let field = if body != 0 {
        read_struct::<u32>(body.wrapping_add(0x94) as usize).unwrap_or(0)
    } else {
        0
    };
    let (fw, fh, red, hscale_bits, ptrs_ok) = if field != 0 {
        let ptrs_ok = [0x30u32, 0x40, 0x88, 0x8C]
            .iter()
            .all(|off| read_struct::<u32>(field.wrapping_add(*off) as usize).unwrap_or(0) != 0);
        (
            read_struct::<u32>(field.wrapping_add(0x60) as usize),
            read_struct::<u32>(field.wrapping_add(0x64) as usize),
            read_struct::<u32>(field.wrapping_add(0x68) as usize),
            read_struct::<u32>(field.wrapping_add(0x7C) as usize),
            ptrs_ok,
        )
    } else {
        (None, None, None, None, false)
    };
    let update_va = base.wrapping_add(0x0037_E940);
    let expected = [0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0];
    let prefix_ok = expected
        .iter()
        .enumerate()
        .all(|(i, &b)| read_struct::<u8>(update_va.wrapping_add(i as u32) as usize) == Some(b));
    json!({
        "cwHex": (cw != 0).then(|| format!("0x{cw:08x}")),
        "bodyHex": (body != 0).then(|| format!("0x{body:08x}")),
        "fieldHex": (field != 0).then(|| format!("0x{field:08x}")),
        "fw": fw,
        "fh": fh,
        "red": red,
        "hscaleHex": hscale_bits.map(|bits| format!("0x{bits:08x}")),
        "ptrsOk": ptrs_ok,
        "prefixOk": prefix_ok,
        "lastRefreshOk": last_ok,
        "lastRefreshReason": last_reason,
    })
}

/// Raycast the current mouse cursor against the city terrain / sea plane via
/// `cGameUI::GetCursorLocation` (`0x76B910`) + `cGameUI::GroundLocationFromCursor` (`0x76CC30`).
pub(super) fn raycast_cursor_world() -> Option<[f32; 3]> {
    let base = main_module_base()?;
    if !image_matches(base) {
        return None;
    }
    let ui = read_struct::<u32>(base.wrapping_add(0x00BE_13BC) as usize).unwrap_or(0);
    if ui == 0 {
        return None;
    }
    let get_cursor_va = base.wrapping_add(0x0036_B910) as usize;
    let ground_from_cursor_va = base.wrapping_add(0x0036_CC30) as usize;
    let mut sx = 0.0_f32;
    let mut sy = 0.0_f32;
    // SAFETY: `ui` is the live `cGameUI*` (`[0xFE13BC]`); both VAs are verified retail `10.3.6.0`
    // `__thiscall` methods (`ret 8` and `ret 0x10`).
    let has_cursor = unsafe {
        let get_cursor: unsafe extern "thiscall" fn(usize, *mut f32, *mut f32) -> u8 =
            std::mem::transmute(get_cursor_va);
        get_cursor(ui as usize, &mut sx, &mut sy) != 0
    };
    if !has_cursor || !sx.is_finite() || !sy.is_finite() {
        return None;
    }
    let mut target = [0.0_f32; 3];
    let mut dir = [0.0_f32; 3];
    let hit = unsafe {
        let ground_from_cursor: unsafe extern "thiscall" fn(
            usize,
            f32,
            f32,
            *mut [f32; 3],
            *mut [f32; 3],
        ) -> u8 = std::mem::transmute(ground_from_cursor_va);
        ground_from_cursor(ui as usize, sx, sy, &mut target, &mut dir) != 0
    };
    (hit && target.iter().all(|v| v.is_finite())).then_some(target)
}

const TOOL_DRAW_PROLOGUES: &[(u32, &[u8])] = &[
    // SP::cViewer::BeginUpdate (`__thiscall`, `ret`)
    (0x0003_A370, &[0x51, 0x56, 0x8B, 0xF1, 0x8B, 0x86, 0xA4, 0x02]),
    // SP::cViewer::EndUpdate (`__thiscall`, `ret`)
    (0x0003_7CF0, &[0x8B, 0x89, 0xA4, 0x02, 0x00, 0x00]),
    // GetMaterialManager (`__cdecl`, `ret`)
    (0x0000_5D00, &[0xA1, 0x68, 0xFF, 0xE4, 0x00, 0xC3]),
    // SC::cBufferDrawerV3C4::ctor 2-mat (`__thiscall`, `ret 0x10`)
    (0x0039_37A0, &[0x8B, 0xC1, 0x8B, 0x4C, 0x24, 0x10, 0x33, 0xD2]),
    // SC::cBufferDrawerV3C4::Begin (`__thiscall`, `ret`)
    (0x0039_33F0, &[0x56, 0x8B, 0xF1, 0x83, 0x7E, 0x14, 0x00, 0x8B]),
    // SC::cBufferDrawer::GrabVertsAndIndices (`__thiscall`, `ret 0x10`)
    (0x0039_34E0, &[0x83, 0xEC, 0x08, 0x56, 0x8B, 0xF1, 0x83, 0x7E]),
    // SC::cBufferDrawer::Finished (`__thiscall`, `ret`)
    (0x0039_3540, &[0x56, 0x8B, 0xF1, 0x83, 0x7E, 0x04, 0x00, 0x7E]),
];

static TOOL_DRAW_MATCH: OnceLock<bool> = OnceLock::new();

fn tool_draw_prologues_match(base: u32) -> bool {
    *TOOL_DRAW_MATCH.get_or_init(|| {
        TOOL_DRAW_PROLOGUES.iter().all(|(rva, expected)| {
            let start = base.wrapping_add(*rva) as usize;
            expected
                .iter()
                .enumerate()
                .all(|(i, &byte)| read_struct::<u8>(start.wrapping_add(i)) == Some(byte))
        })
    })
}

/// Retail material keys used by `cToolPlop::Draw` for the 2-pass `cBufferDrawerV3C4` overlay.
const TOOL_RING_MAT_A: u32 = 0x3194_509E;
const TOOL_RING_MAT_B: u32 = 0x6A86_92A5;

/// Submit one or more 3D `V3F_C4B` triangle-list batches using Spark's native
/// `SC::cBufferDrawerV3C4` inside `SP::cViewer::BeginUpdate()` / `EndUpdate()`.
///
/// Must be called during `SC::cGraphicsGame::DrawLayer` for layer `0x0BB2_9132`.
pub(super) fn draw_v3c4_batches(
    viewers: usize,
    stats: usize,
    batches: &[(&[super::world_overlay::V3fC4b], &[u16])],
) -> bool {
    if viewers == 0 || stats == 0 || batches.is_empty() {
        return false;
    }
    let Some(base) = main_module_base() else {
        return false;
    };
    if !image_matches(base) || !tool_draw_prologues_match(base) {
        return false;
    }
    let viewer = read_struct::<u32>(viewers).unwrap_or(0);
    if viewer == 0 {
        return false;
    }

    // SAFETY: All 7 RVAs and prologues passed `tool_draw_prologues_match(base)` for retail
    // `SimCity.exe 10.3.6.0`, and we are on the render thread inside layer `0x0BB2_9132`.
    unsafe {
        let get_mat_mgr: unsafe extern "C" fn() -> u32 =
            std::mem::transmute(base.wrapping_add(0x0000_5D00) as usize);
        let mat_mgr = get_mat_mgr();
        if mat_mgr == 0 {
            return false;
        }
        let Some(mat_vt) = read_struct::<u32>(mat_mgr as usize) else {
            return false;
        };
        if mat_vt == 0 {
            return false;
        }
        let Some(lookup_va) = read_struct::<u32>(mat_vt.wrapping_add(0x30) as usize) else {
            return false;
        };
        if lookup_va == 0 {
            return false;
        }
        let lookup_mat: unsafe extern "thiscall" fn(usize, u32) -> u32 =
            std::mem::transmute(lookup_va as usize);
        let mat_a = lookup_mat(mat_mgr as usize, TOOL_RING_MAT_A);
        let mat_b = lookup_mat(mat_mgr as usize, TOOL_RING_MAT_B);
        if mat_a == 0 || mat_b == 0 {
            return false;
        }

        let begin_update: unsafe extern "thiscall" fn(usize) -> u8 =
            std::mem::transmute(base.wrapping_add(0x0003_A370) as usize);
        if begin_update(viewer as usize) == 0 {
            return false;
        }

        #[repr(C, align(8))]
        struct DrawerBuf([u8; 0x40]);
        let mut buf = DrawerBuf([0u8; 0x40]);
        let drawer_ptr = buf.0.as_mut_ptr() as usize;

        let ctor_2mat: unsafe extern "thiscall" fn(usize, u32, u32, usize, i32) =
            std::mem::transmute(base.wrapping_add(0x0039_37A0) as usize);
        let begin_batch: unsafe extern "thiscall" fn(usize) =
            std::mem::transmute(base.wrapping_add(0x0039_33F0) as usize);
        let grab: unsafe extern "thiscall" fn(
            usize,
            i32,
            *mut *mut super::world_overlay::V3fC4b,
            i32,
            *mut *mut u16,
        ) -> u8 = std::mem::transmute(base.wrapping_add(0x0039_34E0) as usize);
        let finished: unsafe extern "thiscall" fn(usize) =
            std::mem::transmute(base.wrapping_add(0x0039_3540) as usize);
        let end_update: unsafe extern "thiscall" fn(usize) =
            std::mem::transmute(base.wrapping_add(0x0003_7CF0) as usize);

        // `tPrim = 2` (triangle list) is required so `[drawer+0x1C] == 1`.
        ctor_2mat(drawer_ptr, mat_a, mat_b, stats, 2);
        begin_batch(drawer_ptr);
        for &(verts, indices) in batches {
            if verts.is_empty() || indices.is_empty() {
                continue;
            }
            let mut out_v: *mut super::world_overlay::V3fC4b = std::ptr::null_mut();
            let mut out_i: *mut u16 = std::ptr::null_mut();
            let ok = grab(
                drawer_ptr,
                verts.len() as i32,
                &mut out_v,
                indices.len() as i32,
                &mut out_i,
            );
            if ok != 0 && !out_v.is_null() && !out_i.is_null() {
                std::ptr::copy_nonoverlapping(verts.as_ptr(), out_v, verts.len());
                std::ptr::copy_nonoverlapping(indices.as_ptr(), out_i, indices.len());
            }
        }
        finished(drawer_ptr);
        end_update(viewer as usize);
    }
    true
}

/// Cached per-frame Store A physics raster descriptor for fast terrain-conforming ring sampling.
pub(super) struct PhysicsHeightSampler {
    side: u32,
    data_begin: u32,
    flat_scale: f32,
    max_scale: f32,
    height_bias: f32,
}

impl PhysicsHeightSampler {
    /// Resolve the live Store A physics raster once for the current render frame.
    pub(super) fn acquire() -> Option<Self> {
        let (base, terrain_gfx) = resolve_loaded_terrain_gfx()?;
        let flat_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E87C) as usize)
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let height_bias =
            read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize).filter(|v| v.is_finite())?;
        let raster = resolve_physics_raster(base, terrain_gfx).ok()?;
        Some(Self {
            side: raster.side,
            data_begin: raster.data_begin,
            flat_scale,
            max_scale,
            height_bias,
        })
    }

    /// Bilinearly sample terrain height in world meters at `(wx, wy)`.
    pub(super) fn sample(&self, wx: f32, wy: f32) -> Option<f32> {
        let tap = BilinearTap::compute(wx, wy, self.side as usize, self.flat_scale)?;
        let read_corner = |(col, row): (usize, usize)| -> Option<u16> {
            let offset = (row * self.side as usize + col) * 2;
            read_struct::<u16>(self.data_begin.wrapping_add(offset as u32) as usize)
        };
        let words = [
            read_corner(tap.corners[0])?,
            read_corner(tap.corners[1])?,
            read_corner(tap.corners[2])?,
            read_corner(tap.corners[3])?,
        ];
        Some(interpolate_physics_height_meters(
            words,
            tap.fx,
            tap.fy,
            self.max_scale,
            self.height_bias,
        ))
    }
}

fn resolve_physics_raster(base: u32, terrain_gfx: u32) -> Result<PhysicsRaster, &'static str> {
    let maps_list = terrain_gfx.wrapping_add(0x48);
    let (Some(begin), Some(end)) = (
        read_struct::<u32>(maps_list.wrapping_add(0x20) as usize),
        read_struct::<u32>(maps_list.wrapping_add(0x24) as usize),
    ) else {
        return Err("maps-list-unavailable");
    };
    if begin == 0 || end <= begin {
        return Err("maps-list-empty");
    }
    let span = end - begin;
    if span % 4 != 0 || span / 4 > 64 {
        return Err("maps-list-invalid");
    }

    let layer_vtable = base.wrapping_add(0x009A_47AC);
    let map_set_vtable = base.wrapping_add(0x009A_49E0);
    let raster_vtable = base.wrapping_add(0x009A_48CC);

    let mut layer = 0u32;
    for i in 0..(span / 4) {
        let entry = begin.wrapping_add(i * 4);
        let Some(candidate) = read_struct::<u32>(entry as usize) else {
            continue;
        };
        if candidate == 0 {
            continue;
        }
        if read_struct::<u32>(candidate as usize) != Some(layer_vtable) {
            continue;
        }
        if read_struct::<u8>(candidate.wrapping_add(0x40) as usize).unwrap_or(0) == 0 {
            continue;
        }
        layer = candidate;
        break;
    }
    if layer == 0 {
        return Err("physics-layer-unavailable");
    }

    let Some(map_set) = read_struct::<u32>(layer.wrapping_add(0x44) as usize) else {
        return Err("map-set-unavailable");
    };
    if map_set == 0 || read_struct::<u32>(map_set as usize) != Some(map_set_vtable) {
        return Err("map-set-unavailable");
    }

    let Some(raster) = read_struct::<u32>(map_set.wrapping_add(0x14) as usize) else {
        return Err("raster-unavailable");
    };
    if raster == 0 || read_struct::<u32>(raster as usize) != Some(raster_vtable) {
        return Err("raster-unavailable");
    }

    let Some(side) = read_struct::<i32>(raster.wrapping_add(0x0C) as usize) else {
        return Err("raster-side-unavailable");
    };
    if !(64..=4096).contains(&side) || !(side as u32).is_power_of_two() {
        return Err("raster-side-invalid");
    }
    let side_u32 = side as u32;

    let (Some(data_begin), Some(data_end)) = (
        read_struct::<u32>(raster.wrapping_add(0x14) as usize),
        read_struct::<u32>(raster.wrapping_add(0x18) as usize),
    ) else {
        return Err("raster-data-unavailable");
    };
    let required = side_u32.saturating_mul(side_u32).saturating_mul(2);
    if data_begin == 0 || data_end < data_begin || (data_end - data_begin) < required {
        return Err("raster-data-invalid");
    }

    Ok(PhysicsRaster {
        side: side_u32,
        data_begin,
    })
}

fn probe_physics(
    base: u32,
    terrain_gfx: u32,
    sample: Option<(f32, f32)>,
    flat_scale: Option<f32>,
    max_scale: Option<f32>,
    height_bias: Option<f32>,
) -> PhysicsHeightSample {
    let unavailable = |reason: &'static str| PhysicsHeightSample {
        available: false,
        side: None,
        height_meters: None,
        reason: Some(reason),
    };

    let raster = match resolve_physics_raster(base, terrain_gfx) {
        Ok(r) => r,
        Err(reason) => return unavailable(reason),
    };
    let side_u32 = raster.side;
    let data_begin = raster.data_begin;

    let Some((x, y)) = sample else {
        return PhysicsHeightSample {
            available: true,
            side: Some(side_u32),
            height_meters: None,
            reason: None,
        };
    };

    let (Some(flat_scale), Some(max_scale), Some(height_bias)) =
        (flat_scale, max_scale, height_bias)
    else {
        return PhysicsHeightSample {
            available: false,
            side: Some(side_u32),
            height_meters: None,
            reason: Some("scale-unavailable"),
        };
    };

    let Some(tap) = BilinearTap::compute(x, y, side_u32 as usize, flat_scale) else {
        return PhysicsHeightSample {
            available: false,
            side: Some(side_u32),
            height_meters: None,
            reason: Some("out-of-bounds"),
        };
    };

    let read_corner = |(col, row): (usize, usize)| -> Option<u16> {
        let offset = (row * side_u32 as usize + col) * 2;
        read_struct::<u16>(data_begin.wrapping_add(offset as u32) as usize)
    };
    let (Some(w00), Some(w10), Some(w01), Some(w11)) = (
        read_corner(tap.corners[0]),
        read_corner(tap.corners[1]),
        read_corner(tap.corners[2]),
        read_corner(tap.corners[3]),
    ) else {
        return PhysicsHeightSample {
            available: false,
            side: Some(side_u32),
            height_meters: None,
            reason: Some("raster-read-failed"),
        };
    };

    let height = interpolate_physics_height_meters(
        [w00, w10, w01, w11],
        tap.fx,
        tap.fy,
        max_scale,
        height_bias,
    );
    PhysicsHeightSample {
        available: true,
        side: Some(side_u32),
        height_meters: Some(height),
        reason: None,
    }
}

fn probe_f0(
    base: u32,
    terrain_gfx: u32,
    sample: Option<(f32, f32)>,
    m_regional: Option<bool>,
    flat_scale: Option<f32>,
) -> F0HeightSample {
    let unavailable = |reason: &'static str| F0HeightSample {
        available: false,
        height_meters: None,
        reason: Some(reason),
    };

    let Some((x, y)) = sample else {
        return unavailable("no-sample-coordinates");
    };
    if m_regional != Some(false) {
        return unavailable("regional-terrain-view");
    }
    let Some(flat_scale) = flat_scale else {
        return unavailable("scale-unavailable");
    };
    if !x.is_finite() || !y.is_finite() || x.abs() > flat_scale || y.abs() > flat_scale {
        return unavailable("out-of-bounds");
    }
    let tile_ok =
        read_struct::<i32>(terrain_gfx.wrapping_add(0x27988) as usize).is_some_and(|v| v >= 0);
    let tile_ptr =
        read_struct::<u32>(terrain_gfx.wrapping_add(0x25218) as usize).is_some_and(|v| v != 0);
    if !tile_ok || !tile_ptr {
        return unavailable("f0-tile-unavailable");
    }

    let point_sample: unsafe extern "thiscall" fn(*mut c_void, *const [f32; 3], *mut f32) -> u8 =
        // SAFETY: `base` is the verified loaded module base for this build and `0x007E_FDD0` is the validated `point_sample` offset; the `thiscall` signature matches the call below.
        unsafe { std::mem::transmute(base.wrapping_add(0x007E_FDD0) as usize) };
    let pos = [x, y, 0.0f32];
    let mut out = 0.0f32;
    // SAFETY: `terrain_gfx` is the live terrain object and `pos`/`out` are valid stack locals.
    let ok = unsafe { point_sample(terrain_gfx as *mut c_void, &pos, &mut out) };
    if ok != 0 && out.is_finite() {
        F0HeightSample {
            available: true,
            height_meters: Some(out),
            reason: None,
        }
    } else {
        unavailable("f0-sample-failed")
    }
}

/// Minimum and maximum clamped live sea-level bounds in world meters.
pub(super) const SEA_LEVEL_MIN_METERS: f32 = -1024.0;
pub(super) const SEA_LEVEL_MAX_METERS: f32 = 1024.0;

fn resolve_loaded_terrain_gfx() -> Option<(u32, u32)> {
    let base = main_module_base()?;
    if !image_matches(base) {
        return None;
    }
    let terrain_sys = read_struct::<u32>(base.wrapping_add(0x00BE_13F4) as usize).unwrap_or(0);
    if terrain_sys == 0 {
        return None;
    }
    let terrain_gfx = read_struct::<u32>(terrain_sys.wrapping_add(0x18) as usize).unwrap_or(0);
    if terrain_gfx == 0 {
        return None;
    }
    let m_loaded = read_struct::<u8>(terrain_gfx.wrapping_add(0x27990) as usize).unwrap_or(0) != 0;
    if !m_loaded {
        return None;
    }
    Some((base, terrain_gfx))
}

/// Synchronously report whether retail `cTerrainGfx` currently has a non-regional city terrain
/// loaded (`m_loaded` at `+0x27990` is true and `m_regional` at `+0x27995` is false).
///
/// Returns `Some(true)` inside a live loaded city, `Some(false)` when terrain is unloaded or
/// showing Region View, and `None` when the main module base is unavailable or does not match
/// the verified `10.3.6.0` image prefixes.
pub(super) fn live_city_terrain_active() -> Option<bool> {
    let base = main_module_base()?;
    if !image_matches(base) {
        return None;
    }
    let terrain_sys = read_struct::<u32>(base.wrapping_add(0x00BE_13F4) as usize).unwrap_or(0);
    if terrain_sys == 0 {
        return Some(false);
    }
    let terrain_gfx = read_struct::<u32>(terrain_sys.wrapping_add(0x18) as usize).unwrap_or(0);
    if terrain_gfx == 0 {
        return Some(false);
    }
    let m_loaded = read_struct::<u8>(terrain_gfx.wrapping_add(0x27990) as usize).unwrap_or(0) != 0;
    if !m_loaded {
        return Some(false);
    }
    let m_regional = read_struct::<u8>(terrain_gfx.wrapping_add(0x27995) as usize).unwrap_or(0) != 0;
    Some(!m_regional)
}

/// Read the live per-city sea-level plane (`cTerrainGfx+0x252C4`) when terrain is loaded.
pub(super) fn read_sea_level_meters() -> Option<f32> {
    let (_, terrain_gfx) = resolve_loaded_terrain_gfx()?;
    read_struct::<f32>(terrain_gfx.wrapping_add(0x252C4) as usize).filter(|v| v.is_finite())
}

/// Write the live per-city sea-level plane (`cTerrainGfx+0x252C4`), clamped to `[-1024, 1024]`.
pub(super) fn write_sea_level_meters(level: f32) -> Result<f32, &'static str> {
    if !level.is_finite() {
        return Err("non-finite-sea-level");
    }
    let (_, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let clamped = level.clamp(SEA_LEVEL_MIN_METERS, SEA_LEVEL_MAX_METERS);
    let addr = terrain_gfx.wrapping_add(0x252C4) as *mut f32;
    // SAFETY: `resolve_loaded_terrain_gfx` verified the retail image, non-null `cTerrainGfx`,
    // and `m_loaded != 0`; `+0x252C4` is the aligned writable `f32` sea-level scalar proven by
    // `T-terraform-re-report.md` (read live per frame by all water/terrain consumers).
    unsafe {
        std::ptr::write_unaligned(addr, clamped);
    }
    Ok(clamped)
}

/// Mark `cTerrainGfx+0x27A50` (`mbControlMapDirty`) and `cTerrainGfx+0x27A51`
/// (`mbControlMapEnabled`) so `GenerateControlMap` and `LazyGenerateControlMapMips` run.
pub(super) fn mark_control_map_dirty() -> bool {
    let Some((_, terrain_gfx)) = resolve_loaded_terrain_gfx() else {
        return false;
    };
    let dirty_addr = terrain_gfx.wrapping_add(0x27A50) as *mut u8;
    let enabled_addr = terrain_gfx.wrapping_add(0x27A51) as *mut u8;
    // SAFETY: `resolve_loaded_terrain_gfx` verified the retail image, non-null `cTerrainGfx`,
    // and `m_loaded != 0`; `+0x27A50` (`mbControlMapDirty`) and `+0x27A51` (`mbControlMapEnabled`)
    // are the 1-byte control-map refresh flags.
    unsafe {
        std::ptr::write(dirty_addr, 1u8);
        std::ptr::write(enabled_addr, 1u8);
    }
    true
}

/// Read the live Store A terrain raster descriptor and vertical/horizontal scale scalars.
pub(super) fn read_terrain_info() -> Option<super::TerrainInfo> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx()?;
    let raster = resolve_physics_raster(base, terrain_gfx).ok()?;
    let flat_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E87C) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)?;
    let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)?;
    let height_bias =
        read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize).filter(|v| v.is_finite())?;
    let sea_level =
        read_struct::<f32>(terrain_gfx.wrapping_add(0x252C4) as usize).filter(|v| v.is_finite());
    Some(super::TerrainInfo {
        side: raster.side,
        flat_scale,
        max_scale,
        height_bias,
        sea_level,
    })
}

fn validate_height_rect(side: u32, x0: u32, y0: u32, w: u32, h: u32) -> Result<usize, &'static str> {
    if w == 0 || h == 0 {
        return Err("empty-rect");
    }
    if x0.checked_add(w).is_none_or(|x1| x1 > side) || y0.checked_add(h).is_none_or(|y1| y1 > side) {
        return Err("rect-out-of-bounds");
    }
    let count = (w as usize)
        .checked_mul(h as usize)
        .ok_or("rect-overflow")?;
    if count > super::MAX_HEIGHT_RECT_CELLS {
        return Err("rect-too-large");
    }
    Ok(count)
}

/// Read a row-major rectangle of world-space heights (meters) from Store A (`u16` raster).
pub(super) fn read_height_rect(x0: u32, y0: u32, w: u32, h: u32) -> Result<Vec<f32>, &'static str> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let raster = resolve_physics_raster(base, terrain_gfx)?;
    let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("scale-unavailable")?;
    let height_bias = read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize)
        .filter(|v| v.is_finite())
        .ok_or("bias-unavailable")?;
    let count = validate_height_rect(raster.side, x0, y0, w, h)?;

    let mut out = Vec::with_capacity(count);
    for dy in 0..h {
        let row_base = (y0 + dy).wrapping_mul(raster.side);
        for dx in 0..w {
            let idx = row_base.wrapping_add(x0 + dx);
            let addr = raster.data_begin.wrapping_add(idx.wrapping_mul(2)) as usize;
            let word = read_struct::<u16>(addr).ok_or("raster-read-failed")?;
            out.push((word as f32 / 65_535.0) * max_scale + height_bias);
        }
    }
    Ok(out)
}

/// Read a row-major rectangle of original F0 template heights (meters) via retail
/// `cTerrainGfx::PointSampleOriginalHeight` (`0x007E_FDD0`).
pub(super) fn read_original_height_rect(
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> Result<Vec<f32>, &'static str> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let m_regional = read_struct::<u8>(terrain_gfx.wrapping_add(0x27995) as usize).unwrap_or(0) != 0;
    if m_regional {
        return Err("regional-terrain-view");
    }
    let tile_ok =
        read_struct::<i32>(terrain_gfx.wrapping_add(0x27988) as usize).is_some_and(|v| v >= 0);
    let tile_ptr =
        read_struct::<u32>(terrain_gfx.wrapping_add(0x25218) as usize).is_some_and(|v| v != 0);
    if !tile_ok || !tile_ptr {
        return Err("f0-tile-unavailable");
    }
    let raster = resolve_physics_raster(base, terrain_gfx)?;
    let flat_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E87C) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("scale-unavailable")?;
    let count = validate_height_rect(raster.side, x0, y0, w, h)?;

    let point_sample: unsafe extern "thiscall" fn(*mut c_void, *const [f32; 3], *mut f32) -> u8 =
        // SAFETY: `base` is the verified loaded module base for retail `10.3.6.0` and
        // `0x007E_FDD0` is the validated `PointSampleOriginalHeight` offset.
        unsafe { std::mem::transmute(base.wrapping_add(0x007E_FDD0) as usize) };

    let side_f = raster.side as f32;
    let mut out = Vec::with_capacity(count);
    for dy in 0..h {
        let row = y0 + dy;
        let v = (row as f32 + 0.5) / side_f;
        let wy = (v * 2.0 - 1.0) * flat_scale;
        for dx in 0..w {
            let col = x0 + dx;
            let u = (col as f32 + 0.5) / side_f;
            let wx = (u * 2.0 - 1.0) * flat_scale;
            let pos = [wx, wy, 0.0f32];
            let mut sample = 0.0f32;
            // SAFETY: `terrain_gfx` passed `resolve_loaded_terrain_gfx` + F0 tile checks;
            // `pos` and `sample` are valid stack locals.
            let ok = unsafe { point_sample(terrain_gfx as *mut c_void, &pos, &mut sample) };
            if ok == 0 || !sample.is_finite() {
                return Err("f0-sample-failed");
            }
            out.push(sample);
        }
    }
    Ok(out)
}

/// Resolved live ground `cTerrainSurface` eco map (`[surf+0x08]`) and lockable `D3DFMT_L16`
/// eco texture (`[surf+0x0C]`).
pub(super) struct LiveGroundEcoSurface {
    pub terrain_gfx: u32,
    pub eco_map: u32,
    pub max_cell_value: i32,
    pub eco_width: u32,
    pub eco_height: u32,
    pub cells_begin: u32,
    pub d3d_tex: usize,
}

/// Resolve the live ground `GB::cEcoMap` + `IDirect3DTexture9*` (`D3DFMT_L16`) from
/// `cTerrainGfx+0x28` (`cTerrainSurfaceList`) where `[surf+0xA4] != 0`.
pub(super) fn resolve_ground_eco_surface() -> Option<LiveGroundEcoSurface> {
    let (_, terrain_gfx) = resolve_loaded_terrain_gfx()?;
    let list = terrain_gfx.wrapping_add(0x28);
    let begin = read_struct::<u32>(list.wrapping_add(0x10) as usize).unwrap_or(0);
    let end = read_struct::<u32>(list.wrapping_add(0x14) as usize).unwrap_or(0);
    if begin == 0 || end <= begin {
        return None;
    }
    let span = end - begin;
    if span % 4 != 0 || span / 4 > 32 {
        return None;
    }
    for i in 0..(span / 4) {
        let surf = read_struct::<u32>(begin.wrapping_add(i * 4) as usize).unwrap_or(0);
        if surf == 0 {
            continue;
        }
        if read_struct::<u8>(surf.wrapping_add(0xA4) as usize).unwrap_or(0) == 0 {
            continue;
        }
        let eco_map = read_struct::<u32>(surf.wrapping_add(0x08) as usize).unwrap_or(0);
        if eco_map == 0 {
            continue;
        }
        let max_cell_value = read_struct::<i32>(eco_map.wrapping_add(0x04) as usize).unwrap_or(0);
        let eco_width = read_struct::<u32>(eco_map.wrapping_add(0x08) as usize).unwrap_or(0);
        let eco_height = read_struct::<u32>(eco_map.wrapping_add(0x0C) as usize).unwrap_or(0);
        if max_cell_value <= 0
            || !(64..=4096).contains(&eco_width)
            || !eco_width.is_power_of_two()
            || eco_height != eco_width
        {
            continue;
        }
        let cells_begin = read_struct::<u32>(eco_map.wrapping_add(0x10) as usize).unwrap_or(0);
        let cells_end = read_struct::<u32>(eco_map.wrapping_add(0x14) as usize).unwrap_or(0);
        let required_bytes = eco_width.checked_mul(eco_height)?.checked_mul(4)?;
        if cells_begin == 0
            || cells_end < cells_begin
            || (cells_end - cells_begin) < required_bytes
        {
            continue;
        }
        let tex_inst = read_struct::<u32>(surf.wrapping_add(0x0C) as usize).unwrap_or(0);
        if tex_inst == 0 {
            continue;
        }
        let desc = read_struct::<u32>(tex_inst as usize).unwrap_or(0);
        if desc == 0 {
            continue;
        }
        let format = read_struct::<u32>(desc as usize).unwrap_or(0);
        let d3d_tex = read_struct::<u32>(desc.wrapping_add(0x08) as usize).unwrap_or(0) as usize;
        let tex_w = u32::from(read_struct::<u16>(desc.wrapping_add(0x0C) as usize).unwrap_or(0));
        let tex_h = u32::from(read_struct::<u16>(desc.wrapping_add(0x0E) as usize).unwrap_or(0));
        if format == super::D3DFMT_L16
            && d3d_tex != 0
            && tex_w == eco_width
            && tex_h == eco_height
        {
            return Some(LiveGroundEcoSurface {
                terrain_gfx,
                eco_map,
                max_cell_value,
                eco_width,
                eco_height,
                cells_begin,
                d3d_tex,
            });
        }
    }
    None
}

/// Sync a Store A rectangle into the ground `GB::cEcoMap` by box-averaging corresponding cells.
///
/// Updates `mnTotalValue` (`+0x20`) and increments `mnRegionUpdateCount` (`+0x28`), returning the
/// dirty eco-map rectangle `(ex0, ey0, ew, eh)` to upload into `mpEcoTexture`.
fn sync_store_a_rect_to_eco_map(
    raster: &PhysicsRaster,
    eco: &LiveGroundEcoSurface,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let (ex0, ey0, ew, eh) =
        super::map_store_a_rect_to_eco(raster.side, eco.eco_width, x0, y0, w, h)?;
    let store_side = raster.side as usize;
    let eco_w = eco.eco_width as usize;
    let eco_h = eco.eco_height as usize;
    let store_count = store_side.checked_mul(store_side)?;
    let eco_count = eco_w.checked_mul(eco_h)?;

    // SAFETY: `resolve_physics_raster` validated `[data_begin, data_end)` covers `store_count`
    // `u16` samples, and `resolve_ground_eco_surface` validated `[cells_begin, cells_end)` covers
    // `eco_count` `i32` cells.
    let src_words =
        unsafe { std::slice::from_raw_parts(raster.data_begin as *const u16, store_count) };
    let dst_cells =
        unsafe { std::slice::from_raw_parts_mut(eco.cells_begin as *mut i32, eco_count) };

    let mut total_delta: i64 = 0;
    for ey in ey0..(ey0 + eh) {
        let sy0 = ((u64::from(ey) * store_side as u64) / eco_w as u64) as usize;
        let sy1 = (((u64::from(ey + 1) * store_side as u64) + eco_w as u64 - 1) / eco_w as u64)
            .min(store_side as u64) as usize;
        let sy1 = sy1.max(sy0 + 1).min(store_side);
        let dst_row = ey as usize * eco_w;
        for ex in ex0..(ex0 + ew) {
            let sx0 = ((u64::from(ex) * store_side as u64) / eco_w as u64) as usize;
            let sx1 = (((u64::from(ex + 1) * store_side as u64) + eco_w as u64 - 1) / eco_w as u64)
                .min(store_side as u64) as usize;
            let sx1 = sx1.max(sx0 + 1).min(store_side);

            let mut sum: u64 = 0;
            let mut count: u64 = 0;
            for sy in sy0..sy1 {
                let row_base = sy * store_side;
                for sx in sx0..sx1 {
                    sum += u64::from(src_words[row_base + sx]);
                    count += 1;
                }
            }
            let avg = if count > 0 { sum / count } else { 0 };
            let next_val = super::store_a_word_to_eco_cell(avg, eco.max_cell_value);
            let idx = dst_row + ex as usize;
            let prev_val = dst_cells[idx];
            if next_val != prev_val {
                dst_cells[idx] = next_val;
                total_delta += i64::from(next_val) - i64::from(prev_val);
            }
        }
    }

    if total_delta != 0 {
        let total_ptr = eco.eco_map.wrapping_add(0x20) as *mut i64;
        // SAFETY: `eco_map` is a validated live `GB::cEcoMap*`; `+0x20` is `int64_t mnTotalValue`.
        unsafe {
            let prev_total = std::ptr::read_unaligned(total_ptr);
            std::ptr::write_unaligned(total_ptr, prev_total.wrapping_add(total_delta));
        }
    }
    let stamp_ptr = eco.eco_map.wrapping_add(0x28) as *mut u32;
    // SAFETY: `eco_map` is a validated live `GB::cEcoMap*`; `+0x28` is `uint32_t mnRegionUpdateCount`.
    unsafe {
        let prev_stamp = std::ptr::read_unaligned(stamp_ptr);
        std::ptr::write_unaligned(stamp_ptr, prev_stamp.wrapping_add(1));
    }
    Some((ex0, ey0, ew, eh))
}

/// Snapshot the entire ground `GB::cEcoMap` into `D3DFMT_L16` texels matching `SC::cGraphicsMap::Update`.
pub(super) fn snapshot_eco_map_l16(eco: &LiveGroundEcoSurface) -> Option<Vec<u16>> {
    let count = (eco.eco_width as usize).checked_mul(eco.eco_height as usize)?;
    // SAFETY: `resolve_ground_eco_surface` verified `[cells_begin, cells_end)` covers `count` `i32`s.
    let cells = unsafe { std::slice::from_raw_parts(eco.cells_begin as *const i32, count) };
    let mut out = Vec::with_capacity(count);
    for &cell in cells {
        out.push(super::eco_cell_to_l16(cell, eco.max_cell_value));
    }
    Some(out)
}

/// Write a row-major rectangle of world-space heights (meters) into Store A (`u16` raster),
/// sync the corresponding ground `mpEcoMap` cells, queue `mpEcoTexture` upload, and mark the
/// control map dirty so `UpdateHeightMapRel` + `GenerateControlMap` update geometry cleanly.
pub(super) fn write_height_rect(
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    heights: &[f32],
    defer_collision: bool,
) -> Result<usize, &'static str> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let raster = resolve_physics_raster(base, terrain_gfx)?;
    let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("scale-unavailable")?;
    let height_bias = read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize)
        .filter(|v| v.is_finite())
        .ok_or("bias-unavailable")?;
    let count = validate_height_rect(raster.side, x0, y0, w, h)?;
    if heights.len() < count {
        return Err("heights-buffer-too-small");
    }

    let mut written = 0usize;
    for dy in 0..h {
        let row_base = (y0 + dy).wrapping_mul(raster.side);
        for dx in 0..w {
            let z = heights[written];
            if !z.is_finite() {
                return Err("non-finite-height");
            }
            let norm = ((z - height_bias) / max_scale).clamp(0.0, 1.0);
            let word = (norm * 65_535.0).round() as u16;
            let idx = row_base.wrapping_add(x0 + dx);
            let addr = raster.data_begin.wrapping_add(idx.wrapping_mul(2)) as *mut u16;
            // SAFETY: `resolve_physics_raster` verified the retail vtable chain, `side`, and
            // `[data_begin, data_end)` backing span; `validate_height_rect` verified `(x0+dx, y0+dy)`
            // lies strictly within `[0, side) × [0, side)`.
            unsafe {
                std::ptr::write_unaligned(addr, word);
            }
            written += 1;
        }
    }
    if !defer_collision {
        let _ = refresh_scbvh_from_raster(base, &raster);
    }
    if let Some(eco) = resolve_ground_eco_surface()
        && let Some((ex0, ey0, ew, eh)) =
            sync_store_a_rect_to_eco_map(&raster, &eco, x0, y0, w, h)
    {
        super::queue_eco_texture_dirty_rect(terrain_gfx, ex0, ey0, ew, eh);
    }
    let _ = mark_control_map_dirty();
    Ok(written)
}

/// Immediately refresh Bullet `SCBvhHeightField` collision from the live Store A raster.
pub(super) fn flush_collision() -> Result<bool, &'static str> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let raster = resolve_physics_raster(base, terrain_gfx)?;
    Ok(refresh_scbvh_from_raster(base, &raster))
}

/// Restore the entire Store A physics raster from the region template's original F0 height map
/// via retail `cTerrainGfx::PointSampleOriginalHeight` (`0x007E_FDD0`), refresh SCBvh collision,
/// sync the full ground `mpEcoMap`, and queue a full `mpEcoTexture` upload.
pub(super) fn reset_to_original() -> Result<usize, &'static str> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx().ok_or("terrain-not-loaded")?;
    let m_regional = read_struct::<u8>(terrain_gfx.wrapping_add(0x27995) as usize).unwrap_or(0) != 0;
    if m_regional {
        return Err("regional-terrain-view");
    }
    let tile_ok =
        read_struct::<i32>(terrain_gfx.wrapping_add(0x27988) as usize).is_some_and(|v| v >= 0);
    let tile_ptr =
        read_struct::<u32>(terrain_gfx.wrapping_add(0x25218) as usize).is_some_and(|v| v != 0);
    if !tile_ok || !tile_ptr {
        return Err("f0-tile-unavailable");
    }
    let raster = resolve_physics_raster(base, terrain_gfx)?;
    let flat_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E87C) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("scale-unavailable")?;
    let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("scale-unavailable")?;
    let height_bias = read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize)
        .filter(|v| v.is_finite())
        .ok_or("bias-unavailable")?;

    let point_sample: unsafe extern "thiscall" fn(*mut c_void, *const [f32; 3], *mut f32) -> u8 =
        // SAFETY: `base` is the verified loaded module base for retail `10.3.6.0` and
        // `0x007E_FDD0` is the validated `PointSampleOriginalHeight` offset.
        unsafe { std::mem::transmute(base.wrapping_add(0x007E_FDD0) as usize) };

    let side = raster.side;
    let side_f = side as f32;
    let mut written = 0usize;
    for row in 0..side {
        let v = (row as f32 + 0.5) / side_f;
        let wy = (v * 2.0 - 1.0) * flat_scale;
        let row_base = row.wrapping_mul(side);
        for col in 0..side {
            let u = (col as f32 + 0.5) / side_f;
            let wx = (u * 2.0 - 1.0) * flat_scale;
            let pos = [wx, wy, 0.0f32];
            let mut out = 0.0f32;
            // SAFETY: `terrain_gfx` passed `resolve_loaded_terrain_gfx` + F0 tile checks;
            // `pos` and `out` are valid stack locals.
            let ok = unsafe { point_sample(terrain_gfx as *mut c_void, &pos, &mut out) };
            if ok != 0 && out.is_finite() {
                let norm = ((out - height_bias) / max_scale).clamp(0.0, 1.0);
                let word = (norm * 65_535.0).round() as u16;
                let idx = row_base.wrapping_add(col);
                let addr = raster.data_begin.wrapping_add(idx.wrapping_mul(2)) as *mut u16;
                // SAFETY: `resolve_physics_raster` verified `[data_begin, data_end)` covers
                // `side * side` `u16` elements.
                unsafe {
                    std::ptr::write_unaligned(addr, word);
                }
                written += 1;
            }
        }
    }
    if written == 0 {
        return Err("f0-sample-failed");
    }
    let _ = refresh_scbvh_from_raster(base, &raster);
    if let Some(eco) = resolve_ground_eco_surface()
        && let Some((ex0, ey0, ew, eh)) =
            sync_store_a_rect_to_eco_map(&raster, &eco, 0, 0, raster.side, raster.side)
    {
        super::queue_eco_texture_dirty_rect(terrain_gfx, ex0, ey0, ew, eh);
    }
    let _ = mark_control_map_dirty();
    Ok(written)
}

/// Return the Store A physics `u16` raster side when terrain is loaded.
#[allow(dead_code)]
pub(super) fn read_physics_raster_side() -> Option<u32> {
    let (base, terrain_gfx) = resolve_loaded_terrain_gfx()?;
    let sample = probe_physics(base, terrain_gfx, None, None, None, None);
    sample.side
}

pub(super) fn execute_probe(sample: Option<(f32, f32)>) -> LiveHeightProbeSnapshot {
    let Some(base) = main_module_base() else {
        return LiveHeightProbeSnapshot::unavailable("no-main-module");
    };
    if !image_matches(base) {
        return LiveHeightProbeSnapshot::unavailable("image-mismatch");
    }

    let gfx_game = read_struct::<u32>(base.wrapping_add(0x00BE_13F0) as usize).unwrap_or(0);
    let terrain_sys = read_struct::<u32>(base.wrapping_add(0x00BE_13F4) as usize).unwrap_or(0);
    if gfx_game == 0 || terrain_sys == 0 {
        return LiveHeightProbeSnapshot::unavailable("singleton-unavailable");
    }
    let terrain_gfx = read_struct::<u32>(terrain_sys.wrapping_add(0x18) as usize).unwrap_or(0);
    if terrain_gfx == 0 {
        return LiveHeightProbeSnapshot::unavailable("terrain-gfx-unavailable");
    }

    let m_loaded = read_struct::<u8>(terrain_gfx.wrapping_add(0x27990) as usize).unwrap_or(0) != 0;
    let m_regional = read_struct::<u8>(terrain_gfx.wrapping_add(0x27995) as usize).map(|v| v != 0);
    let flat_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E87C) as usize)
        .filter(|v| v.is_finite() && *v > 0.0);
    let max_scale = read_struct::<f32>(base.wrapping_add(0x00C3_E884) as usize)
        .filter(|v| v.is_finite() && *v > 0.0);
    let height_bias =
        read_struct::<f32>(base.wrapping_add(0x00C3_E888) as usize).filter(|v| v.is_finite());

    if !m_loaded {
        return LiveHeightProbeSnapshot {
            available: false,
            terrain_loaded: false,
            regional_terrain_view: m_regional,
            flat_scale,
            max_scale,
            height_bias,
            physics: PhysicsHeightSample {
                available: false,
                side: None,
                height_meters: None,
                reason: Some("terrain-not-loaded"),
            },
            f0_original: F0HeightSample {
                available: false,
                height_meters: None,
                reason: Some("terrain-not-loaded"),
            },
            water_level: WaterLevelSample {
                available: false,
                water_level_meters: None,
                is_underwater_physics: None,
                is_underwater_f0: None,
                reason: Some("terrain-not-loaded"),
            },
            reason: Some("terrain-not-loaded"),
        };
    }

    let water_level_meters =
        read_struct::<f32>(terrain_gfx.wrapping_add(0x252C4) as usize).filter(|v| v.is_finite());

    let physics = probe_physics(
        base,
        terrain_gfx,
        sample,
        flat_scale,
        max_scale,
        height_bias,
    );
    let f0_original = probe_f0(base, terrain_gfx, sample, m_regional, flat_scale);

    let is_underwater_physics = match (physics.height_meters, water_level_meters) {
        (Some(h), Some(w)) => Some(h < w),
        _ => None,
    };
    let is_underwater_f0 = match (f0_original.height_meters, water_level_meters) {
        (Some(h), Some(w)) => Some(h < w),
        _ => None,
    };

    let water_level = match water_level_meters {
        Some(level) => WaterLevelSample {
            available: true,
            water_level_meters: Some(level),
            is_underwater_physics,
            is_underwater_f0,
            reason: None,
        },
        None => WaterLevelSample {
            available: false,
            water_level_meters: None,
            is_underwater_physics,
            is_underwater_f0,
            reason: Some("water-level-unavailable"),
        },
    };

    let available = physics.available || f0_original.available || water_level.available;
    LiveHeightProbeSnapshot {
        available,
        terrain_loaded: true,
        regional_terrain_view: m_regional,
        flat_scale,
        max_scale,
        height_bias,
        physics,
        f0_original,
        water_level,
        reason: if available {
            None
        } else {
            Some("probe-unavailable")
        },
    }
}
