#![forbid(unsafe_code)]

//! Generic multi-mod 3D world overlay registry submitted via Spark's
//! `SC::cBufferDrawerV3C4` inside `SC::cGraphicsGame::DrawLayer` (`0x0BB2_9132`).
//!
//! Renders strictly inside the 3D scene pass alongside retail tools (`cToolPlop::Draw`,
//! `cToolPathPlacer::Draw`, `cToolBulldozer::Draw`), so overlays receive native Depth-of-Field blur
//! and composite underneath all EAWebKit UI panels, drawers, and rollover tooltips.
//!
//! This module owns only generic geometry primitives (`annulus`, `diamond`, `ribbon`, `mesh`)
//! and per-owner lifecycle/budget enforcement. Domain styling (such as brush colors, hardness
//! rings, and falloff curves) lives in `Simoder-Base` and mods.

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

/// Maximum overlay layers allowed per owning mod.
pub const MAX_LAYERS_PER_OWNER: usize = 32;
/// Maximum overlay layers allowed across all active mods combined.
pub const MAX_TOTAL_LAYERS: usize = 128;
/// Maximum geometry primitives allowed inside a single overlay layer.
pub const MAX_PRIMITIVES_PER_LAYER: usize = 32;
/// Minimum segment count accepted for circular annulus primitives.
pub const MIN_SEGMENTS: u16 = 6;
/// Maximum segment count accepted for circular annulus primitives.
pub const MAX_SEGMENTS: u16 = 96;
/// Default segment count matching retail `tCircleResolution = 48`.
pub const DEFAULT_SEGMENTS: u16 = 48;
/// Maximum points accepted inside a single ribbon primitive.
pub const MAX_RIBBON_POINTS: usize = 256;
/// Maximum raw vertices accepted inside a single custom mesh primitive.
pub const MAX_RAW_VERTICES: usize = 2048;
/// Maximum raw triangle indices accepted inside a single custom mesh primitive.
pub const MAX_RAW_INDICES: usize = 6144;

const MIN_RADIUS_METERS: f32 = 0.0;
const MAX_RADIUS_METERS: f32 = 1024.0;
const MIN_LIFT_METERS: f32 = -64.0;
const MAX_LIFT_METERS: f32 = 256.0;
const MIN_RIBBON_WIDTH: f32 = 0.05;
const MAX_RIBBON_WIDTH: f32 = 64.0;

/// Spark `V3F_C4B` vertex layout (`16` bytes: 3D position + `0xAARRGGBB` `D3DCOLOR`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3fC4b {
    /// World-space X coordinate in meters.
    pub x: f32,
    /// World-space Y coordinate in meters.
    pub y: f32,
    /// World-space Z elevation in meters.
    pub z: f32,
    /// Packed `D3DCOLOR` (`0xAARRGGBB`, memory bytes `[B, G, R, A]`).
    pub color: u32,
}

const _: () = assert!(
    std::mem::size_of::<V3fC4b>() == 16,
    "V3fC4b must match Spark V3F_C4B vertex stride (16 bytes)"
);

impl V3fC4b {
    /// Construct one 3D colored vertex.
    pub const fn new(x: f32, y: f32, z: f32, color: u32) -> Self {
        Self { x, y, z, color }
    }
}

/// One indexed 3D triangle-list mesh batch ready for `cBufferDrawerV3C4`.
pub type MeshBatch = (Vec<V3fC4b>, Vec<u16>);

/// Anchor controlling how a layer's local `(x, y)` coordinates map into world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OverlayAnchor {
    /// Track the live raycast terrain cursor position on every rendered frame.
    Cursor,
    /// Fixed world-space XY origin in meters (`[0.0, 0.0]` passes absolute world coordinates).
    World([f32; 2]),
}

/// One generic 3D overlay primitive submitted by a mod or `Simoder-Base`.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayPrimitive {
    /// Double-sided circular ring or filled disc between `inner_radius` and `outer_radius`.
    Annulus {
        /// Inner radius in meters (`0.0..=1024.0`).
        inner_radius: f32,
        /// Outer radius in meters (`0.0..=1024.0`).
        outer_radius: f32,
        /// Packed `0xAARRGGBB` color on the inner edge.
        color_inner: u32,
        /// Packed `0xAARRGGBB` color on the outer edge.
        color_outer: u32,
        /// Tessellation segment count (`6..=96`).
        segments: u16,
        /// Vertical offset in meters above the sampled terrain height or anchor Z.
        lift_meters: f32,
        /// Sample live terrain height under each vertex when `true`.
        conform_to_terrain: bool,
    },
    /// Double-sided diamond marker centered at the layer anchor.
    Diamond {
        /// Half-width in meters from center to each diamond corner.
        half_size: f32,
        /// Packed `0xAARRGGBB` vertex color.
        color: u32,
        /// Vertical offset in meters above the sampled terrain height or anchor Z.
        lift_meters: f32,
        /// Sample live terrain height under the center when `true`.
        conform_to_terrain: bool,
    },
    /// Double-sided quad strip connecting ordered `(x, y)` points relative to the layer anchor.
    Ribbon {
        /// Ordered XY points relative to the layer anchor (up to `MAX_RIBBON_POINTS`).
        points: Vec<[f32; 2]>,
        /// Ribbon width in meters (`0.05..=64.0`).
        width: f32,
        /// Packed `0xAARRGGBB` vertex color.
        color: u32,
        /// Connect the last point back to the first point when `true`.
        closed: bool,
        /// Vertical offset in meters above the sampled terrain height or anchor Z.
        lift_meters: f32,
        /// Sample live terrain height under each vertex when `true`.
        conform_to_terrain: bool,
    },
    /// Custom indexed triangle-list mesh in `V3F_C4B` format.
    Mesh {
        /// Raw vertices (offset by the layer anchor XY, and anchor Z when anchored to `Cursor`).
        vertices: Vec<V3fC4b>,
        /// Triangle indices (length must be a multiple of 3 and every index `< vertices.len()`).
        indices: Vec<u16>,
    },
}

impl OverlayPrimitive {
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    fn needs_terrain_sampler(&self) -> bool {
        match self {
            Self::Annulus {
                conform_to_terrain, ..
            }
            | Self::Diamond {
                conform_to_terrain, ..
            }
            | Self::Ribbon {
                conform_to_terrain, ..
            } => *conform_to_terrain,
            Self::Mesh { .. } => false,
        }
    }
}

/// One named overlay layer owned by a single mod.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayLayer {
    /// Coordinate anchor (`Cursor` or fixed `World([x, y])`).
    pub anchor: OverlayAnchor,
    /// Visibility toggle; hidden layers stay registered without drawing.
    pub visible: bool,
    /// Ordered primitives rendered for this layer.
    pub primitives: Vec<OverlayPrimitive>,
}

static OVERLAY_NON_EMPTY: AtomicBool = AtomicBool::new(false);
static OVERLAY_REGISTRY: Mutex<BTreeMap<(String, String), OverlayLayer>> =
    parking_lot::const_mutex(BTreeMap::new());
static DRAG_CURSOR_OVERRIDE: Mutex<Option<[f32; 3]>> = parking_lot::const_mutex(None);

/// Override the cursor-anchored world position while a mouse drag is captured.
///
/// Pass `None` on button release to resume live `raycast_cursor_world()` queries.
pub fn set_cursor_override(pos: Option<[f32; 3]>) {
    *DRAG_CURSOR_OVERRIDE.lock() = pos;
}

/// Read the active drag cursor override, if any.
#[cfg_attr(not(all(windows, target_arch = "x86", not(test))), allow(dead_code))]
pub fn cursor_override() -> Option<[f32; 3]> {
    *DRAG_CURSOR_OVERRIDE.lock()
}

fn clamp_finite(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn validate_and_sanitize_layer(layer: &mut OverlayLayer) -> Result<(), String> {
    if layer.primitives.len() > MAX_PRIMITIVES_PER_LAYER {
        return Err(format!(
            "world overlay layer exceeds MAX_PRIMITIVES_PER_LAYER ({MAX_PRIMITIVES_PER_LAYER})"
        ));
    }
    if let OverlayAnchor::World([x, y]) = &mut layer.anchor {
        if !x.is_finite() || !y.is_finite() {
            return Err("world overlay anchor coordinates must be finite".into());
        }
    }
    for prim in &mut layer.primitives {
        match prim {
            OverlayPrimitive::Annulus {
                inner_radius,
                outer_radius,
                segments,
                lift_meters,
                ..
            } => {
                *inner_radius = clamp_finite(*inner_radius, MIN_RADIUS_METERS, MAX_RADIUS_METERS, 0.0);
                *outer_radius = clamp_finite(*outer_radius, MIN_RADIUS_METERS, MAX_RADIUS_METERS, 0.0);
                *segments = (*segments).clamp(MIN_SEGMENTS, MAX_SEGMENTS);
                *lift_meters = clamp_finite(*lift_meters, MIN_LIFT_METERS, MAX_LIFT_METERS, 0.35);
            }
            OverlayPrimitive::Diamond {
                half_size,
                lift_meters,
                ..
            } => {
                *half_size = clamp_finite(*half_size, 0.0, MAX_RADIUS_METERS, 0.0);
                *lift_meters = clamp_finite(*lift_meters, MIN_LIFT_METERS, MAX_LIFT_METERS, 0.45);
            }
            OverlayPrimitive::Ribbon {
                points,
                width,
                lift_meters,
                ..
            } => {
                if points.len() > MAX_RIBBON_POINTS {
                    return Err(format!(
                        "world overlay ribbon exceeds MAX_RIBBON_POINTS ({MAX_RIBBON_POINTS})"
                    ));
                }
                for pt in points.iter() {
                    if !pt[0].is_finite() || !pt[1].is_finite() {
                        return Err("world overlay ribbon point coordinates must be finite".into());
                    }
                }
                *width = clamp_finite(*width, MIN_RIBBON_WIDTH, MAX_RIBBON_WIDTH, 1.0);
                *lift_meters = clamp_finite(*lift_meters, MIN_LIFT_METERS, MAX_LIFT_METERS, 0.35);
            }
            OverlayPrimitive::Mesh { vertices, indices } => {
                if vertices.len() > MAX_RAW_VERTICES {
                    return Err(format!(
                        "world overlay mesh exceeds MAX_RAW_VERTICES ({MAX_RAW_VERTICES})"
                    ));
                }
                if indices.len() > MAX_RAW_INDICES {
                    return Err(format!(
                        "world overlay mesh exceeds MAX_RAW_INDICES ({MAX_RAW_INDICES})"
                    ));
                }
                if indices.len() % 3 != 0 {
                    return Err("world overlay mesh index count must be a multiple of 3".into());
                }
                for v in vertices.iter() {
                    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                        return Err("world overlay mesh vertex coordinates must be finite".into());
                    }
                }
                let vert_count = vertices.len();
                if let Some(&bad) = indices.iter().find(|&&idx| usize::from(idx) >= vert_count) {
                    return Err(format!(
                        "world overlay mesh index {bad} out of range for {vert_count} vertices"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Insert or replace an overlay layer for `(owner, layer_id)`.
pub fn upsert_layer(owner: &str, layer_id: &str, mut layer: OverlayLayer) -> Result<(), String> {
    if owner.is_empty() || layer_id.is_empty() {
        return Err("world overlay owner and layer_id must be non-empty".into());
    }
    validate_and_sanitize_layer(&mut layer)?;
    let key = (owner.to_owned(), layer_id.to_owned());
    let mut reg = OVERLAY_REGISTRY.lock();
    if !reg.contains_key(&key) {
        if reg.len() >= MAX_TOTAL_LAYERS {
            return Err(format!(
                "world overlay registry exceeds MAX_TOTAL_LAYERS ({MAX_TOTAL_LAYERS})"
            ));
        }
        let owner_count = reg.keys().filter(|(o, _)| o == owner).count();
        if owner_count >= MAX_LAYERS_PER_OWNER {
            return Err(format!(
                "owner '{owner}' exceeds MAX_LAYERS_PER_OWNER ({MAX_LAYERS_PER_OWNER})"
            ));
        }
    }
    reg.insert(key, layer);
    let any_visible = reg.values().any(|l| l.visible && !l.primitives.is_empty());
    OVERLAY_NON_EMPTY.store(any_visible, Ordering::Release);
    Ok(())
}

/// Remove a single overlay layer owned by `owner`. Returns `true` when it existed.
pub fn remove_layer(owner: &str, layer_id: &str) -> bool {
    let mut reg = OVERLAY_REGISTRY.lock();
    let removed = reg.remove(&(owner.to_owned(), layer_id.to_owned())).is_some();
    if removed {
        let any_visible = reg.values().any(|l| l.visible && !l.primitives.is_empty());
        OVERLAY_NON_EMPTY.store(any_visible, Ordering::Release);
    }
    removed
}

/// Remove every overlay layer owned by `owner`. Returns the number of removed layers.
pub fn clear_owner(owner: &str) -> usize {
    let mut reg = OVERLAY_REGISTRY.lock();
    let before = reg.len();
    reg.retain(|(o, _), _| o != owner);
    let removed = before - reg.len();
    if removed > 0 {
        let any_visible = reg.values().any(|l| l.visible && !l.primitives.is_empty());
        OVERLAY_NON_EMPTY.store(any_visible, Ordering::Release);
    }
    removed
}

/// Clear every overlay layer across all owners.
pub fn clear_all() {
    let mut reg = OVERLAY_REGISTRY.lock();
    reg.clear();
    OVERLAY_NON_EMPTY.store(false, Ordering::Release);
}

/// Lock-free check used on the `cGraphicsGame::DrawLayer` hot path.
pub fn has_active_layers() -> bool {
    OVERLAY_NON_EMPTY.load(Ordering::Acquire)
}

fn build_annulus(
    center: [f32; 3],
    r_inner: f32,
    r_outer: f32,
    color_inner: u32,
    color_outer: u32,
    segments: u16,
    lift: f32,
    conform: bool,
    sample_height: &impl Fn(f32, f32) -> f32,
) -> Option<MeshBatch> {
    if r_outer <= r_inner || ((color_inner >> 24) == 0 && (color_outer >> 24) == 0) {
        return None;
    }
    let segs = usize::from(segments.clamp(MIN_SEGMENTS, MAX_SEGMENTS));
    let mut verts = Vec::with_capacity(segs * 2);
    let mut indices = Vec::with_capacity(segs * 12);

    for i in 0..segs {
        let angle = (i as f32) * (TAU / segs as f32);
        let (sa, ca) = angle.sin_cos();

        let ix = center[0] + ca * r_inner;
        let iy = center[1] + sa * r_inner;
        let iz = if conform {
            sample_height(ix, iy) + lift
        } else {
            center[2] + lift
        };
        verts.push(V3fC4b::new(ix, iy, iz, color_inner));

        let ox = center[0] + ca * r_outer;
        let oy = center[1] + sa * r_outer;
        let oz = if conform {
            sample_height(ox, oy) + lift
        } else {
            center[2] + lift
        };
        verts.push(V3fC4b::new(ox, oy, oz, color_outer));
    }

    for i in 0..segs {
        let next = (i + 1) % segs;
        let ii = (i * 2) as u16;
        let oi = ii + 1;
        let in_ = (next * 2) as u16;
        let on = in_ + 1;
        indices.extend_from_slice(&[oi, on, ii, ii, on, in_]);
        indices.extend_from_slice(&[oi, ii, on, ii, in_, on]);
    }
    Some((verts, indices))
}

fn build_diamond(
    center: [f32; 3],
    half_size: f32,
    color: u32,
    lift: f32,
    conform: bool,
    sample_height: &impl Fn(f32, f32) -> f32,
) -> Option<MeshBatch> {
    if half_size <= 0.0 || (color >> 24) == 0 {
        return None;
    }
    let z = if conform {
        sample_height(center[0], center[1]) + lift
    } else {
        center[2] + lift
    };
    let verts = vec![
        V3fC4b::new(center[0], center[1] + half_size, z, color),
        V3fC4b::new(center[0] + half_size, center[1], z, color),
        V3fC4b::new(center[0], center[1] - half_size, z, color),
        V3fC4b::new(center[0] - half_size, center[1], z, color),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2];
    Some((verts, indices))
}

fn build_ribbon(
    center: [f32; 3],
    points: &[[f32; 2]],
    width: f32,
    color: u32,
    closed: bool,
    lift: f32,
    conform: bool,
    sample_height: &impl Fn(f32, f32) -> f32,
) -> Option<MeshBatch> {
    if points.len() < 2 || width <= 0.0 || (color >> 24) == 0 {
        return None;
    }
    let seg_count = if closed {
        points.len()
    } else {
        points.len() - 1
    };
    let half_w = width * 0.5;
    let mut verts = Vec::with_capacity(seg_count * 4);
    let mut indices = Vec::with_capacity(seg_count * 12);

    for i in 0..seg_count {
        let p0 = points[i];
        let p1 = points[(i + 1) % points.len()];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-5 {
            continue;
        }
        let nx = (-dy / len) * half_w;
        let ny = (dx / len) * half_w;

        let base = verts.len() as u16;
        let corners = [
            [center[0] + p0[0] + nx, center[1] + p0[1] + ny],
            [center[0] + p0[0] - nx, center[1] + p0[1] - ny],
            [center[0] + p1[0] - nx, center[1] + p1[1] - ny],
            [center[0] + p1[0] + nx, center[1] + p1[1] + ny],
        ];
        for [wx, wy] in corners {
            let wz = if conform {
                sample_height(wx, wy) + lift
            } else {
                center[2] + lift
            };
            verts.push(V3fC4b::new(wx, wy, wz, color));
        }
        indices.extend_from_slice(&[
            base,
            base + 1,
            base + 2,
            base,
            base + 2,
            base + 3,
            base,
            base + 2,
            base + 1,
            base,
            base + 3,
            base + 2,
        ]);
    }
    (!indices.is_empty()).then_some((verts, indices))
}

/// Build all `V3F_C4B` batches for a single overlay layer at `center`.
pub fn build_layer_batches(
    layer: &OverlayLayer,
    center: [f32; 3],
    sample_height: impl Fn(f32, f32) -> f32,
) -> Vec<MeshBatch> {
    if !layer.visible {
        return Vec::new();
    }
    let mut batches = Vec::with_capacity(layer.primitives.len());
    for prim in &layer.primitives {
        match prim {
            OverlayPrimitive::Annulus {
                inner_radius,
                outer_radius,
                color_inner,
                color_outer,
                segments,
                lift_meters,
                conform_to_terrain,
            } => {
                if let Some(batch) = build_annulus(
                    center,
                    *inner_radius,
                    *outer_radius,
                    *color_inner,
                    *color_outer,
                    *segments,
                    *lift_meters,
                    *conform_to_terrain,
                    &sample_height,
                ) {
                    batches.push(batch);
                }
            }
            OverlayPrimitive::Diamond {
                half_size,
                color,
                lift_meters,
                conform_to_terrain,
            } => {
                if let Some(batch) = build_diamond(
                    center,
                    *half_size,
                    *color,
                    *lift_meters,
                    *conform_to_terrain,
                    &sample_height,
                ) {
                    batches.push(batch);
                }
            }
            OverlayPrimitive::Ribbon {
                points,
                width,
                color,
                closed,
                lift_meters,
                conform_to_terrain,
            } => {
                if let Some(batch) = build_ribbon(
                    center,
                    points,
                    *width,
                    *color,
                    *closed,
                    *lift_meters,
                    *conform_to_terrain,
                    &sample_height,
                ) {
                    batches.push(batch);
                }
            }
            OverlayPrimitive::Mesh { vertices, indices } => {
                if !vertices.is_empty() && !indices.is_empty() {
                    let z_offset = match layer.anchor {
                        OverlayAnchor::Cursor => center[2],
                        OverlayAnchor::World(_) => 0.0,
                    };
                    let shifted = vertices
                        .iter()
                        .map(|v| V3fC4b::new(v.x + center[0], v.y + center[1], v.z + z_offset, v.color))
                        .collect();
                    batches.push((shifted, indices.clone()));
                }
            }
        }
    }
    batches
}

/// Submit all visible overlay layers inside `SC::cGraphicsGame::DrawLayer` for layer `0x0BB2_9132`.
#[cfg(all(windows, target_arch = "x86", not(test)))]
pub fn render_in_tool_layer(viewers: usize, stats: usize) {
    if !has_active_layers() {
        return;
    }
    let layers: Vec<OverlayLayer> = {
        let reg = OVERLAY_REGISTRY.lock();
        reg.values()
            .filter(|l| l.visible && !l.primitives.is_empty())
            .cloned()
            .collect()
    };
    if layers.is_empty() {
        return;
    }
    let needs_cursor = layers
        .iter()
        .any(|l| matches!(l.anchor, OverlayAnchor::Cursor));
    let cursor_center = if needs_cursor {
        cursor_override().or_else(super::live_x86::raycast_cursor_world)
    } else {
        None
    };
    let needs_sampler = layers
        .iter()
        .any(|l| l.primitives.iter().any(OverlayPrimitive::needs_terrain_sampler));
    let sampler = if needs_sampler {
        super::live_x86::PhysicsHeightSampler::acquire()
    } else {
        None
    };

    let mut batches = Vec::new();
    for layer in &layers {
        let center = match layer.anchor {
            OverlayAnchor::Cursor => match cursor_center {
                Some(c) => c,
                None => continue,
            },
            OverlayAnchor::World([wx, wy]) => [wx, wy, 0.0],
        };
        let layer_batches = build_layer_batches(layer, center, |wx, wy| {
            sampler
                .as_ref()
                .and_then(|s| s.sample(wx, wy))
                .unwrap_or(center[2])
        });
        batches.extend(layer_batches);
    }
    if batches.is_empty() {
        return;
    }
    let refs: Vec<(&[V3fC4b], &[u16])> = batches
        .iter()
        .map(|(v, i)| (v.as_slice(), i.as_slice()))
        .collect();
    let _ = super::live_x86::draw_v3c4_batches(viewers, stats, &refs);
}

/// Non-x86 / test stub for [`render_in_tool_layer`].
#[cfg(not(all(windows, target_arch = "x86", not(test))))]
pub fn render_in_tool_layer(_viewers: usize, _stats: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3fc4b_layout_is_16_bytes() {
        assert_eq!(std::mem::size_of::<V3fC4b>(), 16);
    }

    #[test]
    fn annulus_and_diamond_batches_conform_to_terrain() {
        let layer = OverlayLayer {
            anchor: OverlayAnchor::Cursor,
            visible: true,
            primitives: vec![
                OverlayPrimitive::Annulus {
                    inner_radius: 10.0,
                    outer_radius: 20.0,
                    color_inner: 0xFF_22_C5_5E,
                    color_outer: 0xFF_22_C5_5E,
                    segments: 12,
                    lift_meters: 0.5,
                    conform_to_terrain: true,
                },
                OverlayPrimitive::Diamond {
                    half_size: 2.0,
                    color: 0xFF_FF_FF_FF,
                    lift_meters: 1.0,
                    conform_to_terrain: true,
                },
            ],
        };
        let batches = build_layer_batches(&layer, [100.0, 200.0, 0.0], |wx, _wy| wx * 0.1);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].0.len(), 24);
        assert_eq!(batches[0].1.len(), 144);
        assert!((batches[0].0[0].z - (110.0 * 0.1 + 0.5)).abs() < 1e-4);
        assert_eq!(batches[1].0.len(), 4);
        assert_eq!(batches[1].1.len(), 12);
        assert!((batches[1].0[0].z - (100.0 * 0.1 + 1.0)).abs() < 1e-4);
    }

    #[test]
    fn ribbon_open_and_closed_emit_expected_geometry() {
        let open = OverlayLayer {
            anchor: OverlayAnchor::World([0.0, 0.0]),
            visible: true,
            primitives: vec![OverlayPrimitive::Ribbon {
                points: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                width: 2.0,
                color: 0xFF_FF_00_00,
                closed: false,
                lift_meters: 0.25,
                conform_to_terrain: false,
            }],
        };
        let open_batches = build_layer_batches(&open, [0.0, 0.0, 5.0], |_, _| 99.0);
        assert_eq!(open_batches.len(), 1);
        assert_eq!(open_batches[0].0.len(), 8);
        assert_eq!(open_batches[0].1.len(), 24);
        assert!((open_batches[0].0[0].z - 5.25).abs() < 1e-4);

        let closed = OverlayLayer {
            anchor: OverlayAnchor::World([0.0, 0.0]),
            visible: true,
            primitives: vec![OverlayPrimitive::Ribbon {
                points: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                width: 2.0,
                color: 0xFF_00_FF_00,
                closed: true,
                lift_meters: 0.25,
                conform_to_terrain: false,
            }],
        };
        let closed_batches = build_layer_batches(&closed, [0.0, 0.0, 0.0], |_, _| 0.0);
        assert_eq!(closed_batches[0].0.len(), 12);
        assert_eq!(closed_batches[0].1.len(), 36);
    }

    #[test]
    fn raw_mesh_rejects_out_of_bounds_indices() {
        let bad = OverlayLayer {
            anchor: OverlayAnchor::World([0.0, 0.0]),
            visible: true,
            primitives: vec![OverlayPrimitive::Mesh {
                vertices: vec![V3fC4b::new(0.0, 0.0, 0.0, 0xFF_FF_FF_FF)],
                indices: vec![0, 1, 2],
            }],
        };
        assert!(upsert_layer("test.mesh", "bad", bad).is_err());
    }

    #[test]
    fn registry_isolates_owners_and_clears_on_revoke() {
        let layer = |color| OverlayLayer {
            anchor: OverlayAnchor::Cursor,
            visible: true,
            primitives: vec![OverlayPrimitive::Diamond {
                half_size: 1.0,
                color,
                lift_meters: 0.5,
                conform_to_terrain: true,
            }],
        };
        upsert_layer("test.owner_a", "l1", layer(0xFF_FF_00_00)).unwrap();
        upsert_layer("test.owner_b", "l1", layer(0xFF_00_FF_00)).unwrap();
        assert!(has_active_layers());
        assert_eq!(clear_owner("test.owner_a"), 1);
        assert!(!remove_layer("test.owner_a", "l1"));
        assert!(remove_layer("test.owner_b", "l1"));
    }

    #[test]
    fn registry_enforces_layer_and_primitive_caps() {
        let too_many_prims = OverlayLayer {
            anchor: OverlayAnchor::Cursor,
            visible: true,
            primitives: (0..=MAX_PRIMITIVES_PER_LAYER)
                .map(|_| OverlayPrimitive::Diamond {
                    half_size: 1.0,
                    color: 0xFF_FF_FF_FF,
                    lift_meters: 0.5,
                    conform_to_terrain: true,
                })
                .collect(),
        };
        assert!(upsert_layer("test.caps", "overflow", too_many_prims).is_err());

        for i in 0..MAX_LAYERS_PER_OWNER {
            let layer = OverlayLayer {
                anchor: OverlayAnchor::Cursor,
                visible: false,
                primitives: Vec::new(),
            };
            upsert_layer("test.caps", &format!("l{i}"), layer).unwrap();
        }
        let extra = OverlayLayer {
            anchor: OverlayAnchor::Cursor,
            visible: false,
            primitives: Vec::new(),
        };
        assert!(upsert_layer("test.caps", "extra", extra).is_err());
        assert_eq!(clear_owner("test.caps"), MAX_LAYERS_PER_OWNER);
    }
}
