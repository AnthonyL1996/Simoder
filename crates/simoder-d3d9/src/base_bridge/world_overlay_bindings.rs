#![forbid(unsafe_code)]

//! Host-private `__simoder_base.worldOverlay` Luau bindings backed by
//! [`crate::region_engine::height_probe::world_overlay`].

use mlua::{Lua, Table, Value};

use crate::region_engine::height_probe::world_overlay::{
    DEFAULT_SEGMENTS, OverlayAnchor, OverlayLayer, OverlayPrimitive, V3fC4b, clear_all,
    clear_owner, remove_layer, upsert_layer,
};

fn parse_anchor(tbl: &Table) -> mlua::Result<OverlayAnchor> {
    match tbl.get::<Value>("anchor")? {
        Value::Nil => Ok(OverlayAnchor::Cursor),
        Value::String(s) if s.to_str().is_ok_and(|t| t == "cursor") => Ok(OverlayAnchor::Cursor),
        Value::Table(pos) => {
            let x: f64 = pos.get("x")?;
            let y: f64 = pos.get("y")?;
            Ok(OverlayAnchor::World([x as f32, y as f32]))
        }
        _ => Err(mlua::Error::runtime(
            "worldOverlay: anchor must be 'cursor' or { x = number, y = number }",
        )),
    }
}

fn parse_primitive(tbl: &Table) -> mlua::Result<OverlayPrimitive> {
    let kind: String = tbl.get("kind")?;
    match kind.as_str() {
        "annulus" => Ok(OverlayPrimitive::Annulus {
            inner_radius: tbl.get::<Option<f64>>("innerRadius")?.unwrap_or(0.0) as f32,
            outer_radius: tbl.get::<f64>("outerRadius")? as f32,
            color_inner: tbl.get::<u32>("colorInner")?,
            color_outer: tbl
                .get::<Option<u32>>("colorOuter")?
                .unwrap_or(tbl.get::<u32>("colorInner")?),
            segments: tbl
                .get::<Option<u32>>("segments")?
                .unwrap_or(u32::from(DEFAULT_SEGMENTS)) as u16,
            lift_meters: tbl.get::<Option<f64>>("liftMeters")?.unwrap_or(0.35) as f32,
            conform_to_terrain: tbl.get::<Option<bool>>("conformToTerrain")?.unwrap_or(true),
        }),
        "diamond" => Ok(OverlayPrimitive::Diamond {
            half_size: tbl.get::<f64>("halfSize")? as f32,
            color: tbl.get::<u32>("color")?,
            lift_meters: tbl.get::<Option<f64>>("liftMeters")?.unwrap_or(0.45) as f32,
            conform_to_terrain: tbl.get::<Option<bool>>("conformToTerrain")?.unwrap_or(true),
        }),
        "ribbon" => {
            let pts_tbl: Table = tbl.get("points")?;
            let len = pts_tbl.raw_len();
            let mut points = Vec::with_capacity(len);
            for i in 1..=len {
                let p: Table = pts_tbl.raw_get(i)?;
                let x: f64 = p.get("x")?;
                let y: f64 = p.get("y")?;
                points.push([x as f32, y as f32]);
            }
            Ok(OverlayPrimitive::Ribbon {
                points,
                width: tbl.get::<Option<f64>>("width")?.unwrap_or(1.0) as f32,
                color: tbl.get::<u32>("color")?,
                closed: tbl.get::<Option<bool>>("closed")?.unwrap_or(false),
                lift_meters: tbl.get::<Option<f64>>("liftMeters")?.unwrap_or(0.35) as f32,
                conform_to_terrain: tbl.get::<Option<bool>>("conformToTerrain")?.unwrap_or(true),
            })
        }
        "mesh" => {
            let verts_tbl: Table = tbl.get("vertices")?;
            let vlen = verts_tbl.raw_len();
            let mut vertices = Vec::with_capacity(vlen);
            for i in 1..=vlen {
                let v: Table = verts_tbl.raw_get(i)?;
                vertices.push(V3fC4b::new(
                    v.get::<f64>("x")? as f32,
                    v.get::<f64>("y")? as f32,
                    v.get::<f64>("z")? as f32,
                    v.get::<u32>("color")?,
                ));
            }
            let idx_tbl: Table = tbl.get("indices")?;
            let ilen = idx_tbl.raw_len();
            let mut indices = Vec::with_capacity(ilen);
            for i in 1..=ilen {
                let raw: u32 = idx_tbl.raw_get(i)?;
                let idx = u16::try_from(raw)
                    .map_err(|_| mlua::Error::runtime("worldOverlay: mesh index exceeds u16"))?;
                indices.push(idx);
            }
            Ok(OverlayPrimitive::Mesh { vertices, indices })
        }
        other => Err(mlua::Error::runtime(format!(
            "worldOverlay: unknown primitive kind '{other}'"
        ))),
    }
}

fn parse_layer(spec: &Table) -> mlua::Result<OverlayLayer> {
    let anchor = parse_anchor(spec)?;
    let visible = spec.get::<Option<bool>>("visible")?.unwrap_or(true);
    let mut primitives = Vec::new();
    if let Value::Table(prims_tbl) = spec.get::<Value>("primitives")? {
        let len = prims_tbl.raw_len();
        primitives.reserve(len);
        for i in 1..=len {
            let item: Table = prims_tbl.raw_get(i)?;
            primitives.push(parse_primitive(&item)?);
        }
    }
    Ok(OverlayLayer {
        anchor,
        visible,
        primitives,
    })
}

/// Build the frozen host-private `__simoder_base.worldOverlay` table.
pub(super) fn build_host_world_overlay_table(lua: &Lua) -> Result<Table, String> {
    let tbl = lua.create_table().map_err(|e| e.to_string())?;
    tbl.set("version", 1u32).map_err(|e| e.to_string())?;
    tbl.set(
        "upsert",
        lua.create_function(|_, (owner, layer_id, spec): (String, String, Table)| {
            let layer = parse_layer(&spec)?;
            match upsert_layer(&owner, &layer_id, layer) {
                Ok(()) => Ok((true, Option::<String>::None)),
                Err(err) => Ok((false, Some(err))),
            }
        })
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set(
        "remove",
        lua.create_function(|_, (owner, layer_id): (String, String)| {
            Ok(remove_layer(&owner, &layer_id))
        })
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set(
        "clearOwner",
        lua.create_function(|_, owner: String| Ok(clear_owner(&owner)))
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set(
        "clearAll",
        lua.create_function(|_, ()| {
            clear_all();
            Ok(())
        })
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set_readonly(true);
    Ok(tbl)
}
