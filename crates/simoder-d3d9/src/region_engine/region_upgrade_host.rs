#![forbid(unsafe_code)]

//! Thin host RPC bridge for the general region reload / upgrade flow (Gitea #191).
//!
//! All diffing, backup, ledger persistence, and EGB patching live in
//! [`simoder_mods::schema4::region_upgrade`] and [`simoder_formats::region_city_state`]. This
//! module only:
//! - caches the baseline synthesized city states recorded when Schema 4 mods mount,
//! - enforces the allowed game-phase guard (`main_menu` and `region_view`; refuses `city_view`),
//! - resolves the target numeric save directory under [`super::save_root::simcity_save_root`], and
//! - returns JSON payloads suitable for `Simoder-Base` and `Simoder-DevTools-MCP`.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::PathBuf;
use std::sync::OnceLock;

use flate2::read::GzDecoder;
use parking_lot::Mutex;
use serde_json::{Value, json};
use simoder_formats::region_city_state::{
    MAX_RESIZED_STATE_BYTES, load_region_upgrade_ledger,
};
use simoder_mods::schema4::MountedRegion;
use simoder_mods::schema4::region_upgrade::{
    FullResetConsent, RegionUpgradeOptions, apply_region_full_reset, apply_region_upgrade,
    plan_region_upgrade,
};

/// Cached synthesized baseline for one mounted Schema 4 region.
#[derive(Debug, Clone)]
pub struct CachedRegionBaseline {
    /// Owning mod identifier.
    pub mod_id: String,
    /// Region name/template within the mod.
    pub region_name: String,
    /// SHA-256 hex digest of the validated mod source tree.
    pub source_digest: String,
    /// Map of `site_uid -> (city_name, decompressed_state_bytes)`.
    pub city_states: BTreeMap<u32, (String, Vec<u8>)>,
}

static BASELINES: OnceLock<Mutex<BTreeMap<String, CachedRegionBaseline>>> = OnceLock::new();

fn baselines() -> &'static Mutex<BTreeMap<String, CachedRegionBaseline>> {
    BASELINES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn baseline_key(mod_id: &str, region_name: &str) -> String {
    format!("{mod_id}:{region_name}")
}

/// Record one mounted Schema 4 region's synthesized city states for later upgrade previews/applies.
///
/// Called from the region declaration loader after `prepare_schema4_mods` succeeds; ignores any
/// state that fails gzip decompression or exceeds [`MAX_RESIZED_STATE_BYTES`].
pub fn record_mounted_baseline(mounted: &MountedRegion) {
    let mut city_states = BTreeMap::new();
    for city in &mounted.cities {
        let Some(state) = mounted
            .states
            .iter()
            .find(|s| s.city.as_deref() == Some(city.city.as_str()))
        else {
            continue;
        };
        if let Ok(decompressed) = decompress_bounded(&state.packed) {
            city_states.insert(city.city_uid, (city.city.clone(), decompressed));
        }
    }
    // Also record the regional site-0 state (`city: None`) so Tier R2 `0x98222E38..3F` pair markers
    // are upgraded alongside city states.
    if let Some(site0) = mounted.states.iter().find(|s| s.city.is_none())
        && let Ok(decompressed) = decompress_bounded(&site0.packed)
    {
        city_states.insert(0, ("__region_site_0__".to_owned(), decompressed));
    }
    if city_states.is_empty() {
        return;
    }
    let key = baseline_key(&mounted.mod_id, &mounted.region_id);
    baselines().lock().insert(
        key,
        CachedRegionBaseline {
            mod_id: mounted.mod_id.clone(),
            region_name: mounted.region_id.clone(),
            source_digest: mounted.cache_key.source_digest.clone(),
            city_states,
        },
    );
}

/// List all mounted regions whose synthesized baselines are cached in this session.
pub fn list_cached_baselines() -> Vec<(String, String, String, usize)> {
    baselines()
        .lock()
        .values()
        .map(|entry| {
            (
                entry.mod_id.clone(),
                entry.region_name.clone(),
                entry.source_digest.clone(),
                entry.city_states.len(),
            )
        })
        .collect()
}

/// Check whether `phase` permits disk-level region upgrade writes.
///
/// Allowed: `"main_menu"` and `"region_view"`. Refused: `"city_view"` and any unknown value.
pub fn is_upgrade_phase_allowed(phase: &str) -> bool {
    matches!(phase, "main_menu" | "region_view")
}

/// Handle a `region-upgrade` RPC request (`status`, `dry-run`, `apply`, or `full-reset`).
///
/// # Errors
///
/// Returns a concise error string if the game phase is disallowed, the save root or baseline is
/// missing, consent is missing for `full-reset`, or the upgrade engine refuses the operation.
pub fn handle_region_upgrade(
    action: &str,
    phase: &str,
    save_region_id: Option<u32>,
    mod_id: Option<&str>,
    region_name: Option<&str>,
    apply_deposit_masks: Option<bool>,
    confirm_full_reset: bool,
    reason: Option<&str>,
) -> Result<Value, String> {
    if action == "status" {
        return Ok(region_upgrade_status(save_region_id));
    }

    if !is_upgrade_phase_allowed(phase) {
        return Err(format!(
            "region-upgrade action '{action}' is only allowed in main_menu or region_view (got '{phase}')"
        ));
    }

    let region_id = save_region_id
        .ok_or_else(|| "region-upgrade requires saveRegionId".to_owned())?;
    let region_dir = resolve_region_save_dir(region_id)?;
    let (resolved_mod, resolved_region) = match (
        mod_id.filter(|s| !s.is_empty()),
        region_name.filter(|s| !s.is_empty()),
    ) {
        (Some(m), Some(r)) => (m.to_owned(), r.to_owned()),
        _ => resolve_baseline_for_save_dir(&region_dir, region_id)?,
    };
    let baseline = baselines()
        .lock()
        .get(&baseline_key(&resolved_mod, &resolved_region))
        .cloned()
        .ok_or_else(|| {
            format!("no cached Schema 4 baseline for '{resolved_mod}:{resolved_region}'")
        })?;

    match action {
        "dry-run" => {
            let plan = plan_region_upgrade(
                &region_dir,
                &baseline.mod_id,
                &baseline.region_name,
                &baseline.source_digest,
                &baseline.city_states,
            )
            .map_err(|err| err.to_string())?;
            serde_json::to_value(&plan).map_err(|err| err.to_string())
        }
        "apply" => {
            let plan = plan_region_upgrade(
                &region_dir,
                &baseline.mod_id,
                &baseline.region_name,
                &baseline.source_digest,
                &baseline.city_states,
            )
            .map_err(|err| err.to_string())?;
            let result = apply_region_upgrade(
                &region_dir,
                &plan,
                &baseline.city_states,
                &RegionUpgradeOptions {
                    apply_deposit_masks,
                },
            )
            .map_err(|err| err.to_string())?;
            let mut value = serde_json::to_value(&result).map_err(|err| err.to_string())?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert(
                    "reenterRequired".to_owned(),
                    Value::Bool(phase == "region_view"),
                );
            }
            Ok(value)
        }
        "full-reset" => {
            let consent = FullResetConsent {
                confirmed: confirm_full_reset,
                reason: reason.unwrap_or("explicit user full reset").to_owned(),
            };
            let result = apply_region_full_reset(
                &region_dir,
                &baseline.mod_id,
                &baseline.region_name,
                &baseline.source_digest,
                &baseline.city_states,
                &consent,
            )
            .map_err(|err| err.to_string())?;
            let mut value = serde_json::to_value(&result).map_err(|err| err.to_string())?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert(
                    "reenterRequired".to_owned(),
                    Value::Bool(phase == "region_view"),
                );
            }
            Ok(value)
        }
        _ => Err(format!(
            "unknown region-upgrade action '{action}' (expected status, dry-run, apply, or full-reset)"
        )),
    }
}

/// Build a read-only status snapshot of cached baselines and optional save-region ledger metadata.
fn region_upgrade_status(save_region_id: Option<u32>) -> Value {
    let cached: Vec<Value> = list_cached_baselines()
        .into_iter()
        .map(|(mod_id, region_name, source_digest, city_count)| {
            json!({
                "modId": mod_id,
                "regionName": region_name,
                "sourceDigest": source_digest,
                "cityCount": city_count,
            })
        })
        .collect();

    let ledger_opt = save_region_id
        .and_then(|id| resolve_region_save_dir(id).ok())
        .and_then(|dir| load_region_upgrade_ledger(&dir).ok().flatten());
    let ledger = ledger_opt.as_ref().and_then(|l| serde_json::to_value(l).ok());

    let region_status = if let Some(ref l) = ledger_opt {
        let key = baseline_key(&l.mod_id, &l.region_name);
        match baselines().lock().get(&key) {
            None => "missing-mod",
            Some(base) => {
                if l.synthesis_version
                    < simoder_mods::schema4::region_upgrade::REGION_UPGRADE_SYNTHESIS_VERSION
                    || l.source_digest != base.source_digest
                    || l.schema_contract
                        != simoder_mods::schema4::region_upgrade::REGION_UPGRADE_SCHEMA_CONTRACT
                {
                    "outdated"
                } else {
                    "ok"
                }
            }
        }
    } else if let Some(id) = save_region_id {
        if let Ok(dir) = resolve_region_save_dir(id) {
            if resolve_baseline_for_save_dir(&dir, id).is_ok() {
                "outdated"
            } else {
                "ok"
            }
        } else {
            "ok"
        }
    } else {
        "ok"
    };

    json!({
        "availableBaselines": cached,
        "saveRegionId": save_region_id,
        "status": region_status,
        "ledger": ledger,
    })
}

/// Resolve `(mod_id, region_name)` for a saved region directory using its sidecar ledger or
/// matching saved city-slot directory UIDs against cached Schema 4 baselines.
fn resolve_baseline_for_save_dir(
    region_dir: &std::path::Path,
    region_id: u32,
) -> Result<(String, String), String> {
    if let Ok(Some(ledger)) = load_region_upgrade_ledger(region_dir) {
        return Ok((ledger.mod_id, ledger.region_name));
    }
    let mut saved_uids = std::collections::BTreeSet::new();
    if let Ok(entries) = std::fs::read_dir(region_dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir()
                && let Some(uid) = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.parse::<u32>().ok())
                && uid != 0
            {
                saved_uids.insert(uid);
            }
        }
    }
    let guard = baselines().lock();
    let mut best: Option<(usize, String, String)> = None;
    for entry in guard.values() {
        let overlap = entry
            .city_states
            .keys()
            .filter(|uid| saved_uids.contains(uid))
            .count();
        if overlap > 0 && best.as_ref().is_none_or(|(b, _, _)| overlap > *b) {
            best = Some((overlap, entry.mod_id.clone(), entry.region_name.clone()));
        }
    }
    best.map(|(_, m, r)| (m, r)).ok_or_else(|| {
        format!("could not match save region '{region_id}' to a cached Schema 4 baseline")
    })
}

/// Resolve `<Documents>\SimCity\Games\<accountHash>\<region_id>`.
fn resolve_region_save_dir(region_id: u32) -> Result<PathBuf, String> {
    let save_root = super::save_root::simcity_save_root()
        .ok_or_else(|| "SimCity save root is unavailable in this session".to_owned())?;
    let dir = save_root.join(region_id.to_string());
    if !dir.is_dir() {
        return Err(format!("save region directory '{region_id}' does not exist"));
    }
    Ok(dir)
}

/// Decompress gzip bytes up to [`MAX_RESIZED_STATE_BYTES`].
fn decompress_bounded(packed: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    let mut out = Vec::new();
    let limit = MAX_RESIZED_STATE_BYTES as u64;
    GzDecoder::new(packed)
        .take(limit + 1)
        .read_to_end(&mut out)?;
    if out.len() > MAX_RESIZED_STATE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "decompressed state exceeds size bound",
        ));
    }
    Ok(out)
}
