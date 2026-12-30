#![forbid(unsafe_code)]

//! Non-destructive and opt-in Full-Reset region reload / upgrade engine (Gitea #191).
//!
//! Compares saved `<region_save_dir>/<site_uid>/state_file_*.egb` files and the per-region
//! sidecar ledger ([`simoder_formats::region_city_state::REGION_UPGRADE_LEDGER_FILE`]) against a
//! freshly synthesized Schema 4 baseline:
//!
//! - **Safe additive changes**: missing trade-link units (`0x4109A3C8..CF`), missing `CityBox`
//!   (`0xEAD38A03`), Great-Works proxies/links (`0x32324E80`, `0x8C214A11`), remote
//!   road/rail/boat/air proxies (`0xA70FD2CA`, `0xA30B4F58`, `0xB9426ECA`, `0xC069767C`) and region
//!   pair markers (`0x98222E38..3F`) are appended via [`simoder_formats::region_city_state::append_unit_records`]
//!   without touching player roads, zones, buildings, or `EcoPathSet` bytes.
//! - **Highway junction**: a saved city without a junction (`0xCDC29DB0`) stays without one. The
//!   junction belongs with a road portal at a new place, and moving units in a played city is not
//!   proven to load. Only a full reset or a new region gives such a city its junction.
//! - **Older trade links**: when a missing link would repeat the id or the target of a link that a
//!   saved city already has, the whole region keeps its links: no city gets new ones and the region
//!   gets no new pair markers. One city must not hold two links of one type or two links to one
//!   city, and both cities of a pair must use the same link id.
//! - **Great Works links**: a city saved with Great-Works links (`0x8C214A11`) keeps exactly those and gets
//!   no second one, because removing units from a played city is not proven to load. Only a full
//!   reset or a new region links it to another Great Work.
//! - **Deposit masks**: coal/ore/oil/water maps ([`DEPOSIT_MAP_IDS`]) are tracked as opt-in
//!   changes whose default is `true` for fresh/unplayed cities and `false` for played cities.
//! - **Blocking changes**: dimension changes (for example `4 km -> 8 km`) or missing/unreadable
//!   save frames are surfaced as [`ChangeSeverity::Blocking`] and never silently overwritten.
//! - **Backup & safety**: every write path rejects symlinks/reparse points via
//!   [`reject_reparse_or_symlink`], creates a timestamped backup under `.simoder-backups/<unix_ms>/`
//!   before modifying any file, and writes outputs atomically via [`write_atomic`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use simoder_formats::region_city_state::{
    CityStateError, DEPOSIT_MAP_IDS, MAX_RESIZED_STATE_BYTES, REGION_UPGRADE_LEDGER_VERSION,
    RegionCityLedgerEntry, RegionUpgradeLedger, UnitRecordSlice, append_unit_connections, append_unit_records_with_remap, city_state_layout,
    connected_slots, extract_raw_unit_records, load_region_upgrade_ledger, patch_deposit_maps,
    save_region_upgrade_ledger, state_map_sides, state_next_uid,
};
use simoder_formats::symbol_dictionary::{
    REGION_UNIT_CITY_BOX_ID, REGION_UNIT_GREAT_WORK_LINK_ID, REGION_UNIT_GREAT_WORK_PROXY_ID,
    REGION_UNIT_HIGHWAY_JUNCTION_ID, REGION_UNIT_PAIR_MARKER_IDS, REGION_UNIT_PLOT_ANCHOR_ID,
    REGION_UNIT_PORTAL_IDS, REGION_UNIT_TRADE_LINK_IDS, is_pair_marker_unit_id as is_pair_marker,
    is_trade_link_unit_id as is_trade_link,
};
use simoder_formats::{FormatError, reject_reparse_or_symlink, write_atomic};
use thiserror::Error;

/// Current Schema 4 synthesis revision emitted by this build (`4` = XOR trade-link
/// ids, pair markers for every connected pair, highway junction; `5` = one Great Work per city).
pub const REGION_UPGRADE_SYNTHESIS_VERSION: u32 = 5;

/// Contract string stored in the region upgrade sidecar ledger.
pub const REGION_UPGRADE_SCHEMA_CONTRACT: &str = "schema4.v1";

/// Subdirectory inside `<region_save_dir>/` holding timestamped pre-upgrade backups.
pub const REGION_UPGRADE_BACKUP_DIR: &str = ".simoder-backups";

/// Unit property ID bin key carrying the target city or Great-Works site UID.
const SITE_UID_BIN_KEY: u32 = 0x29BF_E583;

/// Unit property IDs that are safe to append additively into an existing city or region state.
const ADDITIVE_UNIT_IDS: [u32; 21] = [
    REGION_UNIT_TRADE_LINK_IDS[0],
    REGION_UNIT_TRADE_LINK_IDS[1],
    REGION_UNIT_TRADE_LINK_IDS[2],
    REGION_UNIT_TRADE_LINK_IDS[3],
    REGION_UNIT_TRADE_LINK_IDS[4],
    REGION_UNIT_TRADE_LINK_IDS[5],
    REGION_UNIT_TRADE_LINK_IDS[6],
    REGION_UNIT_CITY_BOX_ID,
    REGION_UNIT_GREAT_WORK_PROXY_ID,
    REGION_UNIT_GREAT_WORK_LINK_ID,
    REGION_UNIT_PORTAL_IDS[0],
    REGION_UNIT_PORTAL_IDS[1],
    REGION_UNIT_PORTAL_IDS[2],
    REGION_UNIT_PORTAL_IDS[3],
    REGION_UNIT_PAIR_MARKER_IDS[0],
    REGION_UNIT_PAIR_MARKER_IDS[1],
    REGION_UNIT_PAIR_MARKER_IDS[2],
    REGION_UNIT_PAIR_MARKER_IDS[3],
    REGION_UNIT_PAIR_MARKER_IDS[4],
    REGION_UNIT_PAIR_MARKER_IDS[5],
    REGION_UNIT_PAIR_MARKER_IDS[6],
];

/// Highway-junction unit id (`0xCDC29DB0`); never appended to already-saved cities.
const HIGHWAY_JUNCTION_ID: u32 = REGION_UNIT_HIGHWAY_JUNCTION_ID;

/// Region plot-anchor id; an anchor's uid is its city's site uid.
const PLOT_ANCHOR_ID: u32 = REGION_UNIT_PLOT_ANCHOR_ID;

/// Every unit id that connects to a city's portal hub or trade links: road, rail, boat and air.
const PORTAL_IDS: [u32; 4] = REGION_UNIT_PORTAL_IDS;

/// Classification of one planned change in a region upgrade dry-run preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeSeverity {
    /// Non-destructive change that preserves player buildings, roads, and zones.
    Safe,
    /// Incompatible change that cannot be applied non-destructively (requires Full Reset).
    Blocking,
}

/// One human-readable item in a [`RegionUpgradePlan`] dry-run preview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedChange {
    /// Whether this change is safe to apply automatically or blocks the upgrade.
    pub severity: ChangeSeverity,
    /// Affected city site UID, or `None` for region-wide items.
    pub city_uid: Option<u32>,
    /// Stable machine-readable category key.
    pub kind: String,
    /// Concise summary suitable for UI preview or MCP output.
    pub summary: String,
}

/// Per-city diff computed by [`plan_region_upgrade`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CityUpgradePlan {
    /// City site UID inside the region save directory.
    pub site_uid: u32,
    /// Human-readable city name from the Schema 4 declaration.
    pub city_name: String,
    /// Newest saved `state_file_*.egb` filename observed for this city.
    pub state_file: String,
    /// City environment group ID.
    pub environment: u32,
    /// EcoMap side length in the saved city state.
    pub saved_eco_side: u32,
    /// EcoMap side length in the synthesized baseline.
    pub baseline_eco_side: u32,
    /// Heuristic: `true` when the city appears freshly created / unplayed.
    pub is_fresh: bool,
    /// Default toggle value for applying deposit masks (`is_fresh`).
    pub default_apply_deposits: bool,
    /// Unit property IDs missing from the saved state that will be appended additively.
    pub missing_unit_ids: Vec<u32>,
    /// Deposit EcoMap property IDs that differ from the baseline.
    pub deposit_maps_differ: Vec<u32>,
    /// Non-empty when this city cannot be upgraded non-destructively.
    pub blocking_reasons: Vec<String>,
}

/// Complete dry-run upgrade plan for one saved region directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionUpgradePlan {
    /// Owning mod identifier.
    pub mod_id: String,
    /// Region name/template within the mod.
    pub region_name: String,
    /// Current source-tree SHA-256 digest.
    pub current_source_digest: String,
    /// Previous source-tree digest from the sidecar ledger, if present.
    pub ledger_source_digest: Option<String>,
    /// Previous synthesis version from the sidecar ledger, if present.
    pub ledger_synthesis_version: Option<u32>,
    /// Whether the region is considered outdated relative to the current baseline.
    pub is_stale: bool,
    /// All safe non-destructive changes discovered.
    pub safe_changes: Vec<PlannedChange>,
    /// All blocking incompatibilities discovered.
    pub blocking_changes: Vec<PlannedChange>,
    /// Per-city plan entries sorted by `site_uid`.
    pub cities: Vec<CityUpgradePlan>,
}

/// Options controlling how [`apply_region_upgrade`] executes a plan.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionUpgradeOptions {
    /// Explicit override for deposit-mask patching; `None` uses each city's `default_apply_deposits`.
    pub apply_deposit_masks: Option<bool>,
}

/// Explicit confirmation payload required for destructive [`apply_region_full_reset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FullResetConsent {
    /// Must be `true` for the destructive reset to proceed.
    pub confirmed: bool,
    /// Short audit reason recorded for the reset.
    pub reason: String,
}

/// Summary returned after applying an upgrade or full reset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionUpgradeResult {
    /// Backup directory name created under `<region_save_dir>/.simoder-backups/`.
    pub backup_dir: String,
    /// City site UIDs whose save files were modified.
    pub patched_cities: Vec<u32>,
    /// Total number of additive unit records appended across all patched cities.
    pub appended_units_total: usize,
    /// Total number of deposit EcoMap layers replaced across all patched cities.
    pub replaced_deposit_maps_total: usize,
    /// Updated sidecar migration ledger written to disk.
    pub ledger: RegionUpgradeLedger,
}

/// Errors returned by region upgrade planning, backup, or patching operations.
#[derive(Debug, Error)]
pub enum RegionUpgradeError {
    /// Filesystem or gzip I/O error.
    #[error("region upgrade I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Sidecar ledger or persistence format error.
    #[error("region upgrade format error: {0}")]
    Format(#[from] FormatError),
    /// EcoGame state framing or validation error.
    #[error("region upgrade city state error: {0}")]
    CityState(#[from] CityStateError),
    /// Non-destructive upgrade was refused because blocking incompatibilities exist.
    #[error("region upgrade blocked by {count} incompatible change(s)")]
    Blocked {
        /// Number of blocking changes present in the plan.
        count: usize,
    },
    /// Destructive full reset was called without explicit confirmation.
    #[error("full reset requires explicit confirmation")]
    ConsentRequired,
    /// Decompressed state exceeded [`MAX_RESIZED_STATE_BYTES`].
    #[error("state exceeds the {limit} byte bound")]
    StateTooLarge {
        /// Maximum allowed decompressed byte count.
        limit: usize,
    },
}

/// Build a dry-run [`RegionUpgradePlan`] comparing saved city states against synthesized baselines.
///
/// `baseline_city_states` maps each city's `site_uid` to `(city_name, decompressed_egb_bytes)`.
/// The planner never writes to disk.
///
/// # Errors
///
/// Returns [`RegionUpgradeError`] if the region directory or ledger fails symlink/format checks
/// or if a baseline state cannot be parsed.
pub fn plan_region_upgrade(
    region_save_dir: &Path,
    mod_id: &str,
    region_name: &str,
    source_digest: &str,
    baseline_city_states: &BTreeMap<u32, (String, Vec<u8>)>,
) -> Result<RegionUpgradePlan, RegionUpgradeError> {
    reject_reparse_or_symlink(region_save_dir)?;
    let ledger = load_region_upgrade_ledger(region_save_dir)?;
    let ledger_source_digest = ledger.as_ref().map(|l| l.source_digest.clone());
    let ledger_synthesis_version = ledger.as_ref().map(|l| l.synthesis_version);

    let mut is_stale = match &ledger {
        None => true,
        Some(l) => {
            l.synthesis_version < REGION_UPGRADE_SYNTHESIS_VERSION
                || l.source_digest != source_digest
                || l.schema_contract != REGION_UPGRADE_SCHEMA_CONTRACT
        }
    };

    let mut safe_changes = Vec::new();
    let mut blocking_changes = Vec::new();
    let mut cities = Vec::new();
    let mut keep_older_links = false;
    let mut missing_junction_cities: Vec<(u32, String)> = Vec::new();
    let mut other_great_work_cities: Vec<(u32, String)> = Vec::new();

    for (&site_uid, (city_name, baseline_bytes)) in baseline_city_states {
        let base_layout = city_state_layout(baseline_bytes)?;
        let base_eco_side = base_layout.first_map_side.unwrap_or(0);
        let city_dir = region_save_dir.join(site_uid.to_string());
        if !city_dir.is_dir() {
            continue;
        }
        reject_reparse_or_symlink(&city_dir)?;
        let Some(state_file) = newest_state_file(&city_dir)? else {
            continue;
        };
        let state_path = city_dir.join(&state_file);
        reject_reparse_or_symlink(&state_path)?;
        let saved_bytes = match read_gzip_state(&state_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                let reason = format!("unreadable saved state '{state_file}': {err}");
                blocking_changes.push(PlannedChange {
                    severity: ChangeSeverity::Blocking,
                    city_uid: Some(site_uid),
                    kind: "unreadable-state".to_owned(),
                    summary: reason.clone(),
                });
                cities.push(CityUpgradePlan {
                    site_uid,
                    city_name: city_name.clone(),
                    state_file,
                    environment: base_layout.environment,
                    saved_eco_side: 0,
                    baseline_eco_side: base_eco_side,
                    is_fresh: false,
                    default_apply_deposits: false,
                    missing_unit_ids: Vec::new(),
                    deposit_maps_differ: Vec::new(),
                    blocking_reasons: vec![reason],
                });
                is_stale = true;
                continue;
            }
        };

        let saved_layout = city_state_layout(&saved_bytes)?;
        let saved_eco_side = saved_layout.first_map_side.unwrap_or(0);
        let mut blocking_reasons = Vec::new();
        if saved_eco_side != base_eco_side {
            let reason = format!(
                "city '{city_name}' ({site_uid}) eco_side mismatch: saved {saved_eco_side} vs baseline {base_eco_side}"
            );
            blocking_changes.push(PlannedChange {
                severity: ChangeSeverity::Blocking,
                city_uid: Some(site_uid),
                kind: "dimension-mismatch".to_owned(),
                summary: reason.clone(),
            });
            blocking_reasons.push(reason);
            is_stale = true;
        }

        let (missing_units, matched) = if blocking_reasons.is_empty() {
            let diff = find_missing_additive_units(&saved_bytes, baseline_bytes)?;
            if !keep_older_links
                && repeats_saved_trade_unit(&saved_bytes, baseline_bytes, &diff.missing)?
            {
                keep_older_links = true;
            }
            if site_uid != 0
                && !extract_raw_unit_records(&saved_bytes)?
                    .iter()
                    .any(|unit| unit.id == HIGHWAY_JUNCTION_ID)
                && extract_raw_unit_records(baseline_bytes)?
                    .iter()
                    .any(|unit| unit.id == HIGHWAY_JUNCTION_ID)
            {
                missing_junction_cities.push((site_uid, city_name.clone()));
            }
            if site_uid != 0 {
                let saved_works = great_work_link_sites(&saved_bytes)?;
                if !saved_works.is_empty() && saved_works != great_work_link_sites(baseline_bytes)? {
                    other_great_work_cities.push((site_uid, city_name.clone()));
                }
            }
            (diff.missing, diff.slot_remap)
        } else {
            (Vec::new(), BTreeMap::new())
        };
        let is_fresh = site_uid != 0 && is_city_fresh(&saved_bytes, &matched);
        let missing_unit_ids: Vec<u32> = missing_units.iter().map(|(id, _)| *id).collect();

        let deposit_maps_differ = if site_uid != 0 && blocking_reasons.is_empty() {
            diff_deposit_maps(&saved_bytes, baseline_bytes)?
        } else {
            Vec::new()
        };
        if !deposit_maps_differ.is_empty() {
            if is_fresh {
                is_stale = true;
            }
            safe_changes.push(PlannedChange {
                severity: ChangeSeverity::Safe,
                city_uid: Some(site_uid),
                kind: "deposit-masks-available".to_owned(),
                summary: format!(
                    "city '{city_name}' ({site_uid}): {} deposit layer(s) differ (default={})",
                    deposit_maps_differ.len(),
                    if is_fresh { "apply" } else { "keep-saved" }
                ),
            });
        }

        cities.push(CityUpgradePlan {
            site_uid,
            city_name: city_name.clone(),
            state_file,
            environment: saved_layout.environment,
            saved_eco_side,
            baseline_eco_side: base_eco_side,
            is_fresh,
            default_apply_deposits: is_fresh,
            missing_unit_ids,
            deposit_maps_differ,
            blocking_reasons,
        });
    }

    if keep_older_links {
        for city in &mut cities {
            city.missing_unit_ids.retain(|id| {
                !is_trade_link(*id) && !is_pair_marker(*id) && !PORTAL_IDS.contains(id)
            });
        }
        safe_changes.push(PlannedChange {
            severity: ChangeSeverity::Safe,
            city_uid: None,
            kind: "older-trade-links-kept".to_owned(),
            summary: "older trade links clash with v4 XOR ids; existing links and pair markers are kept (full reset required to migrate links)".to_owned(),
        });
    }
    for (site_uid, city_name) in missing_junction_cities {
        safe_changes.push(PlannedChange {
            severity: ChangeSeverity::Safe,
            city_uid: Some(site_uid),
            kind: "highway-junction-requires-full-reset".to_owned(),
            summary: format!(
                "city '{city_name}' ({site_uid}): missing highway junction (0xCDC29DB0); adding it to a saved city requires a full reset"
            ),
        });
    }
    for (site_uid, city_name) in other_great_work_cities {
        safe_changes.push(PlannedChange {
            severity: ChangeSeverity::Safe,
            city_uid: Some(site_uid),
            kind: "great-works-links-require-full-reset".to_owned(),
            summary: format!(
                "city '{city_name}' ({site_uid}): the save links it to other Great Works than this version of the map does, and only the first link opens; changing that requires a full reset"
            ),
        });
    }
    for city in &cities {
        if !city.missing_unit_ids.is_empty() {
            is_stale = true;
            safe_changes.push(PlannedChange {
                severity: ChangeSeverity::Safe,
                city_uid: Some(city.site_uid),
                kind: "append-missing-units".to_owned(),
                summary: format!(
                    "city '{}' ({}): append {} missing link/proxy unit(s)",
                    city.city_name,
                    city.site_uid,
                    city.missing_unit_ids.len()
                ),
            });
        }
    }

    Ok(RegionUpgradePlan {
        mod_id: mod_id.to_owned(),
        region_name: region_name.to_owned(),
        current_source_digest: source_digest.to_owned(),
        ledger_source_digest,
        ledger_synthesis_version,
        is_stale,
        safe_changes,
        blocking_changes,
        cities,
    })
}

/// Apply all safe non-destructive changes from `plan` after creating a timestamped backup.
///
/// Refuses to run when `plan.blocking_changes` is non-empty. Every modified file is backed up to
/// `<region_save_dir>/.simoder-backups/<unix_ms>/<site_uid>/<state_file>` before any atomic write
/// takes place.
///
/// # Errors
///
/// Returns [`RegionUpgradeError::Blocked`] if blocking incompatibilities remain, or I/O, format,
/// or city-state errors if backup or patching fails.
pub fn apply_region_upgrade(
    region_save_dir: &Path,
    plan: &RegionUpgradePlan,
    baseline_city_states: &BTreeMap<u32, (String, Vec<u8>)>,
    options: &RegionUpgradeOptions,
) -> Result<RegionUpgradeResult, RegionUpgradeError> {
    if !plan.blocking_changes.is_empty() {
        return Err(RegionUpgradeError::Blocked {
            count: plan.blocking_changes.len(),
        });
    }
    reject_reparse_or_symlink(region_save_dir)?;

    let ts_ms = current_unix_ms();
    let backup_name = ts_ms.to_string();
    let backup_root = region_save_dir.join(REGION_UPGRADE_BACKUP_DIR).join(&backup_name);
    let mut patched_cities = Vec::new();
    let mut appended_units_total = 0usize;
    let mut replaced_deposit_maps_total = 0usize;
    let mut ledger_cities = Vec::with_capacity(plan.cities.len());

    // Prepare patched buffers in memory before writing anything, backing up originals first.
    let mut staged: Vec<(u32, PathBuf, PathBuf, Vec<u8>, bool)> = Vec::new();
    for city in &plan.cities {
        let Some((_, baseline_bytes)) = baseline_city_states.get(&city.site_uid) else {
            continue;
        };
        let state_path = region_save_dir.join(city.site_uid.to_string()).join(&city.state_file);
        reject_reparse_or_symlink(&state_path)?;
        let saved_bytes = read_gzip_state(&state_path)?;

        let apply_deposits = options
            .apply_deposit_masks
            .unwrap_or(city.default_apply_deposits);
        let diff = find_missing_additive_units(&saved_bytes, baseline_bytes)?;
        let mut missing_units = diff.missing;
        let slot_remap = diff.slot_remap;
        // The plan may hold units back (older trade links), so apply only what it lists.
        missing_units.retain(|(id, _)| city.missing_unit_ids.contains(id));
        let mut working = saved_bytes;
        let mut modified = false;

        if !missing_units.is_empty() {
            let mut raw_records: Vec<Vec<u8>> = missing_units.into_iter().map(|(_, r)| r).collect();
            assign_free_uids(&working, &mut raw_records)?;
            let patched =
                append_unit_records_with_remap(&working, &raw_records, None, &slot_remap)?;
            appended_units_total += patched.appended_count;
            let back_links =
                missing_back_links(baseline_bytes, &raw_records, &slot_remap, &patched.bytes)?;
            working = if back_links.is_empty() {
                patched.bytes
            } else {
                append_unit_connections(&patched.bytes, &back_links)?
            };
            modified = true;
        }

        let mut deposits_applied = false;
        if apply_deposits && !city.deposit_maps_differ.is_empty() {
            let patched = patch_deposit_maps(&working, baseline_bytes, &DEPOSIT_MAP_IDS)?;
            if !patched.replaced_map_ids.is_empty() {
                replaced_deposit_maps_total += patched.replaced_map_ids.len();
                working = patched.bytes;
                modified = true;
                deposits_applied = true;
            }
        }

        if modified {
            let backup_path = backup_root.join(city.site_uid.to_string()).join(&city.state_file);
            staged.push((city.site_uid, state_path, backup_path, working, deposits_applied));
        }

        ledger_cities.push(RegionCityLedgerEntry {
            site_uid: city.site_uid,
            environment: city.environment,
            eco_side: city.baseline_eco_side,
            deposit_masks_applied: deposits_applied,
        });
    }

    // Phase 1: backup every original file before touching any live save.
    for (_, state_path, backup_path, _, _) in &staged {
        let original = fs::read(state_path)?;
        write_atomic(backup_path, &original)?;
    }

    // Phase 2: atomically write every patched gzip state.
    for (site_uid, state_path, _, new_bytes, _) in staged {
        let packed = compress_gzip_state(&new_bytes)?;
        write_atomic(&state_path, &packed)?;
        patched_cities.push(site_uid);
    }

    let incomplete = plan.safe_changes.iter().any(|change| {
        matches!(
            change.kind.as_str(),
            "older-trade-links-kept"
                | "highway-junction-requires-full-reset"
                | "great-works-links-require-full-reset"
        )
    });
    let synthesis_version = if incomplete {
        plan.ledger_synthesis_version
            .unwrap_or(0)
            .min(REGION_UPGRADE_SYNTHESIS_VERSION - 1)
    } else {
        REGION_UPGRADE_SYNTHESIS_VERSION
    };
    let ledger = RegionUpgradeLedger {
        version: REGION_UPGRADE_LEDGER_VERSION,
        mod_id: plan.mod_id.clone(),
        region_name: plan.region_name.clone(),
        synthesis_version,
        source_digest: plan.current_source_digest.clone(),
        schema_contract: REGION_UPGRADE_SCHEMA_CONTRACT.to_owned(),
        updated_unix_ms: ts_ms,
        cities: ledger_cities,
    };
    save_region_upgrade_ledger(region_save_dir, &ledger)?;

    Ok(RegionUpgradeResult {
        backup_dir: backup_name,
        patched_cities,
        appended_units_total,
        replaced_deposit_maps_total,
        ledger,
    })
}

/// Destructively reset every city save in `region_save_dir` to the synthesized baseline.
///
/// Requires explicit confirmation (`consent.confirmed == true`), backs up every existing city save
/// under `.simoder-backups/<unix_ms>/`, and writes the fresh baseline gzip atomically.
///
/// # Errors
///
/// Returns [`RegionUpgradeError::ConsentRequired`] if `consent.confirmed` is `false`, or I/O,
/// format, or city-state errors.
pub fn apply_region_full_reset(
    region_save_dir: &Path,
    mod_id: &str,
    region_name: &str,
    source_digest: &str,
    baseline_city_states: &BTreeMap<u32, (String, Vec<u8>)>,
    consent: &FullResetConsent,
) -> Result<RegionUpgradeResult, RegionUpgradeError> {
    if !consent.confirmed {
        return Err(RegionUpgradeError::ConsentRequired);
    }
    reject_reparse_or_symlink(region_save_dir)?;

    let ts_ms = current_unix_ms();
    let backup_name = ts_ms.to_string();
    let backup_root = region_save_dir.join(REGION_UPGRADE_BACKUP_DIR).join(&backup_name);
    let mut patched_cities = Vec::new();
    let mut ledger_cities = Vec::new();

    for (&site_uid, (_, baseline_bytes)) in baseline_city_states {
        let layout = city_state_layout(baseline_bytes)?;
        let city_dir = region_save_dir.join(site_uid.to_string());
        if city_dir.is_dir() {
            reject_reparse_or_symlink(&city_dir)?;
            if let Some(existing_name) = newest_state_file(&city_dir)? {
                let existing_path = city_dir.join(&existing_name);
                reject_reparse_or_symlink(&existing_path)?;
                let original = fs::read(&existing_path)?;
                write_atomic(&backup_root.join(site_uid.to_string()).join(&existing_name), &original)?;
                let packed = compress_gzip_state(baseline_bytes)?;
                write_atomic(&existing_path, &packed)?;
            } else {
                let packed = compress_gzip_state(baseline_bytes)?;
                write_atomic(&city_dir.join(format!("state_file_0_{ts_ms}.egb")), &packed)?;
            }
        } else {
            let packed = compress_gzip_state(baseline_bytes)?;
            write_atomic(&city_dir.join(format!("state_file_0_{ts_ms}.egb")), &packed)?;
        }
        patched_cities.push(site_uid);
        ledger_cities.push(RegionCityLedgerEntry {
            site_uid,
            environment: layout.environment,
            eco_side: layout.first_map_side.unwrap_or(0),
            deposit_masks_applied: true,
        });
    }

    let ledger = RegionUpgradeLedger {
        version: REGION_UPGRADE_LEDGER_VERSION,
        mod_id: mod_id.to_owned(),
        region_name: region_name.to_owned(),
        synthesis_version: REGION_UPGRADE_SYNTHESIS_VERSION,
        source_digest: source_digest.to_owned(),
        schema_contract: REGION_UPGRADE_SCHEMA_CONTRACT.to_owned(),
        updated_unix_ms: ts_ms,
        cities: ledger_cities,
    };
    save_region_upgrade_ledger(region_save_dir, &ledger)?;

    Ok(RegionUpgradeResult {
        backup_dir: backup_name,
        patched_cities,
        appended_units_total: 0,
        replaced_deposit_maps_total: 0,
        ledger,
    })
}

/// Deduplication key matching saved units against baseline units:
/// - Site-bound units (carrying `0x29BFE583`) match by `(id, Some(site_uid), None)`.
/// - Region plot anchors and `0x98222E38..3F` pair markers match by `(id, Some(city_uid), None)`,
///   where a marker's city is the anchor it connects to first. A city has one marker per id, so a
///   city that moved on the map keeps its units.
/// - Portals and proxies ([`PORTAL_IDS`]) and all other units match by
///   `(id, None, Some(quantized_map_xy))`: the game rewrites a portal's site bin during play, and
///   remote proxies must not collide with the local portal.
type UnitMatchKey = (u32, Option<i32>, Option<[i32; 2]>);

/// Missing additive records and the `baseline_slot -> saved_slot` map for shared units.
struct MissingAdditiveUnits {
    missing: Vec<(u32, Vec<u8>)>,
    slot_remap: BTreeMap<u32, u32>,
}

fn unit_match_key(raw: &[u8], id: u32, anchor_uids: &BTreeMap<u32, u32>) -> UnitMatchKey {
    if id == PLOT_ANCHOR_ID || is_pair_marker(id) {
        let city_uid = if id == PLOT_ANCHOR_ID {
            read_uid(raw)
        } else {
            connected_slots(raw)
                .ok()
                .and_then(|slots| slots.iter().find_map(|slot| anchor_uids.get(slot).copied()))
        };
        if let Some(city_uid) = city_uid.and_then(|uid| i32::try_from(uid).ok()) {
            return (id, Some(city_uid), None);
        }
    }
    let site_uid = extract_site_uid_bin(raw);
    if site_uid.is_some() && !PORTAL_IDS.contains(&id) {
        return (id, site_uid, None);
    }
    (id, None, extract_quantized_map_xy(raw))
}

/// Extract normalized `map_x, map_y` floats (offset `20..28`) quantized to `1e-3`.
fn extract_quantized_map_xy(raw: &[u8]) -> Option<[i32; 2]> {
    let x_bytes = raw.get(20..24)?;
    let y_bytes = raw.get(24..28)?;
    let x = f32::from_be_bytes([x_bytes[0], x_bytes[1], x_bytes[2], x_bytes[3]]);
    let y = f32::from_be_bytes([y_bytes[0], y_bytes[1], y_bytes[2], y_bytes[3]]);
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([(x * 1000.0).round() as i32, (y * 1000.0).round() as i32])
}

/// Map `slot -> uid` for plot-anchor (`0x8C9C3F0F`) records only.
fn anchor_uids_by_slot(units: &[UnitRecordSlice]) -> BTreeMap<u32, u32> {
    units
        .iter()
        .filter(|unit| unit.id == PLOT_ANCHOR_ID)
        .map(|unit| (unit.slot, unit.uid))
        .collect()
}

/// Find additive unit records present in `baseline` whose [`UnitMatchKey`] is absent in
/// `saved`, and build a `baseline_slot -> saved_slot` remap table for shared records so appended
/// units' `connections[]` point at the real target slots.
fn find_missing_additive_units(
    saved: &[u8],
    baseline: &[u8],
) -> Result<MissingAdditiveUnits, CityStateError> {
    let saved_units = extract_raw_unit_records(saved)?;
    let saved_anchors = anchor_uids_by_slot(&saved_units);
    let mut existing_by_key: BTreeMap<UnitMatchKey, u32> = BTreeMap::new();
    let mut saved_ids_by_slot: BTreeMap<u32, u32> = BTreeMap::new();
    let mut saved_conns_by_slot: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for u in &saved_units {
        existing_by_key.insert(unit_match_key(&u.raw, u.id, &saved_anchors), u.slot);
        saved_ids_by_slot.insert(u.slot, u.id);
        saved_conns_by_slot.insert(u.slot, connected_slots(&u.raw)?);
    }

    let baseline_units = extract_raw_unit_records(baseline)?;
    let baseline_anchors = anchor_uids_by_slot(&baseline_units);
    let mut missing = Vec::new();
    let mut slot_remap = BTreeMap::new();
    for u in baseline_units {
        let key = unit_match_key(&u.raw, u.id, &baseline_anchors);
        if let Some(&saved_slot) = existing_by_key.get(&key) {
            slot_remap.insert(u.slot, saved_slot);
            continue;
        }
        if u.id == REGION_UNIT_GREAT_WORK_LINK_ID && saved_ids_by_slot.values().any(|&id| id == u.id) {
            continue; // a city has one Great-Works link at most
        }
        if ADDITIVE_UNIT_IDS.contains(&u.id) {
            missing.push((u.slot, u.id, u.raw));
        }
    }
    // Portals belong to a trade link. If the save already has that link AND that link already
    // connects to a portal of the same id (even at an older position), reuse that saved portal
    // instead of duplicating it. If the saved link lacks that portal id (for example an existing
    // Tier C2 link that only has boat/air), keep it so apply_region_upgrade appends and wires it.
    // For a legacy save whose single road portal is disconnected from a missing link, keep that
    // sole saved road portal rather than appending a second one.
    let mut kept = Vec::with_capacity(missing.len());
    for (baseline_slot, id, raw) in missing {
        if PORTAL_IDS.contains(&id) {
            let baseline_links = connected_slots(&raw)?;
            let matched_saved_link = baseline_links
                .iter()
                .find_map(|slot| slot_remap.get(slot).copied());
            if let Some(saved_link_slot) = matched_saved_link
                && let Some(existing_portal_slot) = saved_conns_by_slot
                    .get(&saved_link_slot)
                    .and_then(|conns| {
                        conns
                            .iter()
                            .copied()
                            .find(|&conn_slot| saved_ids_by_slot.get(&conn_slot) == Some(&id))
                    })
            {
                slot_remap.insert(baseline_slot, existing_portal_slot);
                continue;
            }
            if matched_saved_link.is_none() && id == PORTAL_IDS[0] {
                let mut portals = saved_units.iter().filter(|s| s.id == id);
                if let (Some(portal), None) = (portals.next(), portals.next()) {
                    slot_remap.insert(baseline_slot, portal.slot);
                    continue;
                }
            }
        }
        kept.push((id, raw));
    }
    Ok(MissingAdditiveUnits {
        missing: kept,
        slot_remap,
    })
}

/// Give appended records uids that `saved` does not use. A record whose uid is its own site uid
/// (CityBox, Great-Works proxy) keeps it; every other record gets the next uid of the saved state,
/// because the game hands out the baseline's internal uids again during play.
fn assign_free_uids(saved: &[u8], records: &mut [Vec<u8>]) -> Result<(), CityStateError> {
    let mut used: BTreeSet<u32> = extract_raw_unit_records(saved)?
        .iter()
        .map(|unit| unit.uid)
        .collect();
    let mut next = state_next_uid(saved)?.max(1);
    for record in records {
        let uid = read_uid(record).ok_or(CityStateError::TruncatedState { offset: 8 })?;
        if extract_site_uid_bin(record).is_some_and(|site| i32::try_from(uid) == Ok(site))
            && used.insert(uid)
        {
            continue;
        }
        while !used.insert(next) {
            next = next
                .checked_add(1)
                .ok_or(CityStateError::InvalidStateTable { offset: 8 })?;
        }
        record[8..12].copy_from_slice(&next.to_be_bytes());
        next = next.saturating_add(1);
    }
    Ok(())
}

/// Connections that saved units lack to the units just appended: for every baseline unit that also
/// exists in the save, the appended units it lists in the baseline. Returned as
/// `saved slot -> appended slots` for [`append_unit_connections`].
fn missing_back_links(
    baseline: &[u8],
    appended: &[Vec<u8>],
    slot_remap: &BTreeMap<u32, u32>,
    patched: &[u8],
) -> Result<BTreeMap<u32, Vec<u32>>, CityStateError> {
    let patched_units = extract_raw_unit_records(patched)?;
    let new_units = &patched_units[patched_units.len() - appended.len()..];
    let new_slots: BTreeMap<u32, u32> = appended
        .iter()
        .zip(new_units)
        .map(|(raw, unit)| (u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]), unit.slot))
        .collect();
    let mut back_links: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for unit in extract_raw_unit_records(baseline)? {
        let Some(&saved_slot) = slot_remap.get(&unit.slot) else {
            continue;
        };
        for slot in connected_slots(&unit.raw)? {
            if let Some(&new_slot) = new_slots.get(&slot) {
                back_links.entry(saved_slot).or_default().push(new_slot);
            }
        }
    }
    Ok(back_links)
}

/// Connected plot-anchor city uid of a pair-marker record, if any.
fn pair_marker_anchor_uid(raw: &[u8], anchor_uids: &BTreeMap<u32, u32>) -> Option<u32> {
    connected_slots(raw)
        .ok()
        .and_then(|slots| slots.iter().find_map(|slot| anchor_uids.get(slot).copied()))
}

/// Whether a missing trade unit would double one that `saved` already has: a link with the same id
/// or the same target city, or a pair marker at the same place / on the same anchor pair.
fn repeats_saved_trade_unit(
    saved: &[u8],
    baseline: &[u8],
    missing: &[(u32, Vec<u8>)],
) -> Result<bool, CityStateError> {
    let saved_units = extract_raw_unit_records(saved)?;
    let baseline_units = extract_raw_unit_records(baseline)?;
    let saved_anchors = anchor_uids_by_slot(&saved_units);
    let baseline_anchors = anchor_uids_by_slot(&baseline_units);
    let partner_anchor = |raw: &[u8],
                          units: &[UnitRecordSlice],
                          anchors: &BTreeMap<u32, u32>|
     -> Option<(u32, u32)> {
        let own = pair_marker_anchor_uid(raw, anchors)?;
        let twin_slot = connected_slots(raw)
            .ok()?
            .into_iter()
            .find(|slot| !anchors.contains_key(slot))?;
        let twin = units.iter().find(|u| u.slot == twin_slot && is_pair_marker(u.id))?;
        let other = pair_marker_anchor_uid(&twin.raw, anchors)?;
        Some((own, other))
    };
    Ok(missing.iter().any(|(id, raw)| {
        let missing_site = extract_site_uid_bin(raw);
        let missing_xy = extract_quantized_map_xy(raw);
        let missing_pair = is_pair_marker(*id)
            .then(|| partner_anchor(raw, &baseline_units, &baseline_anchors))
            .flatten();
        saved_units.iter().any(|unit| {
            if is_trade_link(*id) {
                is_trade_link(unit.id)
                    && (unit.id == *id
                        || missing_site
                            .is_some_and(|site| extract_site_uid_bin(&unit.raw) == Some(site)))
            } else if is_pair_marker(*id) && is_pair_marker(unit.id) {
                let xy_match = missing_xy
                    .is_some_and(|xy| extract_quantized_map_xy(&unit.raw) == Some(xy));
                let pair_match = missing_pair.is_some_and(|pair| {
                    partner_anchor(&unit.raw, &saved_units, &saved_anchors) == Some(pair)
                });
                xy_match || pair_match
            } else {
                false
            }
        })
    }))
}

/// Sorted site uids of the city-side Great-Works link units (`0x8C214A11`) in a state.
fn great_work_link_sites(state: &[u8]) -> Result<Vec<Option<i32>>, CityStateError> {
    let mut sites: Vec<Option<i32>> = extract_raw_unit_records(state)?
        .iter()
        .filter(|unit| unit.id == REGION_UNIT_GREAT_WORK_LINK_ID)
        .map(|unit| extract_site_uid_bin(&unit.raw))
        .collect();
    sites.sort_unstable();
    Ok(sites)
}

/// Read the uid word (offset `8..12`) of one raw unit record.
fn read_uid(raw: &[u8]) -> Option<u32> {
    let bytes = raw.get(8..12)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Parse the `0x29BFE583` site-UID bin value directly from one raw serialized unit record.
fn extract_site_uid_bin(raw: &[u8]) -> Option<i32> {
    if raw.len() < 30 {
        return None;
    }
    let flags = u16::from_be_bytes([raw[28], raw[29]]);
    let floats = usize::from(flags & 1 != 0)
        + usize::from(flags & 2 != 0) * 9
        + usize::from(flags & 4 != 0) * 3;
    let bin_count_offset = 30usize.checked_add(floats * 4)?.checked_add(16)?;
    let bin_count_bytes = raw.get(bin_count_offset..bin_count_offset + 4)?;
    let bin_count = u32::from_be_bytes([
        bin_count_bytes[0],
        bin_count_bytes[1],
        bin_count_bytes[2],
        bin_count_bytes[3],
    ]) as usize;
    let mut cursor = bin_count_offset + 4;
    for _ in 0..bin_count {
        let pair = raw.get(cursor..cursor + 8)?;
        let key = u32::from_be_bytes([pair[0], pair[1], pair[2], pair[3]]);
        if key == SITE_UID_BIN_KEY {
            return Some(i32::from_be_bytes([pair[4], pair[5], pair[6], pair[7]]));
        }
        cursor += 8;
    }
    None
}

/// Heuristic: treat a city as fresh if its tick counter is 0 or if every saved unit also exists in
/// the baseline. `matched` maps baseline slots to the saved slots of the units they share.
fn is_city_fresh(saved: &[u8], matched: &BTreeMap<u32, u32>) -> bool {
    let saved_units = extract_raw_unit_records(saved).map_or(usize::MAX, |units| units.len());
    let known: BTreeSet<u32> = matched.values().copied().collect();
    let saved_ticks = read_state_ticks(saved).unwrap_or(u32::MAX);
    saved_ticks == 0 || saved_units <= known.len()
}

/// Read the saved tick counter (4 bytes right after the 16-byte environment+anchor block).
fn read_state_ticks(state: &[u8]) -> Option<u32> {
    let addon_count = u32::from_be_bytes([
        *state.get(12)?,
        *state.get(13)?,
        *state.get(14)?,
        *state.get(15)?,
    ]) as usize;
    let ticks_off = 16usize.checked_add(addon_count * 8)?.checked_add(16)?;
    let b = state.get(ticks_off..ticks_off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Return deposit map IDs in [`DEPOSIT_MAP_IDS`] whose values differ between `saved` and `baseline`.
fn diff_deposit_maps(saved: &[u8], baseline: &[u8]) -> Result<Vec<u32>, CityStateError> {
    let sides_saved = state_map_sides(saved)?;
    let sides_base = state_map_sides(baseline)?;
    if sides_saved.first() != sides_base.first() {
        return Ok(Vec::new());
    }
    let probe = patch_deposit_maps(saved, baseline, &DEPOSIT_MAP_IDS)?;
    Ok(probe.replaced_map_ids)
}

/// Return the newest `state_file_*.egb` filename inside `city_dir`.
fn newest_state_file(city_dir: &Path) -> Result<Option<String>, RegionUpgradeError> {
    let mut best: Option<(u64, u64, String)> = None;
    for entry in fs::read_dir(city_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("state_file_") || !name.ends_with(".egb") {
            continue;
        }
        let stem = name
            .trim_start_matches("state_file_")
            .trim_end_matches(".egb");
        let mut parts = stem.split('_');
        let ticks = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        let epoch = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        if best
            .as_ref()
            .is_none_or(|(bt, be, _)| (epoch, ticks) > (*be, *bt))
        {
            best = Some((ticks, epoch, name));
        }
    }
    Ok(best.map(|(_, _, name)| name))
}

/// Decompress one gzip-encoded `.egb` file within [`MAX_RESIZED_STATE_BYTES`].
fn read_gzip_state(path: &Path) -> Result<Vec<u8>, RegionUpgradeError> {
    let file = fs::File::open(path)?;
    let mut out = Vec::new();
    let limit = MAX_RESIZED_STATE_BYTES as u64;
    GzDecoder::new(file)
        .take(limit + 1)
        .read_to_end(&mut out)?;
    if out.len() > MAX_RESIZED_STATE_BYTES {
        return Err(RegionUpgradeError::StateTooLarge {
            limit: MAX_RESIZED_STATE_BYTES,
        });
    }
    Ok(out)
}

/// Compress one decompressed EcoGame state into gzip bytes.
fn compress_gzip_state(bytes: &[u8]) -> Result<Vec<u8>, RegionUpgradeError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes)?;
    Ok(encoder.finish()?)
}

/// Current wall-clock timestamp in Unix milliseconds.
fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
