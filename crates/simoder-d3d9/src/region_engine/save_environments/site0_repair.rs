#![forbid(unsafe_code)]

//! Repair a stale, transport-less saved regional site-0 state.
//!
//! A mixed-size region whose generated regional site-0 state keeps the retail `128 x 128` layout
//! (so the native 3D region view renders the authored roads, ramps, rail and bridges) can be
//! rewritten by the engine's own save at the active larger city profile: the saved
//! `<region>/0/state_file_*.egb` then carries the profile-side maps with **no units and no paths**,
//! and the region's transport is lost from the next load on. The generated `128`-side state the
//! region-bootstrap overlay mounts still carries it, so the host treats that saved rewrite as
//! stale and restores the generated state before the region is read.
//!
//! # Fail-closed rules
//!
//! - A region is only considered when the declaration pass produced a generated regional site-0
//!   state at the retail `128`-side layout that carries transport (units or paths). A 512-side
//!   region (no 2 km profile), retail, and any region without such a generated state are untouched.
//! - Only the **newest** saved site-0 state whose environment matches a generated state is probed.
//!   A saved `128`-side state is already the desired layout; a saved larger-side state that still
//!   carries transport (a legitimate older profile-side save) is left alone; a map-less state is
//!   left alone. Only a readable larger-side state whose validated unit table and EcoPathSet are
//!   both empty is treated as stale.
//! - The stale file is copied to `<name>.stale-site0.bak` before it is atomically replaced with the
//!   generated packed bytes, and the result is re-read to confirm the retail `128` layout. Any
//!   path/IO/probe failure is reported and leaves the files untouched (no guess, no partial write).
//! - Symbolic links and Windows reparse points are never followed; every directory, save and backup
//!   path goes through [`simoder_formats::reject_reparse_or_symlink`].

use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use simoder_formats::region_city_state::{
    MAX_RESIZED_STATE_BYTES, RegionPlotAnchorScale, city_state_layout,
    patch_region_plot_anchor_scales, region_plot_anchor_scales, state_transport,
};
use simoder_formats::{reject_reparse_or_symlink, write_atomic};

use super::alias_layout::{MAX_REGION_DIRECTORIES, RETAIL_CITY_STATE_MAP_SIDE};
use super::scan::{
    DirectoryState, classify_directory, list_city_saves, numeric_name, read_directory,
    read_full_state, read_state_layout,
};
use super::{MAX_DIRECTORY_ENTRIES, MAX_SAVE_FILES};

/// City slot id of the regional site-0 state directory.
const REGION_SITE_UID: &str = "0";

/// Largest decompressed saved state the stale probe will hold (the engine's own state bound).
const MAX_REPAIR_DECOMPRESSED_BYTES: u64 = MAX_RESIZED_STATE_BYTES as u64;

/// Suffix of the backup a repair keeps beside the replaced stale site-0 state.
const STALE_BACKUP_SUFFIX: &str = ".stale-site0.bak";

/// Suffix of the backup kept when upgrading unscaled `0x8C9C3F0F` plot anchors on a `128`-side save.
const UNSCALED_PLOTS_BACKUP_SUFFIX: &str = ".unscaled-plots.bak";

/// One declared region's generated retail `128`-side regional site-0 state.
///
/// Built by the region declaration pass from the region-bootstrap overlay it already prepared:
/// `environment` is the declared region alias and `packed` the gzip EcoGame state bytes the
/// overlay serves for the regional site-0 state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedSite0State {
    /// Regional site-0 state environment group (the declared region alias).
    pub environment: u32,
    /// Packed (gzip) EcoGame state bytes of the generated `128`-side regional state.
    pub packed: Vec<u8>,
}

/// One stale saved site-0 state replaced by the generated `128`-side state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site0Repair {
    /// Numeric region directory id.
    pub region: u32,
    /// Regional site-0 state environment group.
    pub environment: u32,
    /// Save file name that was replaced (`state_file_*.egb`).
    pub state_file: String,
    /// Backup file name holding the replaced stale bytes.
    pub backup_file: String,
}

/// Why one candidate site-0 state could not be probed or repaired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site0RepairIssue {
    /// Numeric region directory id.
    pub region: u32,
    /// Regional site-0 state environment group, when one matched.
    pub environment: u32,
    /// Save file name, when one was identified.
    pub state_file: Option<String>,
    /// Path-free reason the candidate was left untouched.
    pub reason: String,
}

/// What one [`repair_stale_site0_states`] pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Site0RepairReport {
    /// Stale site-0 states replaced by the generated `128`-side state.
    pub repaired: Vec<Site0Repair>,
    /// Candidates that could not be probed or repaired; each was left untouched.
    pub issues: Vec<Site0RepairIssue>,
}

impl Site0RepairReport {
    /// Stable log lines for the repaired and failed candidates (one per entry, path-free).
    pub fn log_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.repaired.len() + self.issues.len());
        for repair in &self.repaired {
            lines.push(format!(
                "region-site0-repair outcome=restored region={} env=0x{:08X} state={} backup={}",
                repair.region, repair.environment, repair.state_file, repair.backup_file
            ));
        }
        for issue in &self.issues {
            lines.push(format!(
                "region-site0-repair outcome=untouched region={} env=0x{:08X} state={} reason={}",
                issue.region,
                issue.environment,
                issue.state_file.as_deref().unwrap_or("none"),
                issue.reason
            ));
        }
        lines
    }
}

/// A generated source validated from its packed bytes.
struct ValidatedSource {
    packed: Vec<u8>,
    anchor_scales: Vec<RegionPlotAnchorScale>,
}

/// Repair every stale, transport-less saved regional site-0 state covered by `generated`.
///
/// `save_root` is `<Documents>\SimCity\Games\<accountHash>`, as resolved by
/// [`super::super::save_root::simcity_save_root`]. `generated` carries the declared regions'
/// generated `128`-side regional site-0 states; sources whose packed bytes do not read back as a
/// `128`-side state with matching environment and at least one unit or path are ignored.
///
/// Returns the replaced files and the candidates left untouched; it never returns an error, since
/// one unreadable region or save must not stop the others. Reads are bounded by
/// [`MAX_REGION_DIRECTORIES`], [`MAX_DIRECTORY_ENTRIES`] and [`MAX_SAVE_FILES`].
pub fn repair_stale_site0_states(
    save_root: &Path,
    generated: &[GeneratedSite0State],
) -> Site0RepairReport {
    let mut report = Site0RepairReport::default();
    let sources = validate_generated(generated);
    if sources.is_empty() {
        return report;
    }
    let Ok(entries) = read_directory(save_root, MAX_DIRECTORY_ENTRIES) else {
        return report;
    };
    let mut regions: Vec<u32> = entries
        .entries
        .iter()
        .filter_map(|entry| numeric_name(&entry.file_name()))
        .collect();
    regions.sort_unstable();
    regions.dedup();
    regions.truncate(MAX_REGION_DIRECTORIES);
    let mut inspected = 0usize;
    for region in regions {
        let region_dir = save_root.join(region.to_string());
        if !matches!(classify_directory(&region_dir), Ok(DirectoryState::Plain)) {
            continue;
        }
        let site_dir = region_dir.join(REGION_SITE_UID);
        if !matches!(classify_directory(&site_dir), Ok(DirectoryState::Plain)) {
            continue;
        }
        let Ok((mut saves, _)) = list_city_saves(&site_dir) else {
            continue;
        };
        saves.sort();
        // The newest site-0 state is the one the engine reads and the one `scan_region_site_states`
        // resolves the layout from; repair only that file, never an older save.
        let mut newest: Option<(u32, Option<u32>, PathBuf, Option<SystemTime>)> = None;
        for path in saves {
            if inspected >= MAX_SAVE_FILES {
                report.issues.push(Site0RepairIssue {
                    region,
                    environment: 0,
                    state_file: None,
                    reason: "save-file scan limit reached".to_string(),
                });
                break;
            }
            inspected += 1;
            let Ok((layout, modified)) = read_state_layout(&path) else {
                continue;
            };
            if !sources.contains_key(&layout.environment) {
                continue;
            }
            let newer = match &newest {
                Some((_, _, current_path, current_modified)) => {
                    (modified, &path) > (*current_modified, current_path)
                }
                None => true,
            };
            if newer {
                newest = Some((layout.environment, layout.first_map_side, path, modified));
            }
        }
        let Some((environment, observed_side, path, _)) = newest else {
            continue;
        };
        let state_file = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        match observed_side {
            // Already the retail layout; check whether pre-fix plot anchors still carry scale 1.0.
            Some(RETAIL_CITY_STATE_MAP_SIDE) => {
                let Some(source) = sources.get(&environment) else {
                    continue;
                };
                match repair_unscaled_plot_anchors(
                    &path,
                    &state_file,
                    environment,
                    &source.anchor_scales,
                ) {
                    Ok(Some(backup_file)) => report.repaired.push(Site0Repair {
                        region,
                        environment,
                        state_file,
                        backup_file,
                    }),
                    Ok(None) => {}
                    Err(reason) => report.issues.push(Site0RepairIssue {
                        region,
                        environment,
                        state_file: Some(state_file),
                        reason: reason.to_string(),
                    }),
                }
                continue;
            }
            // A map-less state cannot be judged; leave it untouched (fail closed).
            None => continue,
            Some(_) => {}
        }
        let transport = match read_full_state(&path, MAX_REPAIR_DECOMPRESSED_BYTES)
            .map_err(|_| "stale state is unreadable")
            .and_then(|raw| {
                state_transport(&raw).map_err(|_| "stale state transport is unreadable")
            }) {
            Ok(transport) => transport,
            Err(reason) => {
                report.issues.push(Site0RepairIssue {
                    region,
                    environment,
                    state_file: Some(state_file),
                    reason: reason.to_string(),
                });
                continue;
            }
        };
        if !transport.is_empty() {
            // A profile-side state that still carries its units/paths (for example an older build's
            // save): its layout is its own, so keep it instead of replacing it.
            continue;
        }
        let Some(source) = sources.get(&environment) else {
            continue;
        };
        match restore_generated_site0(&path, &state_file, environment, &source.packed) {
            Ok(backup_file) => report.repaired.push(Site0Repair {
                region,
                environment,
                state_file,
                backup_file,
            }),
            Err(reason) => report.issues.push(Site0RepairIssue {
                region,
                environment,
                state_file: Some(state_file),
                reason: reason.to_string(),
            }),
        }
    }
    report
}

/// Validate the generated sources: readable, `128`-side, matching environment, with transport.
fn validate_generated(generated: &[GeneratedSite0State]) -> BTreeMap<u32, ValidatedSource> {
    let mut sources = BTreeMap::new();
    for source in generated {
        let Ok(raw) = gunzip_bounded(&source.packed, MAX_REPAIR_DECOMPRESSED_BYTES) else {
            continue;
        };
        let Ok(layout) = city_state_layout(&raw) else {
            continue;
        };
        if layout.environment != source.environment
            || layout.first_map_side != Some(RETAIL_CITY_STATE_MAP_SIDE)
        {
            continue;
        }
        let Ok(transport) = state_transport(&raw) else {
            continue;
        };
        if transport.is_empty() {
            continue;
        }
        let anchor_scales = region_plot_anchor_scales(&raw)
            .unwrap_or_default()
            .into_iter()
            .filter(|anchor| anchor.scale.is_finite() && anchor.scale > 1.0 + 1e-4)
            .collect();
        sources.insert(
            source.environment,
            ValidatedSource {
                packed: source.packed.clone(),
                anchor_scales,
            },
        );
    }
    sources
}

/// Decompress packed state bytes up to `limit` decompressed bytes.
fn gunzip_bounded(packed: &[u8], limit: u64) -> Result<Vec<u8>, ()> {
    let mut raw = Vec::new();
    GzDecoder::new(packed)
        .take(limit.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|_| ())?;
    if raw.len() as u64 > limit {
        return Err(());
    }
    Ok(raw)
}

/// Back up the stale state and atomically replace it with the generated `128`-side packed state.
fn restore_generated_site0(
    path: &Path,
    state_file: &str,
    environment: u32,
    packed: &[u8],
) -> Result<String, &'static str> {
    write_backup_and_replace(path, state_file, environment, STALE_BACKUP_SUFFIX, packed)
}

/// Surgically update unscaled `0x8C9C3F0F` plot anchors on an existing `128`-side saved site-0
/// state while keeping every other byte (ticks, deposits, connections, paths) intact.
fn repair_unscaled_plot_anchors(
    path: &Path,
    state_file: &str,
    environment: u32,
    targets: &[RegionPlotAnchorScale],
) -> Result<Option<String>, &'static str> {
    if targets.is_empty() {
        return Ok(None);
    }
    let raw = read_full_state(path, MAX_REPAIR_DECOMPRESSED_BYTES)
        .map_err(|_| "saved 128-side state is unreadable")?;
    let Some(patched) = patch_region_plot_anchor_scales(&raw, targets)
        .map_err(|_| "saved 128-side plot anchors could not be patched")?
    else {
        return Ok(None);
    };
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&patched)
        .map_err(|_| "failed compressing patched site-0 state")?;
    let packed = encoder
        .finish()
        .map_err(|_| "failed finishing patched site-0 gzip")?;
    write_backup_and_replace(
        path,
        state_file,
        environment,
        UNSCALED_PLOTS_BACKUP_SUFFIX,
        &packed,
    )
    .map(Some)
}

/// Back up `path` to `<state_file><backup_suffix>` and atomically replace it with `packed`,
/// then verify the replaced file still reads back as `environment` at `128`-side.
fn write_backup_and_replace(
    path: &Path,
    state_file: &str,
    environment: u32,
    backup_suffix: &str,
    packed: &[u8],
) -> Result<String, &'static str> {
    let previous = fs::read(path).map_err(|_| "stale state is unreadable")?;
    let Some(dir) = path.parent() else {
        return Err("state file has no parent directory");
    };
    let backup_file = format!("{state_file}{backup_suffix}");
    let backup_path = dir.join(&backup_file);
    match reject_reparse_or_symlink(&backup_path) {
        Ok(metadata) if !metadata.is_file() => {
            return Err("existing backup is not a regular file");
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(_) => return Err("existing backup is a link or unreadable"),
    }
    write_atomic(&backup_path, &previous).map_err(|_| "failed writing the stale-state backup")?;
    write_atomic(path, packed).map_err(|_| "failed writing the generated 128-side state")?;
    match read_state_layout(path) {
        Ok((layout, _))
            if layout.environment == environment
                && layout.first_map_side == Some(RETAIL_CITY_STATE_MAP_SIDE) =>
        {
            Ok(backup_file)
        }
        _ => Err("repaired state did not verify as 128-side"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    const ENVIRONMENT: u32 = 0xD6DF_3270;

    fn push_word(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn push_zeros(bytes: &mut Vec<u8>, words: usize) {
        for _ in 0..words {
            push_word(bytes, 0);
        }
    }

    /// Build a decompressed EcoGame state at `side` with one unit and one live path when
    /// `with_transport`, or an empty unit table and empty EcoGame path set when not.
    fn synthetic_state(side: u32, with_transport: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_word(&mut bytes, 20); // version
        push_word(&mut bytes, 0x622B_9CD7); // game id
        push_word(&mut bytes, 0x1123_389E); // scripts v20
        push_word(&mut bytes, 0); // addons
        push_word(&mut bytes, ENVIRONMENT);
        for anchor in [1, 0xFD8D_1022, 0x0F57_16BC] {
            push_word(&mut bytes, anchor);
        }
        push_word(&mut bytes, 0); // ticks
        push_word(&mut bytes, 0); // next UID
        push_word(&mut bytes, 1); // map count
        push_word(&mut bytes, 4); // map version
        push_word(&mut bytes, 0xD779_C976);
        push_word(&mut bytes, side * side);
        push_zeros(&mut bytes, usize::try_from(side * side).expect("side fits"));
        bytes.extend_from_slice(&0u64.to_be_bytes()); // map checksum (all cells zero)
        if with_transport {
            // One unit with no transform floats (`flags = 0x0008`) and no bins/connections.
            push_word(&mut bytes, 1); // unit count
            push_word(&mut bytes, 1); // max slots
            push_word(&mut bytes, 13); // unit table version
            push_word(&mut bytes, 0); // slot
            push_word(&mut bytes, 0xE970_8DA6); // id
            push_word(&mut bytes, 1); // uid
            push_word(&mut bytes, 0); // graphics group
            push_word(&mut bytes, 0); // graphics state
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0); // map x / y
            bytes.extend_from_slice(&0x0008u16.to_be_bytes()); // flags: reserved only
            push_word(&mut bytes, 0); // control16
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0xFFFF_FFFF);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0); // bins
            push_word(&mut bytes, 0); // connections
            // One live path: 2 points, 2 tangents, 1 segment, 2 point-meta records, 1 path.
            push_word(&mut bytes, 6);
            for _ in 0..2 {
                push_word(&mut bytes, 2);
                push_word(&mut bytes, 0);
                push_zeros(&mut bytes, 6);
            }
            push_word(&mut bytes, 1);
            push_word(&mut bytes, 0);
            push_zeros(&mut bytes, 7);
            push_word(&mut bytes, 2);
            push_zeros(&mut bytes, 8);
            push_word(&mut bytes, 1);
            push_word(&mut bytes, 0);
            push_zeros(&mut bytes, 6);
            push_zeros(&mut bytes, 2);
        } else {
            push_word(&mut bytes, 0); // unit count
            push_word(&mut bytes, 0); // max slots
            push_word(&mut bytes, 13); // unit table version
            push_word(&mut bytes, 6); // path-set version, empty slot tables and no groups
            push_zeros(&mut bytes, 11);
        }
        bytes
    }

    fn gzip(raw: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(raw).expect("gzip");
        encoder.finish().expect("gzip finish")
    }

    fn write_file(dir: &Path, name: &str, bytes: &[u8]) {
        fs::create_dir_all(dir).expect("save dir");
        fs::write(dir.join(name), bytes).expect("save file");
    }

    fn generated_source() -> GeneratedSite0State {
        GeneratedSite0State {
            environment: ENVIRONMENT,
            packed: gzip(&synthetic_state(128, true)),
        }
    }

    #[test]
    fn stale_512_side_site0_without_transport_is_restored_from_the_generated_128_state() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("115").join("0");
        let stale_name = "state_file_87_1798155347945.egb";
        let stale_bytes = gzip(&synthetic_state(512, false));
        write_file(&site, stale_name, &stale_bytes);

        let report = repair_stale_site0_states(root.path(), &[generated_source()]);

        assert_eq!(report.issues, Vec::new(), "no repair issue");
        assert_eq!(report.repaired.len(), 1);
        let repair = &report.repaired[0];
        assert_eq!(repair.region, 115);
        assert_eq!(repair.environment, ENVIRONMENT);
        assert_eq!(repair.state_file, stale_name);
        assert_eq!(repair.backup_file, format!("{stale_name}.stale-site0.bak"));
        assert_eq!(
            fs::read(site.join(&repair.backup_file)).expect("backup"),
            stale_bytes,
            "the replaced stale bytes are kept as a backup"
        );
        let restored = read_state_layout(&site.join(stale_name)).expect("restored layout");
        assert_eq!(restored.0.environment, ENVIRONMENT);
        assert_eq!(restored.0.first_map_side, Some(128));
        let transport = state_transport(
            &read_full_state(&site.join(stale_name), MAX_REPAIR_DECOMPRESSED_BYTES)
                .expect("restored state"),
        )
        .expect("restored transport");
        assert_eq!(transport.units, 1);
        assert_eq!(transport.paths, 1);
        assert!(report.log_lines()[0].contains("outcome=restored"));
    }

    #[test]
    fn a_512_side_site0_state_that_still_carries_transport_is_left_alone() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("114").join("0");
        let name = "state_file_38_1798137464255.egb";
        let older_save = gzip(&synthetic_state(512, true));
        write_file(&site, name, &older_save);

        let report = repair_stale_site0_states(root.path(), &[generated_source()]);

        assert!(
            report.repaired.is_empty(),
            "a transport-carrying 512-side save is kept"
        );
        assert!(report.issues.is_empty());
        assert_eq!(fs::read(site.join(name)).expect("save"), older_save);
        assert!(!site.join(format!("{name}.stale-site0.bak")).exists());
    }

    #[test]
    fn a_128_side_site0_state_is_already_the_target_layout() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("115").join("0");
        let name = "state_file_0_1798109899689.egb";
        let current = gzip(&synthetic_state(128, true));
        write_file(&site, name, &current);

        let report = repair_stale_site0_states(root.path(), &[generated_source()]);

        assert!(report.repaired.is_empty());
        assert!(report.issues.is_empty());
        assert_eq!(fs::read(site.join(name)).expect("save"), current);
    }

    #[test]
    fn a_source_without_transport_or_not_128_side_cannot_trigger_a_repair() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("115").join("0");
        let name = "state_file_87_1798155347945.egb";
        let stale = gzip(&synthetic_state(512, false));
        write_file(&site, name, &stale);
        let empty_source = GeneratedSite0State {
            environment: ENVIRONMENT,
            packed: gzip(&synthetic_state(128, false)),
        };
        let large_source = GeneratedSite0State {
            environment: ENVIRONMENT,
            packed: gzip(&synthetic_state(512, true)),
        };
        let wrong_environment = GeneratedSite0State {
            environment: 0x534D_000B,
            packed: gzip(&synthetic_state(128, true)),
        };

        let report = repair_stale_site0_states(
            root.path(),
            &[empty_source, large_source, wrong_environment],
        );

        assert!(report.repaired.is_empty());
        assert_eq!(fs::read(site.join(name)).expect("save"), stale);
    }

    #[test]
    fn only_the_newest_matching_site0_state_is_probed_and_repaired() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("115").join("0");
        // An older 128-side save (an earlier good session) and the newest stale 512-side rewrite:
        // the newest matching state is the one the engine reads, so only it is replaced.
        let older = gzip(&synthetic_state(128, true));
        write_file(&site, "state_file_10_1000.egb", &older);
        let stale = gzip(&synthetic_state(512, false));
        write_file(&site, "state_file_87_2000.egb", &stale);

        let report = repair_stale_site0_states(root.path(), &[generated_source()]);

        assert_eq!(report.issues, Vec::new());
        assert_eq!(report.repaired.len(), 1);
        assert_eq!(report.repaired[0].state_file, "state_file_87_2000.egb");
        assert_eq!(
            fs::read(site.join("state_file_10_1000.egb")).expect("older save"),
            older,
            "an older save that was not the newest matching state is left untouched"
        );
        assert_eq!(
            read_state_layout(&site.join("state_file_87_2000.egb"))
                .expect("repaired layout")
                .0
                .first_map_side,
            Some(128)
        );
    }

    #[test]
    fn unscaled_plot_anchor_in_128_side_save_is_upgraded_without_losing_transport() {
        let root = tempfile::tempdir().expect("temp save root");
        let site = root.path().join("116").join("0");
        let name = "state_file_21_1798211531017.egb";

        let anchor_state = |scale: Option<f32>| -> Vec<u8> {
            let mut bytes = Vec::new();
            push_word(&mut bytes, 20);
            push_word(&mut bytes, 0x622B_9CD7);
            push_word(&mut bytes, 0x1123_389E);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, ENVIRONMENT);
            for anchor in [1, 0xFD8D_1022, 0x0F57_16BC] {
                push_word(&mut bytes, anchor);
            }
            push_word(&mut bytes, 21); // ticks preserved!
            push_word(&mut bytes, 20000); // next UID preserved!
            push_word(&mut bytes, 1);
            push_word(&mut bytes, 4);
            push_word(&mut bytes, 0xD779_C976);
            push_word(&mut bytes, 128 * 128);
            push_zeros(&mut bytes, 128 * 128);
            bytes.extend_from_slice(&0u64.to_be_bytes());
            push_word(&mut bytes, 1);
            push_word(&mut bytes, 1);
            push_word(&mut bytes, 13);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, simoder_formats::region_city_state::SHARED_PLOT_ANCHOR_ID);
            push_word(&mut bytes, 16386); // Poznań UID
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0);
            let flags = if scale.is_some() { 0x0009u16 } else { 0x0008u16 };
            bytes.extend_from_slice(&flags.to_be_bytes());
            if let Some(s) = scale {
                bytes.extend_from_slice(&s.to_be_bytes());
            }
            push_zeros(&mut bytes, 4);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 0);
            push_word(&mut bytes, 6);
            push_zeros(&mut bytes, 11);
            bytes
        };

        let old_save = gzip(&anchor_state(None));
        write_file(&site, name, &old_save);
        let source = GeneratedSite0State {
            environment: ENVIRONMENT,
            packed: gzip(&anchor_state(Some(4.0))),
        };

        let report = repair_stale_site0_states(root.path(), &[source.clone()]);
        assert_eq!(report.issues, Vec::new());
        assert_eq!(report.repaired.len(), 1);
        assert_eq!(
            report.repaired[0].backup_file,
            format!("{name}{UNSCALED_PLOTS_BACKUP_SUFFIX}")
        );
        assert_eq!(
            fs::read(site.join(&report.repaired[0].backup_file)).expect("backup"),
            old_save
        );
        let upgraded = read_full_state(&site.join(name), MAX_REPAIR_DECOMPRESSED_BYTES)
            .expect("read upgraded state");
        let scales = region_plot_anchor_scales(&upgraded).expect("read anchor scales");
        assert_eq!(
            scales,
            vec![RegionPlotAnchorScale {
                city_uid: 16386,
                scale: 4.0,
            }]
        );

        // Second pass is a no-op (already scaled).
        let second = repair_stale_site0_states(root.path(), &[source]);
        assert!(second.repaired.is_empty());
        assert!(second.issues.is_empty());
    }
}
