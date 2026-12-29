#![forbid(unsafe_code)]

//! Hybrid live hot-reload planner and fail-closed validator for region-declaring mods.
//!
//! Schema 4 (`mod.toml` with `schemaVersion = 4`) and legacy `region.toon` declarations register
//! their city profiles in [`RegionEnvironmentRegistry`] under the mod id as owner. Historically,
//! reloading any region-declaring mod was unconditionally refused (`REGION_HOT_RELOAD_REFUSED`)
//! because [`super::ModReloadDraft`] exact-replaced `owner`'s profiles with only scripted
//! `api.engine.registerRegionEnvironment` calls, silently pruning declared profiles and degrading
//! active cities to vanilla `2048 m`.
//!
//! This module replaces that unconditional refusal with a **safe hybrid live hot-reload**:
//!
//! 1. **Non-region mods** (`region_reload_decision(root) == RegionReloadDecision::Allow`) keep
//!    the ordinary scripted reload path (`RegionDraftAction::ScriptedOnly`).
//! 2. **Malformed / invalid region declarations** (invalid TOML/TOON, unknown fields, invalid
//!    extents/rasters, symlink/reparse point, forbidden containers, allocation or cross-owner
//!    conflicts) fail closed **before** any script execution or profile mutation with a named
//!    [`REGION_HOT_RELOAD_REFUSED`] error, leaving the previous generation and live profiles
//!    completely intact.
//! 3. **No active city loaded (menu / region view / another mod's city)** -> apply the reloaded
//!    declaration live alongside the new Luau generation (`RegionDraftAction::ApplyDeclaredLive`),
//!    preserving `declared_custom` and never pruning declared profiles.
//! 4. **Active city loaded — session-safe reload** (scripts, locale, metadata, icons, or profiles
//!    of *other* non-loaded cities/regions changed, while the currently loaded city's structural
//!    parameters are unchanged) -> apply the new Luau generation and updated non-active
//!    declarations live while preserving the active city profile and scalars intact.
//! 5. **Active city loaded — structural change to the currently loaded city** (`widthMeters` /
//!    `heightMeters`, `environment_id`, `ecoSide` / `f0Side` / `physicsFace` / `controlRtSide` /
//!    `layerVariant`, raster dimensions, `region_environment`, or removal of the active city) ->
//!    keep the currently loaded city's active profile untouched in memory (zero degradation to
//!    `2048 m`), publish the new Luau generation consistently (or roll back everything on script
//!    failure), stage the updated declaration as `pending_next_load`
//!    (`RegionDraftAction::StagePendingNextLoad`), and emit a structured
//!    [`REGION_RELOAD_PENDING_NEXT_LOAD`] warning + queryable [`RegionReloadStatus`] so the new
//!    declaration promotes automatically on the next city load or return to menu.

use std::fs;
use std::path::Path;

use simoder_formats::load_strict_text;
use simoder_mods::region_document::load_region_declaration;
use simoder_mods::schema4::{
    ALLOCATION_STATE_FILE_NAME, AllocationState, CityAllocationRequest, RegionAllocationRequest,
    RetailTemplate, allocate_regions, load_allocation_state, load_region_mod,
};
use simoder_mods::{config::REGION_DECLARATION_FILE_NAME, detect_mod_route};

use crate::region_engine::region_declaration_loader::{
    REGION_SLOTS_FILE_NAME, is_persistable_region_id, region_site0_side,
};
use crate::region_engine::{
    DeclaredCityIdentity, DeclaredRegionProfile, PendingRegionReload, RegionDeclarationKind,
    RegionDraftAction, RegionEnvironmentRegistry, RegionSlotMap, StructuralChangeField,
    diff_active_city_structural_changes,
};

/// Stable named refusal prefix (logs, errors and docs cite this identifier).
pub const REGION_HOT_RELOAD_REFUSED: &str = "REGION_HOT_RELOAD_REFUSED";

/// What the mod root declares for region-mod detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionDeclaration {
    /// Legacy region mod: `region.toon` at the mod root.
    LegacyRegionToon,
    /// Schema 4 region mod: `mod.toml` declares `schemaVersion = 4` (even when malformed).
    Schema4Manifest,
}

impl RegionDeclaration {
    /// Stable human/machine phrase used in named refusal messages.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LegacyRegionToon => "legacy region.toon",
            Self::Schema4Manifest => "schema-4 mod.toml",
        }
    }

    /// Map this detector variant onto the region engine's [`RegionDeclarationKind`].
    pub const fn kind(self) -> RegionDeclarationKind {
        match self {
            Self::LegacyRegionToon => RegionDeclarationKind::LegacyRegionToon,
            Self::Schema4Manifest => RegionDeclarationKind::Schema4Manifest,
        }
    }
}

/// Pure filesystem classification of whether a mod root declares a region.
///
/// Used both as the entry classification for [`evaluate_region_hot_reload`] and by
/// [`crate::runtime::IntegratedSimoderRuntime`] to track the enabled region-declaring mod set
/// (`!region_reload_decision(dir).is_allowed()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionReloadDecision {
    /// The mod does not declare a region; ordinary non-region hot reload applies.
    Allow,
    /// The mod declares a region (`region.toon` or schema-4 `mod.toml`) and must pass through
    /// region declaration validation and hybrid reload planning before publication.
    Refuse {
        /// Which declaration format was detected at the mod root.
        declaration: RegionDeclaration,
    },
}

impl RegionReloadDecision {
    /// `true` when the mod does not declare a region (ordinary script/UI/prop mod).
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allow)
    }

    /// Format a named fail-closed refusal reason for `mod_id` when a region declaration is
    /// malformed or cannot be safely reloaded, or `None` for non-region mods.
    pub fn refusal_reason(self, mod_id: &str) -> Option<String> {
        match self {
            Self::Allow => None,
            Self::Refuse { declaration } => Some(format!(
                "{REGION_HOT_RELOAD_REFUSED}: mod '{mod_id}' declares a region ({}) - \
                 declaration could not be hot-reloaded safely, so the live generation and region \
                 profile are kept",
                declaration.as_str()
            )),
        }
    }
}

/// Classify whether a mod root declares a region (read-only and infallible).
///
/// Schema 4 takes precedence over `region.toon` (matching [`detect_mod_route`]). A `Legacy` route
/// alone is **not** a region declaration: schema-2/3 script/UI/prop mods route `Legacy` too; only
/// an actual `region.toon` entry makes a legacy mod region-declaring.
pub fn region_reload_decision(mod_root: &Path) -> RegionReloadDecision {
    if detect_mod_route(mod_root).is_schema4() {
        return RegionReloadDecision::Refuse {
            declaration: RegionDeclaration::Schema4Manifest,
        };
    }
    if fs::symlink_metadata(mod_root.join(REGION_DECLARATION_FILE_NAME)).is_ok() {
        return RegionReloadDecision::Refuse {
            declaration: RegionDeclaration::LegacyRegionToon,
        };
    }
    RegionReloadDecision::Allow
}

/// Re-read, strictly validate, and classify a hot-reload for `mod_id` at `mod_root` against the
/// live `registry`.
///
/// - Non-region mods return `Ok(RegionDraftAction::ScriptedOnly)`.
/// - Region-declaring mods re-read and validate their declaration (`region.toon` or Schema 4
///   `mod.toml` + regions/cities) fail-closed before any script execution: any malformed manifest,
///   validation failure, allocation conflict, or cross-owner environment collision returns
///   `Err(format!("{REGION_HOT_RELOAD_REFUSED}: ..."))`.
/// - Valid declarations with no active city for `mod_id`, or with zero structural changes to the
///   active city, return `Ok(RegionDraftAction::ApplyDeclaredLive { .. })`.
/// - Valid declarations that structurally change the currently loaded city of `mod_id` return
///   `Ok(RegionDraftAction::StagePendingNextLoad(..))` so the live city stays untouched and the
///   updated declaration takes effect automatically on the next city load or return to menu.
pub fn evaluate_region_hot_reload(
    mod_id: &str,
    generation: u64,
    mod_root: &Path,
    registry: &RegionEnvironmentRegistry,
) -> Result<RegionDraftAction, String> {
    let declaration = match region_reload_decision(mod_root) {
        RegionReloadDecision::Allow => {
            // If this mod previously declared a region and its declared city is currently loaded,
            // removing `region.toon` or `schemaVersion = 4` must NOT prune the active city live or
            // silently degrade scalars back to vanilla 2048 m: preserve it and stage removal for
            // the next city load / return to menu.
            if let Some(active) = registry.active_declared_city_for_owner(mod_id) {
                let kind = if active
                    .identity
                    .as_ref()
                    .and_then(|identity| identity.raster_class)
                    .is_some()
                {
                    RegionDeclarationKind::Schema4Manifest
                } else {
                    RegionDeclarationKind::LegacyRegionToon
                };
                return Ok(RegionDraftAction::StagePendingNextLoad(
                    PendingRegionReload::new(
                        mod_id,
                        generation,
                        kind,
                        active.to_snapshot(),
                        vec![StructuralChangeField::ActiveCityRemoved],
                        Vec::new(),
                        Vec::new(),
                    ),
                ));
            }
            return Ok(RegionDraftAction::ScriptedOnly);
        }
        RegionReloadDecision::Refuse { declaration } => declaration,
    };

    let declared_profiles = match declaration {
        RegionDeclaration::LegacyRegionToon => {
            reload_legacy_region_profiles(mod_id, mod_root, registry)?
        }
        RegionDeclaration::Schema4Manifest => {
            reload_schema4_region_profiles(mod_id, mod_root, registry)?
        }
    };

    for entry in &declared_profiles {
        if let Some(other_owner) = registry.foreign_environment_owner(mod_id, entry.environment_id) {
            return Err(format_refusal(
                mod_id,
                declaration,
                &format!(
                    "city environment {} (0x{:08X}) is already owned by '{other_owner}'",
                    entry.environment_id, entry.environment_id
                ),
            ));
        }
    }

    let kind = declaration.kind();
    let Some(active) = registry.active_city_for_owner(mod_id) else {
        return Ok(RegionDraftAction::ApplyDeclaredLive {
            declaration: kind,
            declared_profiles,
            preserved_active_city: None,
        });
    };

    let changed_fields = diff_active_city_structural_changes(&active, &declared_profiles);
    if changed_fields.is_empty() {
        return Ok(RegionDraftAction::ApplyDeclaredLive {
            declaration: kind,
            declared_profiles,
            preserved_active_city: Some(active.environment_id),
        });
    }

    Ok(RegionDraftAction::StagePendingNextLoad(
        PendingRegionReload::new(
            mod_id,
            generation,
            kind,
            active.to_snapshot(),
            changed_fields,
            declared_profiles,
            Vec::new(),
        ),
    ))
}

/// Format a consistent fail-closed refusal message starting with [`REGION_HOT_RELOAD_REFUSED`].
fn format_refusal(mod_id: &str, declaration: RegionDeclaration, detail: &str) -> String {
    format!(
        "{REGION_HOT_RELOAD_REFUSED}: mod '{mod_id}' ({}) failed validation: {detail} - \
         live generation and region profiles are kept",
        declaration.as_str()
    )
}

/// Re-read and strictly validate a legacy `region.toon` declaration.
fn reload_legacy_region_profiles(
    mod_id: &str,
    mod_root: &Path,
    registry: &RegionEnvironmentRegistry,
) -> Result<Vec<DeclaredRegionProfile>, String> {
    let document = match load_region_declaration(mod_root) {
        Ok(Some(document)) => document,
        Ok(None) => {
            return Err(format_refusal(
                mod_id,
                RegionDeclaration::LegacyRegionToon,
                "region.toon disappeared during reload",
            ));
        }
        Err(error) => {
            return Err(format_refusal(
                mod_id,
                RegionDeclaration::LegacyRegionToon,
                &error.to_string(),
            ));
        }
    };

    let region_id = document.region_id();
    if !is_persistable_region_id(region_id) {
        return Err(format_refusal(
            mod_id,
            RegionDeclaration::LegacyRegionToon,
            &format!("region id '{region_id}' cannot be stored in {REGION_SLOTS_FILE_NAME}"),
        ));
    }

    let mut profiles = Vec::with_capacity(document.declaration().cities().len());
    for city in document.declaration().cities() {
        let profile = city.profile().resolve_layer_variant().map_err(|error| {
            format_refusal(
                mod_id,
                RegionDeclaration::LegacyRegionToon,
                &format!("city '{}' invalid layer variant: {error}", city.box_id()),
            )
        })?;
        profiles.push(DeclaredRegionProfile {
            environment_id: city.environment(),
            profile,
            region_environment: registry.owner_environment_alias(mod_id, city.environment()),
            identity: DeclaredCityIdentity {
                region_id: region_id.to_owned(),
                city_id: city.box_id().to_owned(),
                raster_class: None,
                declared_rasters: city.declared_rasters().clone(),
            },
        });
    }
    Ok(profiles)
}

/// Re-read, strictly validate, and deterministically allocate environments for a Schema 4 mod.
fn reload_schema4_region_profiles(
    mod_id: &str,
    mod_root: &Path,
    registry: &RegionEnvironmentRegistry,
) -> Result<Vec<DeclaredRegionProfile>, String> {
    let region_mod = load_region_mod(mod_root).map_err(|error| {
        format_refusal(
            mod_id,
            RegionDeclaration::Schema4Manifest,
            &error.to_string(),
        )
    })?;

    if let Some(rejection) = region_mod.rejections().next() {
        return Err(format_refusal(
            mod_id,
            RegionDeclaration::Schema4Manifest,
            &format!(
                "region '{}' rejected ([{}] {}: {})",
                rejection.region(),
                rejection.rule().as_str(),
                rejection.location(),
                rejection.message()
            ),
        ));
    }

    let valid_regions: Vec<_> = region_mod.valid_regions().collect();
    if valid_regions.is_empty() {
        return Err(format_refusal(
            mod_id,
            RegionDeclaration::Schema4Manifest,
            "no valid regions declared",
        ));
    }

    let alloc_state = build_schema4_reload_allocation_state(mod_id, registry)?;
    let requests: Vec<RegionAllocationRequest> = valid_regions
        .iter()
        .map(|region| RegionAllocationRequest {
            mod_id: mod_id.to_owned(),
            region: region.name.clone(),
            cities: region
                .cities
                .iter()
                .map(|city| CityAllocationRequest {
                    city: city.name.clone(),
                    width_meters: city.width_meters,
                    height_meters: city.height_meters,
                })
                .collect(),
            great_work_count: region
                .map
                .as_ref()
                .map_or(0, |map| map.great_works.len()),
            shared_plot: region.shared_plot.is_some(),
            map_id: region.map_id.clone(),
        })
        .collect();

    let report = allocate_regions(&requests, &alloc_state);
    if let Some(conflict) = report.conflicts.first() {
        return Err(format_refusal(
            mod_id,
            RegionDeclaration::Schema4Manifest,
            &format!(
                "allocation conflict ({}) for {}: {}",
                conflict.id(),
                conflict.loser.describe(),
                conflict.resolution
            ),
        ));
    }

    let mut profiles = Vec::new();
    for allocated_region in report.active_regions() {
        let Some(source) = valid_regions
            .iter()
            .find(|region| region.name == allocated_region.region)
        else {
            continue;
        };
        let region_side = region_site0_side(source);
        let region_group = u64::from(RetailTemplate::for_region(&source.name).region_group());
        for allocated_city in &allocated_region.cities {
            let Some(source_city) = source
                .cities
                .iter()
                .find(|city| city.name == allocated_city.city)
            else {
                continue;
            };
            let profile = source_city
                .profile()
                .resolve_layer_variant()
                .map_err(|error| {
                    format_refusal(
                        mod_id,
                        RegionDeclaration::Schema4Manifest,
                        &format!(
                            "region '{}' city '{}' invalid layer variant: {error}",
                            source.name, source_city.name
                        ),
                    )
                })?;
            let region_environment = (region_side == 128 || profile.eco_side() == region_side)
                .then_some(region_group);
            profiles.push(DeclaredRegionProfile {
                environment_id: u64::from(allocated_city.environment),
                profile,
                region_environment,
                identity: DeclaredCityIdentity {
                    region_id: source.name.clone(),
                    city_id: source_city.name.clone(),
                    raster_class: Some((source_city.raster_width, source_city.raster_height)),
                    declared_rasters: source_city.rasters.clone(),
                },
            });
        }
    }
    Ok(profiles)
}

/// Seed an [`AllocationState`] for Schema 4 live hot-reload from persisted state files (when
/// recorded by the startup pass) plus the registry's live city pins and foreign reservations.
fn build_schema4_reload_allocation_state(
    mod_id: &str,
    registry: &RegionEnvironmentRegistry,
) -> Result<AllocationState, String> {
    let mut state = if let Some(runtime_state_dir) = registry.runtime_state_dir() {
        let allocation_path = runtime_state_dir.join(ALLOCATION_STATE_FILE_NAME);
        let mut loaded = load_allocation_state(&allocation_path)
            .map_err(|error| {
                format_refusal(
                    mod_id,
                    RegionDeclaration::Schema4Manifest,
                    &format!("failed reading {ALLOCATION_STATE_FILE_NAME}: {error}"),
                )
            })?
            .unwrap_or_default();
        let slots_path = runtime_state_dir.join(REGION_SLOTS_FILE_NAME);
        if let Some(slots_text) = load_strict_text(&slots_path).map_err(|error| {
            format_refusal(
                mod_id,
                RegionDeclaration::Schema4Manifest,
                &format!("failed reading {REGION_SLOTS_FILE_NAME}: {error}"),
            )
        })? {
            let slot_map = RegionSlotMap::parse_text(&slots_text).map_err(|error| {
                format_refusal(
                    mod_id,
                    RegionDeclaration::Schema4Manifest,
                    &format!("failed parsing {REGION_SLOTS_FILE_NAME}: {error}"),
                )
            })?;
            loaded.region_slots = slot_map
                .assignments()
                .map(|(region, slot)| (region.to_owned(), slot))
                .collect();
        }
        loaded
    } else {
        AllocationState::default()
    };

    let (owner_pins, foreign_envs) = registry.schema4_reload_environment_pins(mod_id);
    for (key, env_id) in owner_pins {
        state.environments.entry(key).or_insert(env_id);
    }
    for env_id in foreign_envs {
        state
            .environments
            .entry(format!("__foreign/0x{env_id:08X}"))
            .or_insert(env_id);
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region_engine::{CityDimensionProfile, adopt_city_environment};

    fn write(root: &Path, relative: &str, text: &str) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    const SCHEMA2_SCRIPT_MOD: &str = "schemaVersion = 2\nformat = \"simoder.authoring\"\n\n[metadata]\nid = \"test.script\"\nname = \"Script\"\nauthor = \"Test\"\nversion = \"0.1.0\"\ndescription = \"non-region script mod\"\n\n[scripts]\nlanguage = \"luau\"\nentry = \"scripts/init.luau\"\nmemoryMiB = 8\nbudgetMs = 2\n";
    const SCHEMA4_REGION_MOD: &str =
        "schemaVersion = 4\ncontract = \"simoder.region\"\n\n[[regions]]\nname = \"testregion\"\n";

    fn write_valid_schema4_mod(root: &Path, city_a_side: u32, city_b_side: Option<u32>) {
        write(root, "mod.toml", SCHEMA4_REGION_MOD);
        write(
            root,
            "regions/testregion/region.toml",
            "name = \"testregion\"\nlevelNameKey = \"region.test.name\"\nlevelDescriptionKey = \"region.test.desc\"\nwidthMeters = 32768\nheightMeters = 32768\n",
        );
        let raster_a = if city_a_side >= 32768 { 4096 } else { 1024 };
        write(
            root,
            "regions/testregion/cities/alpha/city.toml",
            &format!(
                "name = \"alpha\"\nnameKey = \"city.alpha.name\"\ndescriptionKey = \"city.alpha.desc\"\nwidthMeters = {city_a_side}\nheightMeters = {city_a_side}\nrasterWidth = {raster_a}\nrasterHeight = {raster_a}\n"
            ),
        );
        if let Some(side_b) = city_b_side {
            let raster_b = if side_b >= 32768 { 4096 } else { 1024 };
            write(
                root,
                "regions/testregion/cities/beta/city.toml",
                &format!(
                    "name = \"beta\"\nnameKey = \"city.beta.name\"\ndescriptionKey = \"city.beta.desc\"\nwidthMeters = {side_b}\nheightMeters = {side_b}\nrasterWidth = {raster_b}\nrasterHeight = {raster_b}\n"
                ),
            );
        }
    }

    #[test]
    fn non_region_script_mods_keep_hot_reloading() {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "mod.toml", SCHEMA2_SCRIPT_MOD);
        write(
            root.path(),
            "scripts/init.luau",
            "return { onEnable = function() end }\n",
        );
        let decision = region_reload_decision(root.path());
        assert_eq!(decision, RegionReloadDecision::Allow);
        assert!(decision.is_allowed());
        assert_eq!(decision.refusal_reason("test.script"), None);

        let registry = RegionEnvironmentRegistry::new();
        assert_eq!(
            evaluate_region_hot_reload("test.script", 2, root.path(), &registry).unwrap(),
            RegionDraftAction::ScriptedOnly
        );
    }

    #[test]
    fn missing_directory_and_plain_directories_are_not_region_declarations() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(
            region_reload_decision(root.path()),
            RegionReloadDecision::Allow
        );
        assert_eq!(
            region_reload_decision(&root.path().join("does-not-exist")),
            RegionReloadDecision::Allow
        );
        write(root.path(), "nested/region.toon", "name = \"nested\"\n");
        write(root.path(), "mod.toml", SCHEMA2_SCRIPT_MOD);
        assert_eq!(
            region_reload_decision(root.path()),
            RegionReloadDecision::Allow
        );
    }

    #[test]
    fn malformed_legacy_and_schema4_declarations_fail_closed_with_named_reason() {
        let registry = RegionEnvironmentRegistry::new();

        // Malformed legacy region.toon (unknown top-level key).
        let legacy = tempfile::tempdir().unwrap();
        write(legacy.path(), "mod.toml", SCHEMA2_SCRIPT_MOD);
        write(legacy.path(), "region.toon", "name = \"superflat\"\n");
        let err = evaluate_region_hot_reload("simoder.superflat", 2, legacy.path(), &registry)
            .expect_err("malformed region.toon must fail closed");
        assert!(err.starts_with(REGION_HOT_RELOAD_REFUSED), "{err}");
        assert!(err.contains("simoder.superflat"), "{err}");
        assert!(err.contains("legacy region.toon"), "{err}");

        // Directory named region.toon fails closed.
        let dir_entry = tempfile::tempdir().unwrap();
        fs::create_dir(dir_entry.path().join("region.toon")).unwrap();
        let err = evaluate_region_hot_reload("simoder.dir", 2, dir_entry.path(), &registry)
            .expect_err("region.toon directory must fail closed");
        assert!(err.starts_with(REGION_HOT_RELOAD_REFUSED), "{err}");

        // Malformed schema-4 manifest fails closed.
        let malformed = tempfile::tempdir().unwrap();
        write(
            malformed.path(),
            "mod.toml",
            "schemaVersion = 4\ncontract = [broken\n",
        );
        let err = evaluate_region_hot_reload("simoder.s4", 2, malformed.path(), &registry)
            .expect_err("malformed schema-4 mod.toml must fail closed");
        assert!(err.starts_with(REGION_HOT_RELOAD_REFUSED), "{err}");
        assert!(err.contains("schema-4 mod.toml"), "{err}");
    }

    #[test]
    fn valid_legacy_reload_classifies_no_city_session_safe_and_structural_changes() {
        let registry = RegionEnvironmentRegistry::new();
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "mod.toml", SCHEMA2_SCRIPT_MOD);
        write(
            root.path(),
            "region.toon",
            "region:\n  id: superflat\n  city[2]{box,environment,sideMeters}:\n    box-a,3776914469,8192\n    box-b,3776914470,4096\n",
        );

        // 1. No active city -> ApplyDeclaredLive with preserved_active_city = None.
        let action = evaluate_region_hot_reload("mod.sf", 2, root.path(), &registry).unwrap();
        assert!(matches!(
            action,
            RegionDraftAction::ApplyDeclaredLive {
                preserved_active_city: None,
                ref declared_profiles,
                ..
            } if declared_profiles.len() == 2
        ));
        assert!(
            registry
                .commit_region_reload("mod.sf", 2, action, &[])
                .unwrap()
                .is_none()
        );
        assert_eq!(registry.owner_profiles("mod.sf").len(), 2);

        // 2. Activate box-a (8192 m) and edit ONLY box-b (4096 -> 8192) -> session-safe!
        assert!(adopt_city_environment(&registry, 3_776_914_469).is_custom());
        write(
            root.path(),
            "region.toon",
            "region:\n  id: superflat\n  city[2]{box,environment,sideMeters}:\n    box-a,3776914469,8192\n    box-b,3776914470,8192\n",
        );
        let action = evaluate_region_hot_reload("mod.sf", 3, root.path(), &registry).unwrap();
        assert!(matches!(
            action,
            RegionDraftAction::ApplyDeclaredLive {
                preserved_active_city: Some(3_776_914_469),
                ..
            }
        ));
        assert!(
            registry
                .commit_region_reload("mod.sf", 3, action, &[])
                .unwrap()
                .is_none()
        );
        assert_eq!(
            registry.get_profile(3_776_914_470).map(|p| p.side_meters()),
            Some(8192)
        );
        assert_eq!(
            registry.active_profile().map(|p| p.side_meters()),
            Some(8192)
        );

        // 3. Edit active box-a from 8192 -> 4096 -> StagePendingNextLoad!
        write(
            root.path(),
            "region.toon",
            "region:\n  id: superflat\n  city[2]{box,environment,sideMeters}:\n    box-a,3776914469,4096\n    box-b,3776914470,8192\n",
        );
        let action = evaluate_region_hot_reload("mod.sf", 4, root.path(), &registry).unwrap();
        let RegionDraftAction::StagePendingNextLoad(pending) = action else {
            panic!("expected StagePendingNextLoad, got {action:?}");
        };
        assert!(
            pending
                .changed_fields
                .contains(&StructuralChangeField::CityDimensions)
        );
        assert_eq!(pending.active_city.environment_id, 3_776_914_469);
    }

    #[test]
    fn valid_schema4_reload_preserves_pins_and_detects_structural_changes() {
        let registry = RegionEnvironmentRegistry::new();
        let root = tempfile::tempdir().unwrap();
        write_valid_schema4_mod(root.path(), 8192, Some(4096));

        // Seed live registry as if startup mounted alpha (8192 m) at 0x534D_0000 and beta at 0x534D_0001.
        registry
            .register_declared_city_profile_with_identity(
                "mod.s4",
                0x534D_0000,
                CityDimensionProfile::new(8192, 512, 1024, 1024, 4096).unwrap(),
                DeclaredCityIdentity {
                    region_id: "testregion".into(),
                    city_id: "alpha".into(),
                    raster_class: Some((1024, 1024)),
                    declared_rasters: Default::default(),
                },
            )
            .unwrap();
        registry
            .register_declared_city_profile_with_identity(
                "mod.s4",
                0x534D_0001,
                CityDimensionProfile::new(4096, 256, 512, 512, 2048).unwrap(),
                DeclaredCityIdentity {
                    region_id: "testregion".into(),
                    city_id: "beta".into(),
                    raster_class: Some((1024, 1024)),
                    declared_rasters: Default::default(),
                },
            )
            .unwrap();

        let region_group = u64::from(RetailTemplate::for_region("testregion").region_group());
        registry
            .provision_environment_alias("mod.s4", 0x534D_0000, region_group)
            .unwrap();

        // Active alpha (8192 m), change beta to 8192 m -> session-safe!
        assert!(adopt_city_environment(&registry, 0x534D_0000).is_custom());
        write_valid_schema4_mod(root.path(), 8192, Some(8192));
        let action = evaluate_region_hot_reload("mod.s4", 2, root.path(), &registry).unwrap();
        assert!(matches!(
            action,
            RegionDraftAction::ApplyDeclaredLive {
                preserved_active_city: Some(0x534D_0000),
                ..
            }
        ));

        // Resize active alpha to 4096 m -> StagePendingNextLoad!
        write_valid_schema4_mod(root.path(), 4096, Some(8192));
        let action = evaluate_region_hot_reload("mod.s4", 3, root.path(), &registry).unwrap();
        let RegionDraftAction::StagePendingNextLoad(pending) = action else {
            panic!("expected StagePendingNextLoad, got {action:?}");
        };
        assert!(
            pending
                .changed_fields
                .contains(&StructuralChangeField::CityDimensions)
        );
        assert_eq!(pending.active_city.environment_id, 0x534D_0000);
        assert_eq!(pending.active_city.region_id.as_deref(), Some("testregion"));
        assert_eq!(pending.active_city.city_id.as_deref(), Some("alpha"));
    }

    #[test]
    fn removing_declaration_file_while_active_stages_active_city_removed() {
        let registry = RegionEnvironmentRegistry::new();
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "mod.toml", SCHEMA2_SCRIPT_MOD);
        write(
            root.path(),
            "region.toon",
            "region:\n  id: superflat\n  city[1]{box,environment,sideMeters}:\n    box-a,3776914469,8192\n",
        );

        let initial = evaluate_region_hot_reload("mod.sf", 1, root.path(), &registry).unwrap();
        assert!(
            registry
                .commit_region_reload("mod.sf", 1, initial, &[])
                .unwrap()
                .is_none()
        );
        assert!(adopt_city_environment(&registry, 3_776_914_469).is_custom());

        // Delete region.toon while the declared city is loaded -> must NOT return ScriptedOnly.
        fs::remove_file(root.path().join("region.toon")).unwrap();
        let action = evaluate_region_hot_reload("mod.sf", 2, root.path(), &registry).unwrap();
        let RegionDraftAction::StagePendingNextLoad(pending) = action else {
            panic!("expected StagePendingNextLoad on removed declaration, got {action:?}");
        };
        assert_eq!(
            pending.changed_fields,
            vec![StructuralChangeField::ActiveCityRemoved]
        );
        assert!(pending.declared_profiles.is_empty());
        assert_eq!(pending.active_city.environment_id, 3_776_914_469);
    }
}
