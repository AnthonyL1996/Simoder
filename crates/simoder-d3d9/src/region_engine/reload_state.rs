#![forbid(unsafe_code)]

//! Typed state machine and structural diffing for hybrid live hot-reload of region-declaring mods.
//!
//! When a mod declaring a region (`region.toon` or Schema 4 `mod.toml`) hot-reloads while a city is
//! loaded, the engine must never silently prune the owner's declared profiles or degrade active
//! city scalars back to vanilla `2048 m`. This module defines the single-source domain types for:
//!
//! - identifying declared city profiles (`DeclaredCityIdentity`, `DeclaredRegionProfile`);
//! - classifying structural changes against the currently loaded city (`StructuralChangeField`,
//!   `diff_active_city_structural_changes`);
//! - staging structural updates for the next city load or return to menu (`PendingRegionReload`,
//!   [`REGION_RELOAD_PENDING_NEXT_LOAD`]); and
//! - exposing typed reload outcomes (`RegionReloadStatus`, `RegionDraftAction`) to the host,
//!   `Simoder-Base`, and tests.

use std::collections::BTreeMap;
use std::fmt;

use serde::Serialize;
use strum::{EnumString, IntoStaticStr, VariantArray};

use super::profile::CityDimensionProfile;

/// Stable named status/warning prefix emitted when a region-declaring mod reload contains
/// structural changes affecting the currently loaded city and is staged as `pending_next_load`.
pub const REGION_RELOAD_PENDING_NEXT_LOAD: &str = "REGION_RELOAD_PENDING_NEXT_LOAD";

/// Which region declaration format produced a reloaded profile set.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    IntoStaticStr,
    EnumString,
    VariantArray,
    Serialize,
)]
#[strum(serialize_all = "kebab-case")]
#[serde(rename_all = "kebab-case")]
pub enum RegionDeclarationKind {
    /// Legacy `region.toon` document at the mod root.
    LegacyRegionToon,
    /// Schema 4 `mod.toml` (`schemaVersion = 4`, `contract = "simoder.region"`).
    Schema4Manifest,
}

impl RegionDeclarationKind {
    /// Stable kebab-case identifier for logs and serialized status payloads.
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

impl fmt::Display for RegionDeclarationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Structural parameter of a currently loaded city that cannot be mutated in place during a live
/// session without risking silent dimension degradation or native memory mismatch.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    IntoStaticStr,
    EnumString,
    VariantArray,
    Serialize,
)]
#[strum(serialize_all = "kebab-case")]
#[serde(rename_all = "kebab-case")]
pub enum StructuralChangeField {
    /// Active city's horizontal extent (`widthMeters` / `heightMeters` / `sideMeters`).
    CityDimensions,
    /// Active city's `environment_id` changed to a different host environment group.
    EnvironmentId,
    /// Active city's profile was removed from the reloaded region declaration.
    ActiveCityRemoved,
    /// Active city's secondary simulation grid side (`ecoSide`).
    EcoSide,
    /// Active city's original height-field side (`f0Side`).
    F0Side,
    /// Active city's Bullet/terrain physics face resolution (`physicsFace`).
    PhysicsFace,
    /// Active city's terrain control-map render-target side (`controlRtSide`).
    ControlRtSide,
    /// Active city's effective layer-density variant (`layerVariant`).
    LayerVariant,
    /// Active city's authored raster class (`rasterWidth` / `rasterHeight`) or declared per-role
    /// raster dimensions (`[rasters]`).
    RasterDimensions,
    /// Active city's provisioned declared-region environment alias (`region_environment`).
    RegionEnvironment,
}

impl StructuralChangeField {
    /// Stable kebab-case field identifier for structured logs and Base queries.
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

impl fmt::Display for StructuralChangeField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Declaration identity and authored raster metadata recorded alongside a declared city profile.
///
/// Stored on each declared profile in [`super::profile::RegionEnvironmentRegistry`] so a later
/// hot-reload can match cities by `(region_id, city_id)` when `environment_id` changes and detect
/// authored raster-class edits (`rasterWidth` / `rasterHeight` / `[rasters]`) that do not change
/// [`CityDimensionProfile`] alone.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeclaredCityIdentity {
    /// Declared region identifier (`region.id` or Schema 4 `region.toml` `name`).
    pub region_id: String,
    /// Declared city identifier (`city.box` or Schema 4 `city.toml` `name`).
    pub city_id: String,
    /// Authored Schema 4 raster class `(rasterWidth, rasterHeight)`, when declared.
    pub raster_class: Option<(u32, u32)>,
    /// Authored per-role data-raster sides (`[rasters]` table), keyed by role name.
    pub declared_rasters: BTreeMap<String, u32>,
}

/// Complete validated city profile entry produced by re-reading a mod's region declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredRegionProfile {
    /// Host `environment_id` keying this city in [`super::profile::RegionEnvironmentRegistry`].
    pub environment_id: u64,
    /// Validated dimension profile with its effective [`super::profile::LayerVariant`] resolved.
    pub profile: CityDimensionProfile,
    /// Provisioned declared-region environment alias (`region_group`), when known.
    pub region_environment: Option<u64>,
    /// Declaration identity and authored raster dimensions for structural diffing.
    pub identity: DeclaredCityIdentity,
}

/// Snapshot of the currently loaded city kept untouched while a structural reload is pending.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveCitySnapshot {
    /// Host `environment_id` of the currently loaded city.
    pub environment_id: u64,
    /// Declared region identifier, when recorded on the active profile.
    pub region_id: Option<String>,
    /// Declared city/box identifier, when recorded on the active profile.
    pub city_id: Option<String>,
    /// Active profile kept untouched in memory for the remainder of the current city session.
    pub preserved_profile: CityDimensionProfile,
}

/// Staged region declaration waiting for the next city load or return to menu (`pending_next_load`).
///
/// Held in [`super::profile::RegionEnvironmentRegistry`] keyed by `mod_id` until the active city
/// session ends (`clear_city_scope`, `clear_active_environment`, `adopt_load_dispatch_decision`,
/// or switching to a different city), at which point the staged profiles replace the owner's live
/// profiles atomically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingRegionReload {
    /// Stable event code (`REGION_RELOAD_PENDING_NEXT_LOAD`).
    pub code: &'static str,
    /// Owning mod identifier.
    pub mod_id: String,
    /// Reloaded generation number that staged this update.
    pub generation: u64,
    /// Declaration format that produced this staged set.
    pub declaration: RegionDeclarationKind,
    /// Currently loaded city that forced deferral and remains untouched in memory.
    pub active_city: ActiveCitySnapshot,
    /// Structural fields that changed for `active_city` (non-empty, sorted, deduplicated).
    pub changed_fields: Vec<StructuralChangeField>,
    /// Complete validated profile set applied when the pending reload is promoted.
    #[serde(skip)]
    pub declared_profiles: Vec<DeclaredRegionProfile>,
    /// Additional scripted `api.engine.registerRegionEnvironment` entries staged alongside the
    /// declaration, if any.
    #[serde(skip)]
    pub scripted_profiles: Vec<(u64, CityDimensionProfile)>,
}

impl PendingRegionReload {
    /// Construct a new staged pending reload notice for `mod_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mod_id: impl Into<String>,
        generation: u64,
        declaration: RegionDeclarationKind,
        active_city: ActiveCitySnapshot,
        mut changed_fields: Vec<StructuralChangeField>,
        declared_profiles: Vec<DeclaredRegionProfile>,
        scripted_profiles: Vec<(u64, CityDimensionProfile)>,
    ) -> Self {
        changed_fields.sort_unstable();
        changed_fields.dedup();
        Self {
            code: REGION_RELOAD_PENDING_NEXT_LOAD,
            mod_id: mod_id.into(),
            generation,
            declaration,
            active_city,
            changed_fields,
            declared_profiles,
            scripted_profiles,
        }
    }

    /// Render the structured `REGION_RELOAD_PENDING_NEXT_LOAD` warning message naming the mod,
    /// active city, preserved side, and changed structural fields.
    pub fn warning_message(&self) -> String {
        let city_label = match (&self.active_city.region_id, &self.active_city.city_id) {
            (Some(region), Some(city)) if !region.is_empty() && !city.is_empty() => {
                format!(
                    "{region}/{city} (env=0x{:08X})",
                    self.active_city.environment_id
                )
            }
            _ => format!("env=0x{:08X}", self.active_city.environment_id),
        };
        let fields = self
            .changed_fields
            .iter()
            .map(|field| field.as_str())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{REGION_RELOAD_PENDING_NEXT_LOAD}: mod='{}' generation={} declaration={} \
             active_city={} preserved_side={}m changed_fields=[{fields}] \
             (active city profile preserved in live session; updated declaration staged for next \
             city load or return to menu)",
            self.mod_id,
            self.generation,
            self.declaration.as_str(),
            city_label,
            self.active_city.preserved_profile.side_meters(),
        )
    }
}

/// Typed status of the most recent region-mod hot-reload for one owner, queryable by host/Base.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
pub enum RegionReloadStatus {
    /// Reloaded declaration applied live while no city owned by this mod was loaded.
    #[serde(rename_all = "camelCase")]
    AppliedLive {
        /// Reloaded generation number.
        generation: u64,
        /// Number of declared city profiles now live for this owner.
        profile_count: usize,
    },
    /// Reloaded declaration applied live while an active city owned by this mod stayed loaded and
    /// untouched (no structural parameters of the active city changed).
    #[serde(rename_all = "camelCase")]
    AppliedLiveSessionSafe {
        /// Reloaded generation number.
        generation: u64,
        /// Active city environment preserved intact in memory.
        preserved_environment_id: u64,
        /// Number of declared city profiles now live for this owner.
        profile_count: usize,
    },
    /// Structural change to the currently loaded city: active city preserved untouched in memory
    /// and updated declaration staged until next city load or return to menu.
    PendingNextLoad(PendingRegionReload),
    /// A previously staged `PendingNextLoad` declaration was promoted and applied automatically
    /// on city unload or next city load.
    #[serde(rename_all = "camelCase")]
    PromotedOnNextLoad {
        /// Generation whose staged profiles were promoted.
        generation: u64,
        /// Number of declared city profiles promoted into live state.
        profile_count: usize,
    },
}

/// How a [`crate::base_bridge::ModReloadDraft`] updates the owner's profiles in
/// [`super::profile::RegionEnvironmentRegistry`].
///
/// Ordinary script mods replace their scripted `api.engine.registerRegionEnvironment` entries
/// directly ([`Self::ScriptedOnly`]). Region-declaring mods carry their validated declaration so
/// publication either applies the reloaded declaration live without pruning declared profiles
/// ([`Self::ApplyDeclaredLive`]) or preserves the currently loaded city's active profile intact
/// while staging the updated declaration as `pending_next_load` ([`Self::StagePendingNextLoad`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum RegionDraftAction {
    /// Non-region mod: exact-replace `owner`'s profiles with `draft.region_environments`.
    #[default]
    ScriptedOnly,
    /// Region-declaring mod with no structural conflict against an active loaded city:
    /// apply the validated declared profiles live without pruning the active city profile.
    ApplyDeclaredLive {
        /// Declaration format that produced these profiles.
        declaration: RegionDeclarationKind,
        /// Validated declared city profiles to apply atomically for `owner`.
        declared_profiles: Vec<DeclaredRegionProfile>,
        /// Active city owned by this mod that is preserved intact during a session-safe reload.
        preserved_active_city: Option<u64>,
    },
    /// Region-declaring mod whose reloaded declaration structurally changes the currently loaded
    /// city: keep `owner`'s live profiles and active city scalars untouched in memory, and stage
    /// the updated declaration as `pending_next_load`.
    StagePendingNextLoad(PendingRegionReload),
}

/// Live view of the currently loaded city owned by a reloading mod, passed into
/// [`diff_active_city_structural_changes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveActiveCityProfile {
    /// Active city's host `environment_id`.
    pub environment_id: u64,
    /// Live dimension profile currently active in memory.
    pub profile: CityDimensionProfile,
    /// Provisioned declared-region alias currently attached to the active profile.
    pub region_environment: Option<u64>,
    /// Declaration identity and raster metadata recorded when the profile was registered.
    pub identity: Option<DeclaredCityIdentity>,
}

impl LiveActiveCityProfile {
    /// Project this live profile into an [`ActiveCitySnapshot`] for status/warning reporting.
    pub fn to_snapshot(&self) -> ActiveCitySnapshot {
        ActiveCitySnapshot {
            environment_id: self.environment_id,
            region_id: self
                .identity
                .as_ref()
                .map(|identity| identity.region_id.clone())
                .filter(|name| !name.is_empty()),
            city_id: self
                .identity
                .as_ref()
                .map(|identity| identity.city_id.clone())
                .filter(|name| !name.is_empty()),
            preserved_profile: self.profile,
        }
    }
}

/// Compare the currently loaded city (`active`) against a newly validated declaration
/// (`reloaded`) and return every structural field that changed.
///
/// An empty vector means the reload is **session-safe**: scripts, locale, metadata, icons, or
/// profiles of *other* non-loaded cities/regions may have changed, while the currently loaded
/// city's structural parameters remain identical.
pub fn diff_active_city_structural_changes(
    active: &LiveActiveCityProfile,
    reloaded: &[DeclaredRegionProfile],
) -> Vec<StructuralChangeField> {
    let Some(matching) = reloaded
        .iter()
        .find(|candidate| candidate.environment_id == active.environment_id)
    else {
        // Check whether the same `(region_id, city_id)` still exists under a different
        // `environment_id` so diagnostics distinguish an environment change from a city removal.
        let renamed_environment = active.identity.as_ref().is_some_and(|prev| {
            !prev.region_id.is_empty()
                && !prev.city_id.is_empty()
                && reloaded.iter().any(|candidate| {
                    candidate.identity.region_id == prev.region_id
                        && candidate.identity.city_id == prev.city_id
                })
        });
        return vec![if renamed_environment {
            StructuralChangeField::EnvironmentId
        } else {
            StructuralChangeField::ActiveCityRemoved
        }];
    };

    let mut changed = Vec::new();
    let prev = active.profile;
    let next = matching.profile;
    if prev.side_meters() != next.side_meters() {
        changed.push(StructuralChangeField::CityDimensions);
    }
    if prev.eco_side() != next.eco_side() {
        changed.push(StructuralChangeField::EcoSide);
    }
    if prev.f0_side() != next.f0_side() {
        changed.push(StructuralChangeField::F0Side);
    }
    if prev.physics_face() != next.physics_face() {
        changed.push(StructuralChangeField::PhysicsFace);
    }
    if prev.control_rt_side() != next.control_rt_side() {
        changed.push(StructuralChangeField::ControlRtSide);
    }
    if prev.layer_variant() != next.layer_variant() {
        changed.push(StructuralChangeField::LayerVariant);
    }
    if let Some(prev_identity) = &active.identity {
        let raster_class_changed = prev_identity.raster_class != matching.identity.raster_class;
        let declared_rasters_changed =
            prev_identity.declared_rasters != matching.identity.declared_rasters;
        if raster_class_changed || declared_rasters_changed {
            changed.push(StructuralChangeField::RasterDimensions);
        }
    }
    if active.region_environment != matching.region_environment {
        changed.push(StructuralChangeField::RegionEnvironment);
    }
    changed.sort_unstable();
    changed.dedup();
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile_8k() -> CityDimensionProfile {
        CityDimensionProfile::new(8192, 512, 1024, 512, 2048)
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

    fn active_city(env: u64, profile: CityDimensionProfile) -> LiveActiveCityProfile {
        LiveActiveCityProfile {
            environment_id: env,
            profile,
            region_environment: Some(0x6BEC_5DFF),
            identity: Some(DeclaredCityIdentity {
                region_id: "superflat".into(),
                city_id: "east".into(),
                raster_class: Some((1024, 1024)),
                declared_rasters: BTreeMap::from([("terrain.water".into(), 1024)]),
            }),
        }
    }

    #[test]
    fn identical_active_city_with_modified_sibling_is_session_safe() {
        let active = active_city(0x534D_0000, profile_8k());
        let reloaded = vec![
            DeclaredRegionProfile {
                environment_id: 0x534D_0000,
                profile: profile_8k(),
                region_environment: Some(0x6BEC_5DFF),
                identity: active.identity.clone().unwrap(),
            },
            DeclaredRegionProfile {
                environment_id: 0x534D_0001,
                profile: profile_4k(),
                region_environment: Some(0x6BEC_5DFF),
                identity: DeclaredCityIdentity {
                    region_id: "superflat".into(),
                    city_id: "west".into(),
                    raster_class: Some((1024, 1024)),
                    declared_rasters: BTreeMap::new(),
                },
            },
        ];
        assert!(diff_active_city_structural_changes(&active, &reloaded).is_empty());
    }

    #[test]
    fn dimension_raster_environment_and_removal_changes_are_classified() {
        let active = active_city(0x534D_0000, profile_8k());

        // Dimension change 8 km -> 4 km.
        let resized = vec![DeclaredRegionProfile {
            environment_id: 0x534D_0000,
            profile: profile_4k(),
            region_environment: Some(0x6BEC_5DFF),
            identity: active.identity.clone().unwrap(),
        }];
        let diff = diff_active_city_structural_changes(&active, &resized);
        assert!(diff.contains(&StructuralChangeField::CityDimensions), "{diff:?}");
        assert!(diff.contains(&StructuralChangeField::EcoSide), "{diff:?}");
        assert!(diff.contains(&StructuralChangeField::F0Side), "{diff:?}");

        // Raster-class change only.
        let mut raster_identity = active.identity.clone().unwrap();
        raster_identity.raster_class = Some((2048, 2048));
        let raster_changed = vec![DeclaredRegionProfile {
            environment_id: 0x534D_0000,
            profile: profile_8k(),
            region_environment: Some(0x6BEC_5DFF),
            identity: raster_identity,
        }];
        assert_eq!(
            diff_active_city_structural_changes(&active, &raster_changed),
            vec![StructuralChangeField::RasterDimensions]
        );

        // Environment id changed for the same (region_id, city_id).
        let env_changed = vec![DeclaredRegionProfile {
            environment_id: 0x534D_0099,
            profile: profile_8k(),
            region_environment: Some(0x6BEC_5DFF),
            identity: active.identity.clone().unwrap(),
        }];
        assert_eq!(
            diff_active_city_structural_changes(&active, &env_changed),
            vec![StructuralChangeField::EnvironmentId]
        );

        // Active city removed entirely.
        assert_eq!(
            diff_active_city_structural_changes(&active, &[]),
            vec![StructuralChangeField::ActiveCityRemoved]
        );

        // Region environment alias dropped (Some -> None) is flagged.
        let alias_dropped = vec![DeclaredRegionProfile {
            environment_id: 0x534D_0000,
            profile: profile_8k(),
            region_environment: None,
            identity: active.identity.clone().unwrap(),
        }];
        assert_eq!(
            diff_active_city_structural_changes(&active, &alias_dropped),
            vec![StructuralChangeField::RegionEnvironment]
        );

        // Migrating legacy (raster_class: None) -> Schema 4 (Some) is flagged as RasterDimensions.
        let mut legacy_active = active.clone();
        legacy_active.identity.as_mut().unwrap().raster_class = None;
        let schema4_migrated = vec![DeclaredRegionProfile {
            environment_id: 0x534D_0000,
            profile: profile_8k(),
            region_environment: Some(0x6BEC_5DFF),
            identity: active.identity.clone().unwrap(),
        }];
        assert_eq!(
            diff_active_city_structural_changes(&legacy_active, &schema4_migrated),
            vec![StructuralChangeField::RasterDimensions]
        );
    }

    #[test]
    fn pending_reload_warning_names_mod_active_city_and_changed_fields() {
        let active = active_city(0xE11F_2425, profile_8k());
        let pending = PendingRegionReload::new(
            "simoder.superflat",
            3,
            RegionDeclarationKind::LegacyRegionToon,
            active.to_snapshot(),
            vec![
                StructuralChangeField::EcoSide,
                StructuralChangeField::CityDimensions,
                StructuralChangeField::CityDimensions,
            ],
            Vec::new(),
            Vec::new(),
        );
        let msg = pending.warning_message();
        assert!(msg.starts_with(REGION_RELOAD_PENDING_NEXT_LOAD), "{msg}");
        assert!(msg.contains("simoder.superflat"), "{msg}");
        assert!(msg.contains("superflat/east (env=0xE11F2425)"), "{msg}");
        assert!(msg.contains("preserved_side=8192m"), "{msg}");
        assert!(
            msg.contains("changed_fields=[city-dimensions,eco-side]"),
            "{msg}"
        );
    }
}
