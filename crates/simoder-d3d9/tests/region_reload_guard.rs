use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use simoder_d3d9::region_engine::activation::{CityScopeSource, adopt_load_dispatch_decision};
use simoder_d3d9::region_engine::{
    CityDimensionProfile, CityEnvironment, CityEnvironmentDecision, DeclaredCityIdentity,
    EnvironmentSource, REGION_RELOAD_PENDING_NEXT_LOAD, RegionReloadStatus, StructuralChangeField,
    adopt_city_environment, clear_city_scope, global_region_registry,
};
use simoder_d3d9::{
    BaseRuntimeHost, IntegratedSimoderRuntime, REGION_HOT_RELOAD_REFUSED, RuntimeOnlyModsBackend,
    UiStateHost,
};

/// Serializes integration tests that mutate the process-wide `global_region_registry()` active
/// city selection.
static GLOBAL_REGISTRY_LOCK: Mutex<()> = Mutex::new(());

fn simoder_base_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("SIMODER_BASE_DIR") {
        return PathBuf::from(dir);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    {
        let rel = "Simoder-Base";
        let candidate = root.join(rel);
        if candidate.join("mod.toml").is_file() {
            return candidate;
        }
    }
    root.join("Simoder-Base")
}

fn write(root: &Path, relative: &str, text: &str) {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, text).unwrap();
}

fn schema2_manifest(id: &str) -> String {
    format!(
        "schemaVersion = 2\nformat = \"simoder.authoring\"\n\n\
         [metadata]\nid = \"{id}\"\nname = \"Region Mod\"\nauthor = \"Test\"\n\
         version = \"0.1.0\"\ndescription = \"region reload test mod\"\n\n\
         [scripts]\nlanguage = \"luau\"\nentry = \"scripts/init.luau\"\n\
         memoryMiB = 8\nbudgetMs = 2\n"
    )
}

fn write_valid_schema4_region(root: &Path, region_name: &str, alpha_side: u32, beta_side: u32) {
    write(
        root,
        "mod.toml",
        &format!(
            "schemaVersion = 4\ncontract = \"simoder.region\"\n\n\
             [[regions]]\nname = \"{region_name}\"\n"
        ),
    );
    write(
        root,
        &format!("regions/{region_name}/region.toml"),
        &format!(
            "name = \"{region_name}\"\nlevelNameKey = \"region.test.name\"\n\
             levelDescriptionKey = \"region.test.desc\"\n\
             widthMeters = 32768\nheightMeters = 32768\n"
        ),
    );
    let alpha_raster = if alpha_side >= 32768 { 4096 } else { 1024 };
    write(
        root,
        &format!("regions/{region_name}/cities/alpha/city.toml"),
        &format!(
            "name = \"alpha\"\nnameKey = \"city.alpha.name\"\n\
             descriptionKey = \"city.alpha.desc\"\n\
             widthMeters = {alpha_side}\nheightMeters = {alpha_side}\n\
             rasterWidth = {alpha_raster}\nrasterHeight = {alpha_raster}\n"
        ),
    );
    let beta_raster = if beta_side >= 32768 { 4096 } else { 1024 };
    write(
        root,
        &format!("regions/{region_name}/cities/beta/city.toml"),
        &format!(
            "name = \"beta\"\nnameKey = \"city.beta.name\"\n\
             descriptionKey = \"city.beta.desc\"\n\
             widthMeters = {beta_side}\nheightMeters = {beta_side}\n\
             rasterWidth = {beta_raster}\nrasterHeight = {beta_raster}\n"
        ),
    );
}

const SCRIPT: &str = "return { onEnable = function() end }\n";

fn active_side_meters() -> u32 {
    let bits = global_region_registry()
        .active_scalars()
        .side_meters_f32_bits
        .load(Ordering::Acquire);
    f32::from_bits(bits) as u32
}

#[test]
fn malformed_edited_region_manifests_fail_closed_and_keep_live_generation_and_profiles() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();
    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let entry = root.join("scripts/init.luau");
    let id = "test.regionmod.malformed";
    let environment = 0xE11F_2425_u64;

    write(root, "mod.toml", &schema2_manifest(id));
    write(root, "scripts/init.luau", SCRIPT);
    write(
        root,
        "region.toon",
        "region:\n  id: superflat\n  city[1]{box,environment,sideMeters}:\n    box-a,3776914469,8192\n",
    );

    let declared = CityDimensionProfile::new(8192, 512, 1024, 1024, 4096)
        .unwrap()
        .resolve_layer_variant()
        .expect("test profile resolves");
    global_region_registry()
        .register_declared_city_profile_with_identity(
            id,
            environment,
            declared,
            DeclaredCityIdentity {
                region_id: "superflat".into(),
                city_id: "box-a".into(),
                raster_class: None,
                declared_rasters: Default::default(),
            },
        )
        .unwrap();
    assert!(adopt_city_environment(global_region_registry(), environment).is_custom());
    assert_eq!(active_side_meters(), 8192);

    // Corrupt region.toon -> fail-closed refusal before staging/publishing.
    write(root, "region.toon", "name = \"superflat\"\n");
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function() print('edited') end }\n",
    );
    let published = AtomicUsize::new(0);
    let error = host
        .reload_luau_mod(id, 2, root, &entry, |draft| {
            published.fetch_add(1, Ordering::SeqCst);
            runtime.publish_mod_reload(draft)
        })
        .expect_err("malformed region.toon reload must fail closed");
    assert!(error.contains(REGION_HOT_RELOAD_REFUSED), "{error}");
    assert!(error.contains(id), "{error}");
    assert!(error.contains("legacy region.toon"), "{error}");
    assert_eq!(published.load(Ordering::SeqCst), 0);
    assert_eq!(
        global_region_registry().owner_profiles(id),
        vec![(environment, declared)],
        "live declared profile must stay intact"
    );
    assert_eq!(
        active_side_meters(),
        8192,
        "active city scalars must not degrade to 2048 m"
    );

    // Malformed / incomplete Schema 4 manifest also fails closed.
    let s4_package = tempfile::tempdir().unwrap();
    let s4_root = s4_package.path();
    write(
        s4_root,
        "mod.toml",
        "schemaVersion = 4\ncontract = \"simoder.region\"\n\n[[regions]]\nname = \"missing_dir\"\n",
    );
    write(s4_root, "scripts/init.luau", SCRIPT);
    let s4_entry = s4_root.join("scripts/init.luau");
    let s4_published = AtomicUsize::new(0);
    let s4_error = host
        .reload_luau_mod("test.schema4.broken", 2, s4_root, &s4_entry, |draft| {
            s4_published.fetch_add(1, Ordering::SeqCst);
            runtime.publish_mod_reload(draft)
        })
        .expect_err("incomplete schema-4 region mod must fail closed");
    assert!(s4_error.contains(REGION_HOT_RELOAD_REFUSED), "{s4_error}");
    assert!(s4_error.contains("schema-4 mod.toml"), "{s4_error}");
    assert_eq!(s4_published.load(Ordering::SeqCst), 0);

    clear_city_scope(
        global_region_registry(),
        "test-cleanup",
        CityScopeSource::CityObservation,
    );
    global_region_registry().unregister_owner_profiles(id);
}

#[test]
fn non_region_script_mods_continue_hot_reloading_unchanged() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();

    let script_package = tempfile::tempdir().unwrap();
    let script_root = script_package.path();
    let id = "test.scriptmod.nonregion";
    write(script_root, "mod.toml", &schema2_manifest(id));
    write(script_root, "scripts/init.luau", SCRIPT);
    let script_entry = script_root.join("scripts/init.luau");
    let published = AtomicUsize::new(0);
    host.reload_luau_mod(id, 2, script_root, &script_entry, |draft| {
        published.fetch_add(1, Ordering::SeqCst);
        runtime.publish_mod_reload(draft)
    })
    .expect("a non-region script mod must still hot reload");
    assert_eq!(published.load(Ordering::SeqCst), 1);
    assert_eq!(global_region_registry().region_reload_status(id), None);
}

#[test]
fn region_mod_reload_without_active_city_applies_live_without_pruning() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let registry = global_region_registry();
    clear_city_scope(registry, "test-setup", CityScopeSource::CityObservation);

    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();

    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let entry = root.join("scripts/init.luau");
    let id = "test.regionmod.no_city";
    let env_a = 0xE11F_3001_u64;
    let env_b = 0xE11F_3002_u64;

    write(root, "mod.toml", &schema2_manifest(id));
    write(root, "scripts/init.luau", SCRIPT);
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: highland\n  city[1]{{box,environment,sideMeters}}:\n    \
             box-a,{env_a},4096\n"
        ),
    );

    // Seed initial startup profile (4096 m) with NO active city loaded (menu / region view).
    registry
        .register_declared_city_profile_with_identity(
            id,
            env_a,
            CityDimensionProfile::new(4096, 256, 512, 512, 2048).unwrap(),
            DeclaredCityIdentity {
                region_id: "highland".into(),
                city_id: "box-a".into(),
                raster_class: None,
                declared_rasters: Default::default(),
            },
        )
        .unwrap();
    assert_eq!(registry.active_environment_id(), None);

    // Edit region.toon while in menu: resize box-a to 8192 m and add box-b at 2048 m.
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: highland\n  city[2]{{box,environment,sideMeters}}:\n    \
             box-a,{env_a},8192\n    \
             box-b,{env_b},2048\n"
        ),
    );
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function(api) api.uiActions.set('highland.loaded', true) end }\n",
    );

    host.reload_luau_mod(id, 2, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("region mod reload without active city must apply live");

    assert_eq!(
        registry.get_profile(env_a).map(|p| p.side_meters()),
        Some(8192),
        "box-a updated live without pruning"
    );
    assert_eq!(
        registry.get_profile(env_b).map(|p| p.side_meters()),
        Some(2048),
        "new box-b added live"
    );
    assert!(
        registry.state_environment_is_custom(env_b as u32),
        "declared 2 km city keeps declared_custom = true"
    );
    assert_eq!(
        registry.region_reload_status(id),
        Some(RegionReloadStatus::AppliedLive {
            generation: 2,
            profile_count: 2,
        })
    );
    assert_eq!(registry.pending_reload(id), None);
    assert_eq!(runtime.ui_actions().get("highland.loaded"), Some(&true));

    // Rollback check: if generation 3 fails inside publish, generation 2 profiles stay intact.
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: highland\n  city[1]{{box,environment,sideMeters}}:\n    \
             box-a,{env_a},4096\n"
        ),
    );
    let err = host
        .reload_luau_mod(id, 3, root, &entry, |_draft| {
            Err("simulated publish failure".into())
        })
        .expect_err("failed publish must reject generation 3");
    assert!(err.contains("simulated publish failure"), "{err}");
    assert_eq!(
        registry.get_profile(env_a).map(|p| p.side_meters()),
        Some(8192),
        "failed reload keeps generation 2 profile"
    );
    assert_eq!(registry.owner_profiles(id).len(), 2);

    registry.unregister_owner_profiles(id);
}

#[test]
fn region_mod_reload_in_active_city_with_session_safe_changes_preserves_active_profile() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let registry = global_region_registry();
    clear_city_scope(registry, "test-setup", CityScopeSource::CityObservation);

    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();

    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let entry = root.join("scripts/init.luau");
    let id = "test.regionmod.session_safe";
    let env_active = 0xE11F_4001_u64;
    let env_sibling = 0xE11F_4002_u64;
    let env_added = 0xE11F_4003_u64;

    write(root, "mod.toml", &schema2_manifest(id));
    write(root, "scripts/init.luau", SCRIPT);
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: valley\n  city[2]{{box,environment,sideMeters}}:\n    \
             active-city,{env_active},8192\n    \
             sibling-city,{env_sibling},4096\n"
        ),
    );

    // Apply initial declaration cleanly via reload while no city is active.
    host.reload_luau_mod(id, 1, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .unwrap();
    assert!(adopt_city_environment(registry, env_active).is_custom());
    assert!(registry.is_city_scope_custom());
    assert_eq!(active_side_meters(), 8192);

    // Edit scripts + sibling city (4096 -> 8192) + add a third non-active city while keeping
    // `active-city` structurally identical.
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: valley\n  city[3]{{box,environment,sideMeters}}:\n    \
             active-city,{env_active},8192\n    \
             sibling-city,{env_sibling},8192\n    \
             new-city,{env_added},4096\n"
        ),
    );
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function(api) api.uiActions.set('valley.v2', true) end }\n",
    );

    host.reload_luau_mod(id, 2, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("session-safe region mod reload must apply live");

    // Active city stays live at 8192 m with zero silent fallback to 2048 m.
    assert_eq!(registry.active_environment_id(), Some(env_active));
    assert!(registry.is_city_scope_custom());
    assert_eq!(
        registry.active_profile().map(|p| p.side_meters()),
        Some(8192)
    );
    assert_eq!(active_side_meters(), 8192);

    // Updated non-active cities and new script generation are live immediately.
    assert_eq!(
        registry.get_profile(env_sibling).map(|p| p.side_meters()),
        Some(8192)
    );
    assert_eq!(
        registry.get_profile(env_added).map(|p| p.side_meters()),
        Some(4096)
    );
    assert_eq!(runtime.ui_actions().get("valley.v2"), Some(&true));
    assert_eq!(
        registry.region_reload_status(id),
        Some(RegionReloadStatus::AppliedLiveSessionSafe {
            generation: 2,
            preserved_environment_id: env_active,
            profile_count: 3,
        })
    );
    assert_eq!(registry.pending_reload(id), None);

    clear_city_scope(registry, "test-cleanup", CityScopeSource::CityObservation);
    registry.unregister_owner_profiles(id);
}

#[test]
fn region_mod_reload_with_structural_change_stages_pending_next_load_and_promotes_on_transition() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let registry = global_region_registry();
    clear_city_scope(registry, "test-setup", CityScopeSource::CityObservation);

    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();

    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let entry = root.join("scripts/init.luau");
    let id = "test.regionmod.structural";
    let env_a = 0xE11F_5001_u64;
    let env_b = 0xE11F_5002_u64;

    write(root, "mod.toml", &schema2_manifest(id));
    write(root, "scripts/init.luau", SCRIPT);
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: coast\n  city[2]{{box,environment,sideMeters}}:\n    \
             alpha,{env_a},8192\n    \
             beta,{env_b},4096\n"
        ),
    );

    host.reload_luau_mod(id, 1, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .unwrap();
    assert!(adopt_city_environment(registry, env_a).is_custom());
    assert_eq!(active_side_meters(), 8192);

    // Structurally resize the currently loaded city `alpha` from 8192 m -> 4096 m.
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: coast\n  city[2]{{box,environment,sideMeters}}:\n    \
             alpha,{env_a},4096\n    \
             beta,{env_b},4096\n"
        ),
    );
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function(api)\n\
             api.uiActions.set('coast.gen2', true)\n\
         end }\n",
    );

    host.reload_luau_mod(id, 2, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("structural reload stages pending_next_load cleanly");

    // 1. Live active city stays 100% untouched at 8192 m (no silent degradation / no crash).
    assert_eq!(registry.active_environment_id(), Some(env_a));
    assert!(registry.is_city_scope_custom());
    assert_eq!(
        registry.active_profile().map(|p| p.side_meters()),
        Some(8192)
    );
    assert_eq!(
        registry.get_profile(env_a).map(|p| p.side_meters()),
        Some(8192)
    );
    assert_eq!(active_side_meters(), 8192);

    // 2. Script generation updated consistently.
    assert_eq!(runtime.ui_actions().get("coast.gen2"), Some(&true));

    // 3. Updated declaration staged as `pending_next_load` with explicit structured fields.
    let pending = registry
        .pending_reload(id)
        .expect("structural reload must stage pending_next_load");
    assert_eq!(pending.code, REGION_RELOAD_PENDING_NEXT_LOAD);
    assert_eq!(pending.mod_id, id);
    assert_eq!(pending.generation, 2);
    assert_eq!(pending.active_city.environment_id, env_a);
    assert_eq!(pending.active_city.region_id.as_deref(), Some("coast"));
    assert_eq!(pending.active_city.city_id.as_deref(), Some("alpha"));
    assert_eq!(pending.active_city.preserved_profile.side_meters(), 8192);
    assert!(
        pending
            .changed_fields
            .contains(&StructuralChangeField::CityDimensions),
        "{:?}",
        pending.changed_fields
    );
    assert!(matches!(
        registry.region_reload_status(id),
        Some(RegionReloadStatus::PendingNextLoad(_))
    ));

    // 4. Structured warning emitted to the runtime diagnostic log pipeline.
    let log_lines = runtime.logs().try_recent_tail(64).unwrap_or_default();
    assert!(
        log_lines.iter().any(|line| {
            line.contains("WARN")
                && line.contains(id)
                && line.contains(REGION_RELOAD_PENDING_NEXT_LOAD)
                && line.contains("coast/alpha")
                && line.contains("city-dimensions")
        }),
        "expected structured REGION_RELOAD_PENDING_NEXT_LOAD warning in logs: {log_lines:?}"
    );

    // 5. Idempotent CityObservation of the same loaded city must NOT prematurely promote.
    let same_city = adopt_city_environment(registry, env_a);
    assert!(same_city.is_custom());
    assert_eq!(active_side_meters(), 8192);
    assert!(registry.pending_reload(id).is_some());

    // 6. Queryable by Luau mod via `api.engine.getRegionReloadStatus()` (must see pending status).
    write(
        root,
        "scripts/probe.luau",
        "return { onEnable = function(api)\n\
             local status = api.engine.getRegionReloadStatus()\n\
             assert(status ~= nil and status.state == 'pending-next-load', 'missing pending status')\n\
             assert(status.code == 'REGION_RELOAD_PENDING_NEXT_LOAD', 'wrong code')\n\
             assert(status.activeCity.cityId == 'alpha', 'wrong activeCity')\n\
         end }\n",
    );
    host.run_sandboxed_mod_from_dir(id, id, 3, root, "probe", "onEnable")
        .expect("api.engine.getRegionReloadStatus must expose typed pending status");

    // 6b. If a subsequent structural reload's script throws in `onEnable`, the previous pending
    //     reload and live active city stay intact (atomic rollback).
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: coast\n  city[1]{{box,environment,sideMeters}}:\n    \
             beta,{env_b},4096\n"
        ),
    );
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function() error('script broke') end }\n",
    );
    let broken_err = host
        .reload_luau_mod(id, 4, root, &entry, |draft| {
            runtime.publish_mod_reload(draft)
        })
        .expect_err("script error must reject generation 4");
    assert!(broken_err.contains("script broke"), "{broken_err}");
    assert_eq!(active_side_meters(), 8192);
    assert_eq!(
        registry.pending_reload(id).map(|p| p.generation),
        Some(2),
        "failed generation 4 keeps generation 2 pending_next_load intact"
    );

    // 7. Return to menu (`clear_city_scope`) automatically promotes `pending_next_load`.
    clear_city_scope(registry, "return-to-menu", CityScopeSource::CityObservation);
    assert_eq!(registry.pending_reload(id), None);
    assert_eq!(
        registry.get_profile(env_a).map(|p| p.side_meters()),
        Some(4096),
        "staged 4096 m profile promoted on return to menu"
    );
    assert_eq!(
        registry.region_reload_status(id),
        Some(RegionReloadStatus::PromotedOnNextLoad {
            generation: 2,
            profile_count: 2,
        })
    );

    // 8. Entering the city again activates the newly promoted 4096 m profile!
    assert!(adopt_city_environment(registry, env_a).is_custom());
    assert_eq!(active_side_meters(), 4096);

    // 8b. Removing the active city while loaded preserves it live and stages `ActiveCityRemoved`,
    //     then removes it upon returning to menu.
    write(root, "scripts/init.luau", SCRIPT);
    host.reload_luau_mod(id, 5, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("removing active city stages pending_next_load");
    assert_eq!(active_side_meters(), 4096, "removed active city stays live");
    let removal_pending = registry.pending_reload(id).expect("removal staged");
    assert_eq!(
        removal_pending.changed_fields,
        vec![StructuralChangeField::ActiveCityRemoved]
    );
    clear_city_scope(registry, "return-after-remove", CityScopeSource::CityObservation);
    assert_eq!(registry.get_profile(env_a), None, "env_a removed after return to menu");
    assert_eq!(registry.get_profile(env_b).map(|p| p.side_meters()), Some(4096));

    // 9. Also verify direct next-load promotion via `adopt_load_dispatch_decision` for active
    //    city removal in Schema 4!
    clear_city_scope(registry, "test-cleanup-1", CityScopeSource::CityObservation);
    registry.unregister_owner_profiles(id);

    let s4_package = tempfile::tempdir().unwrap();
    let s4_root = s4_package.path();
    let s4_id = "test.schema4.structural";
    let s4_entry = s4_root.join("scripts/init.luau");
    write_valid_schema4_region(s4_root, "delta", 8192, 4096);
    write(s4_root, "scripts/init.luau", SCRIPT);

    host.reload_luau_mod(s4_id, 1, s4_root, &s4_entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("schema-4 initial reload without active city applies live");
    let s4_profiles = registry.owner_profiles(s4_id);
    assert_eq!(s4_profiles.len(), 2);
    let alpha_env = s4_profiles
        .iter()
        .find(|(_, profile)| profile.side_meters() == 8192)
        .expect("8192 m alpha city")
        .0;

    assert!(adopt_city_environment(registry, alpha_env).is_custom());
    assert_eq!(active_side_meters(), 8192);

    // Resize Schema 4 active city `alpha` from 8192 m -> 4096 m while loaded.
    write_valid_schema4_region(s4_root, "delta", 4096, 4096);
    host.reload_luau_mod(s4_id, 2, s4_root, &s4_entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("schema-4 structural reload stages pending_next_load");
    assert_eq!(active_side_meters(), 8192, "live schema-4 city untouched");
    assert!(registry.pending_reload(s4_id).is_some());

    // Direct load dispatch promotes the staged 4096 m declaration and activates it!
    let next_adoption = adopt_load_dispatch_decision(
        registry,
        CityEnvironmentDecision::Adopt(CityEnvironment {
            environment: alpha_env as u32,
            source: EnvironmentSource::SavedCityState,
        }),
    )
    .expect("load dispatch adopts city");
    assert!(next_adoption.is_custom());
    assert_eq!(active_side_meters(), 4096);
    assert_eq!(registry.pending_reload(s4_id), None);

    clear_city_scope(registry, "test-cleanup-2", CityScopeSource::CityObservation);
    registry.unregister_owner_profiles(s4_id);
}

#[test]
fn removing_region_declaration_file_while_city_is_active_preserves_city_and_stages_removal() {
    let _guard = GLOBAL_REGISTRY_LOCK.lock();
    let registry = global_region_registry();
    clear_city_scope(registry, "test-setup", CityScopeSource::CityObservation);

    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();

    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let entry = root.join("scripts/init.luau");
    let id = "test.regionmod.deleted_decl";
    let env_a = 0xE11F_6001_u64;

    write(root, "mod.toml", &schema2_manifest(id));
    write(root, "scripts/init.luau", SCRIPT);
    write(
        root,
        "region.toon",
        &format!(
            "region:\n  id: island\n  city[1]{{box,environment,sideMeters}}:\n    \
             harbor,{env_a},8192\n"
        ),
    );

    host.reload_luau_mod(id, 1, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .unwrap();
    assert!(adopt_city_environment(registry, env_a).is_custom());
    assert_eq!(active_side_meters(), 8192);

    // Delete `region.toon` while the declared 8192 m city is actively loaded.
    std::fs::remove_file(root.join("region.toon")).unwrap();
    host.reload_luau_mod(id, 2, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("removing region.toon while city is loaded must stage ActiveCityRemoved");

    // Live active city MUST remain intact at 8192 m (zero silent degradation to 2048 m).
    assert_eq!(registry.active_environment_id(), Some(env_a));
    assert!(registry.is_city_scope_custom());
    assert_eq!(active_side_meters(), 8192);
    let pending = registry
        .pending_reload(id)
        .expect("removal must be staged as pending_next_load");
    assert_eq!(
        pending.changed_fields,
        vec![StructuralChangeField::ActiveCityRemoved]
    );
    let log_lines = runtime.logs().try_recent_tail(64).unwrap_or_default();
    assert!(
        log_lines.iter().any(|line| {
            line.contains(id)
                && line.contains(REGION_RELOAD_PENDING_NEXT_LOAD)
                && line.contains("active-city-removed")
        }),
        "expected structured REGION_RELOAD_PENDING_NEXT_LOAD warning for removed declaration: {log_lines:?}"
    );

    // Cross-mod Luau query from another mod is refused.
    let other_pkg = tempfile::tempdir().unwrap();
    let other_id = "test.regionmod.intruder";
    write(other_pkg.path(), "mod.toml", &schema2_manifest(other_id));
    write(
        other_pkg.path(),
        "scripts/init.luau",
        &format!(
            "return {{ onEnable = function(api)\n\
                 local ok, err = pcall(api.engine.getRegionReloadStatus, '{id}')\n\
                 assert(not ok, 'cross-mod status read must be denied')\n\
                 assert(string.find(tostring(err), 'only query its own region reload status', 1, true) ~= nil, tostring(err))\n\
             end }}\n"
        ),
    );
    host.run_sandboxed_mod_from_dir(other_id, other_id, 1, other_pkg.path(), "init", "onEnable")
        .expect("cross-mod denial check must pass");

    // Returning to menu promotes the staged removal cleanly.
    clear_city_scope(registry, "return-to-menu", CityScopeSource::CityObservation);
    assert_eq!(registry.get_profile(env_a), None);
    assert_eq!(registry.pending_reload(id), None);

    // Subsequent reload as a plain non-region mod clears stale reload status.
    host.reload_luau_mod(id, 3, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .unwrap();
    assert_eq!(registry.region_reload_status(id), None);
    registry.unregister_owner_profiles(id);
}

#[test]
#[cfg_attr(
    target_arch = "x86",
    ignore = "x86 native installer requires the verified retail loader bootstrap batch; hook reload is covered on x64"
)]
fn successful_reload_retires_old_generation_hooks_and_failed_reload_keeps_them() {
    use simoder_d3d9::hooks::{
        HookFrame, NativeValue, global_hook_registry, target_descriptor, targets,
    };
    use targets::ids;

    let runtime = Arc::new(IntegratedSimoderRuntime::new());
    let backend = Arc::new(RuntimeOnlyModsBackend::new(runtime.clone()));
    let host = BaseRuntimeHost::start_from_base_dir(&simoder_base_dir(), runtime.clone(), backend)
        .unwrap();
    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    let id = "test.hookreload";
    write(root, "mod.toml", &schema2_manifest(id));
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function(api)\n    api.hooks.PostHook('trafficEntryLaneChoice', 'reload-marker', function(self, a, b, c)\n        return 99\n    end)\nend }\n",
    );
    let entry = root.join("scripts/init.luau");
    host.run_sandboxed_mod_from_dir(id, id, 1, root, "init", "onEnable")
        .expect("initial mod enable installs a runtime hook");

    let target = target_descriptor(ids::TRAFFIC_ENTRY_LANE_CHOICE).expect("target");
    let dispatch = || {
        global_hook_registry().dispatch_with(
            ids::TRAFFIC_ENTRY_LANE_CHOICE,
            HookFrame::new(
                target,
                0,
                vec![
                    NativeValue::U32(1),
                    NativeValue::U32(2),
                    NativeValue::U32(3),
                ],
            )
            .expect("frame"),
            |frame: &mut HookFrame| {
                let NativeValue::U32(a) = frame.arg(0)? else {
                    unreachable!()
                };
                let NativeValue::U32(b) = frame.arg(1)? else {
                    unreachable!()
                };
                let NativeValue::U32(c) = frame.arg(2)? else {
                    unreachable!()
                };
                frame.set_body_return(NativeValue::U32(a + b + c))
            },
        )
    };
    assert_eq!(
        dispatch().frame.get_return(),
        Some(NativeValue::U32(99)),
        "generation 1 runtime hook runs after load"
    );
    let records = global_hook_registry().hooks_for_target(ids::TRAFFIC_ENTRY_LANE_CHOICE);
    assert_eq!(
        records.len(),
        1,
        "one generation-1 hook record: {records:?}"
    );
    assert_eq!(records[0].owner.generation, 1);

    // A rejected reload keeps the previous generation and its runtime hook intact.
    write(
        root,
        "scripts/init.luau",
        "return { onEnable = function(api) end }\n",
    );
    let error = host
        .reload_luau_mod(id, 2, root, &entry, |_draft| Err("package changed".into()))
        .expect_err("failed publish rejects the reload");
    assert!(error.contains("package changed"), "{error}");
    assert_eq!(
        dispatch().frame.get_return(),
        Some(NativeValue::U32(99)),
        "failed reload keeps the old generation's hook"
    );
    let records = global_hook_registry().hooks_for_target(ids::TRAFFIC_ENTRY_LANE_CHOICE);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].owner.generation, 1);

    // A successful reload publishes generation 3 and retires generation 1's non-adopted hooks;
    // the new generation declares no hook, so dispatch reaches the base body.
    host.reload_luau_mod(id, 3, root, &entry, |draft| {
        runtime.publish_mod_reload(draft)
    })
    .expect("generation 3 reload publishes");
    assert_eq!(
        dispatch().frame.get_return(),
        Some(NativeValue::U32(6)),
        "stale generation-1 hook no longer runs after a successful reload"
    );
    let records = global_hook_registry().hooks_for_target(ids::TRAFFIC_ENTRY_LANE_CHOICE);
    assert!(
        records.iter().all(|record| record.owner.mod_id != id),
        "old generation records were removed: {records:?}"
    );
    assert_eq!(global_hook_registry().uninstall_owner(id), 0);
}
