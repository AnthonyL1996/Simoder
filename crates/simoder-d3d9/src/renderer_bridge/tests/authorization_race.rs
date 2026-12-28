//! Regression tests for renderer-bridge authorization serialization (S-01) and discovery-only
//! active-pack preservation (S-03).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use super::*;

/// Compiler wrapper that pauses on the first `compile` call behind a pair of barriers so tests can
/// deterministically interleave watcher hot-reload compilation with UI-lane authorization ticks.
struct BarrierCompiler {
    calls: AtomicUsize,
    output: Vec<u8>,
    entered: Arc<Barrier>,
    release: Arc<Barrier>,
}

impl HlslCompiler for BarrierCompiler {
    fn identity(&self) -> &'static str {
        "barrier-fake-hlsl"
    }

    fn compile(&self, _source: &[u8], _entry: &str, _stage: Stage) -> Result<Vec<u8>, String> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.entered.wait();
            self.release.wait();
        }
        Ok(self.output.clone())
    }
}

fn core_with_live_roots(fx: &Fixture, live: Arc<Mutex<Vec<(String, PathBuf)>>>) -> BridgeCore {
    let roots = live.lock().unwrap().clone();
    let provider_live = Arc::clone(&live);
    let paths = BridgePaths::with_live_mod_roots(
        &fx.data_root,
        roots.clone(),
        Arc::new(move || provider_live.lock().unwrap().clone()),
    );
    let discovery = discover_packs(Some(&paths.standalone_root), &roots, &build_pin());
    BridgeCore::from_discovery(paths, build_pin(), discovery)
}

/// S-03: Changing authorized mod roots while another pack is active refreshes discovery without
/// recompiling the active pack, invalidating its shader cache, or staging a redundant swap.
#[test]
fn authorization_tick_with_active_pack_skips_active_recompile_and_discovers_new_mod() {
    let fx = Fixture::new();
    let baseline = ps_with_comment();
    write_pack(&fx.standalone, "tint", "ps", "baseline", &baseline, "hlsl");
    let root_a = fx
        .data_root
        .join("mods")
        .join("author.a")
        .join("shader-packs");
    write_pack(&root_a, "moda", "ps", "baseline", &baseline, "hlsl-a");

    let live = Arc::new(Mutex::new(Vec::<(String, PathBuf)>::new()));
    let mut core = core_with_live_roots(&fx, Arc::clone(&live));
    let compiler = FakeCompiler::always(ps_min());
    select_with(&mut core, &compiler, None, Some("tint"));
    assert_eq!(compiler.calls(), 1);
    assert_eq!(core.status_json()["activePack"], "tint");
    assert_eq!(core.status_json()["generation"], 1);

    let tint_cache_root = fx.data_root.join("cache/shader-packs/tint");
    let cache_entries_before: Vec<PathBuf> = fs::read_dir(&tint_cache_root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(cache_entries_before.len(), 1);

    // Direct discovery-plan check: executing the plan must invoke the compiler zero times.
    let updated_roots = vec![("author.a".to_string(), root_a.clone())];
    let plan = core
        .prepare_authorization_discovery(updated_roots.clone())
        .expect("discovery plan");
    let executed = execute_plan(plan, &compiler).expect("execute discovery plan");
    assert_eq!(
        compiler.calls(),
        1,
        "authorization discovery must not recompile the already-active pack"
    );
    assert!(matches!(
        executed,
        ExecutedPlan::PacksOnly {
            clear_active: false,
            ..
        }
    ));

    // End-to-end `authorization_tick()` check: on x64 hosts `default_compiler()` is unavailable,
    // so any accidental recompile attempt would fail; discovery must still succeed and leave the
    // active pack, its generation, and its cache untouched.
    *live.lock().unwrap() = updated_roots;
    crate::renderer_bridge::runtime::with_test_core(core, || {
        crate::renderer_bridge::runtime::authorization_tick();

        let status = crate::renderer_bridge::runtime::status_json();
        assert_eq!(status["activePack"], "tint");
        assert_eq!(status["generation"], 1);
        assert!(
            status["pendingAction"].is_null(),
            "unchanged active pack must not stage a redundant swap"
        );
        assert!(
            status["lastError"].is_null(),
            "unexpected error during authorization tick: {:?}",
            status["lastError"]
        );

        let packs = crate::renderer_bridge::runtime::packs_json();
        let pack_ids: Vec<&str> = packs["packs"]
            .as_array()
            .expect("packs array")
            .iter()
            .filter_map(|pack| pack["id"].as_str())
            .collect();
        assert!(pack_ids.contains(&"tint"), "{pack_ids:?}");
        assert!(pack_ids.contains(&"moda"), "{pack_ids:?}");

        // Immediate owner-bound select from `onEnable` must succeed right after the tick.
        let selected = crate::renderer_bridge::runtime::select_pack_with_compiler(
            Some("author.a"),
            Some("moda"),
            &compiler,
        )
        .expect("newly authorized pack selectable immediately after tick");
        assert_eq!(selected["pendingAction"], "select");
        assert_eq!(selected["pendingPack"], "moda");
    });

    // The previously active pack's shader cache was never invalidated by the authorization tick.
    assert!(cache_entries_before[0].join("program.bin").is_file());
    assert!(cache_entries_before[0].join("entry.json").is_file());
}

/// S-01: When the watcher is mid-`authorization_tick` with stale roots and a new mod is enabled
/// while another pack is active, serialization + live-root re-checking prevent the watcher from
/// overwriting or dropping the newly authorized pack before `onEnable` selects it.
#[test]
fn concurrent_watcher_and_ui_authorization_ticks_preserve_new_pack_with_active_pack() {
    let fx = Fixture::new();
    let baseline = ps_with_comment();
    write_pack(&fx.standalone, "tint", "ps", "baseline", &baseline, "hlsl");
    let root_b = fx
        .data_root
        .join("mods")
        .join("author.b")
        .join("shader-packs");
    let root_a = fx
        .data_root
        .join("mods")
        .join("author.a")
        .join("shader-packs");
    write_pack(&root_b, "modb", "ps", "baseline", &baseline, "hlsl-b");
    write_pack(&root_a, "moda", "ps", "baseline", &baseline, "hlsl-a");

    // Start with `tint` active and committed `mod_roots = []`, while live roots initially contain
    // `author.b` so the watcher's tick enters discovery.
    let live = Arc::new(Mutex::new(vec![("author.b".to_string(), root_b.clone())]));
    let provider_live = Arc::clone(&live);
    let calls = Arc::new(AtomicUsize::new(0));
    let provider_calls = Arc::clone(&calls);
    let watcher_mid_scan = Arc::new(Barrier::new(2));
    let release_watcher = Arc::new(Barrier::new(2));
    let provider_mid_scan = Arc::clone(&watcher_mid_scan);
    let provider_release = Arc::clone(&release_watcher);

    let provider = Arc::new(move || {
        let call = provider_calls.fetch_add(1, Ordering::SeqCst);
        if call == 1 {
            // Pause the watcher right before its post-discovery `live_after` check so `author.a`
            // is enabled and the UI thread enters `authorization_tick()` concurrently.
            provider_mid_scan.wait();
            provider_release.wait();
        }
        provider_live.lock().unwrap().clone()
    });

    let paths = BridgePaths::with_live_mod_roots(&fx.data_root, Vec::new(), provider);
    let discovery = discover_packs(Some(&paths.standalone_root), &[], &build_pin());
    let mut core = BridgeCore::from_discovery(paths, build_pin(), discovery);
    let compiler = FakeCompiler::always(ps_min());
    select_with(&mut core, &compiler, None, Some("tint"));

    crate::renderer_bridge::runtime::with_test_core(core, move || {
        let watcher = std::thread::spawn(crate::renderer_bridge::runtime::authorization_tick);
        // Wait until the watcher has scanned `[author.b]` and is paused before committing.
        watcher_mid_scan.wait();

        // Enable `author.a` and kick off the game/UI-thread `authorization_tick` before `onEnable`.
        *live.lock().unwrap() = vec![
            ("author.a".to_string(), root_a.clone()),
            ("author.b".to_string(), root_b.clone()),
        ];
        let ui_tick = std::thread::spawn(crate::renderer_bridge::runtime::authorization_tick);
        release_watcher.wait();

        ui_tick.join().expect("ui authorization tick");
        watcher.join().expect("watcher authorization tick");

        let packs = crate::renderer_bridge::runtime::packs_json();
        let pack_ids: Vec<&str> = packs["packs"]
            .as_array()
            .expect("packs array")
            .iter()
            .filter_map(|pack| pack["id"].as_str())
            .collect();
        assert!(pack_ids.contains(&"tint"), "{pack_ids:?}");
        assert!(pack_ids.contains(&"modb"), "{pack_ids:?}");
        assert!(
            pack_ids.contains(&"moda"),
            "freshly authorized pack must not be lost to concurrent watcher tick: {pack_ids:?}"
        );

        let selected = crate::renderer_bridge::runtime::select_pack_with_compiler(
            Some("author.a"),
            Some("moda"),
            &compiler,
        )
        .expect("onEnable select must find moda immediately after serialized authorization tick");
        assert_eq!(selected["pendingAction"], "select");
        assert_eq!(selected["pendingPack"], "moda");
        assert_eq!(selected["activePack"], "tint");
    });
}

/// S-01: Concurrent watcher hot-reload compilation and Present swaps for an already-active pack
/// neither block nor defer `authorization_tick`, and never erase freshly discovered mod packs.
#[test]
fn interleaved_hot_reload_and_present_swap_preserve_authorization_discovery() {
    let fx = Fixture::new();
    let baseline = ps_with_comment();
    write_pack(&fx.standalone, "tint", "ps", "baseline", &baseline, "hlsl");
    let root_a = fx
        .data_root
        .join("mods")
        .join("author.a")
        .join("shader-packs");
    write_pack(&root_a, "moda", "ps", "baseline", &baseline, "hlsl-a");

    let live = Arc::new(Mutex::new(Vec::<(String, PathBuf)>::new()));
    let mut core = core_with_live_roots(&fx, Arc::clone(&live));
    let compiler = FakeCompiler::always(ps_min());
    select_with(&mut core, &compiler, None, Some("tint"));

    let entered_compile = Arc::new(Barrier::new(2));
    let release_compile = Arc::new(Barrier::new(2));
    let hot_compiler = Arc::new(BarrierCompiler {
        calls: AtomicUsize::new(0),
        output: ps_min(),
        entered: Arc::clone(&entered_compile),
        release: Arc::clone(&release_compile),
    });

    crate::renderer_bridge::runtime::with_test_core(core, move || {
        let watcher_compiler = Arc::clone(&hot_compiler);
        let watcher = std::thread::spawn(move || {
            crate::renderer_bridge::runtime::hot_reload_active_for_test(
                "tint",
                watcher_compiler.as_ref(),
            )
        });

        // Wait until watcher is inside off-lock HLSL compilation of `tint`.
        entered_compile.wait();

        // Enable `author.a` and run UI-lane `authorization_tick()` while watcher is compiling.
        // This must complete without waiting on watcher's compile barrier.
        *live.lock().unwrap() = vec![("author.a".to_string(), root_a.clone())];
        crate::renderer_bridge::runtime::authorization_tick();

        // Release watcher compile so it commits a hot-reload generation and Present swaps it.
        release_compile.wait();
        let hot = watcher
            .join()
            .expect("watcher hot reload thread")
            .expect("hot reload result");
        assert!(hot.staged, "hot reload of active tint should stage");
        crate::renderer_bridge::runtime::on_present_before(0);

        let status = crate::renderer_bridge::runtime::status_json();
        assert_eq!(status["activePack"], "tint");
        assert_eq!(status["generation"], 2);

        // `moda` must still be discovered and immediately selectable after the hot-reload swap.
        let packs = crate::renderer_bridge::runtime::packs_json();
        let has_moda = packs["packs"]
            .as_array()
            .expect("packs array")
            .iter()
            .any(|pack| pack["id"] == "moda" && pack["owner"] == "author.a");
        assert!(
            has_moda,
            "hot-reload commit and Present swap must preserve freshly discovered moda"
        );

        let selected = crate::renderer_bridge::runtime::select_pack_with_compiler(
            Some("author.a"),
            Some("moda"),
            &compiler,
        )
        .expect("moda remains selectable after concurrent hot-reload + Present swap");
        assert_eq!(selected["pendingAction"], "select");
        assert_eq!(selected["pendingPack"], "moda");
    });
}

/// S-01: Stale `PacksOnly` and manual-refresh commits whose discovered roots no longer match
/// `live_after` cannot overwrite newer discovered packs or roots.
#[test]
fn stale_root_commits_cannot_overwrite_newer_discovered_packs() {
    let fx = Fixture::new();
    let baseline = ps_with_comment();
    write_pack(&fx.standalone, "tint", "ps", "baseline", &baseline, "hlsl");
    let root_a = fx
        .data_root
        .join("mods")
        .join("author.a")
        .join("shader-packs");
    write_pack(&root_a, "moda", "ps", "baseline", &baseline, "hlsl-a");

    let live = Arc::new(Mutex::new(Vec::<(String, PathBuf)>::new()));
    let mut core = core_with_live_roots(&fx, Arc::clone(&live));
    let compiler = FakeCompiler::always(ps_min());
    select_with(&mut core, &compiler, None, Some("tint"));

    // Build stale discovery and stale manual-refresh results before `author.a` is enabled.
    let stale_discovery_plan = core
        .prepare_authorization_discovery(Vec::new())
        .expect("stale discovery plan");
    let stale_discovery =
        execute_plan(stale_discovery_plan, &compiler).expect("stale discovery execute");
    let stale_manual_plan = core.prepare_refresh(None).expect("stale manual plan");
    let stale_manual = execute_plan(stale_manual_plan, &compiler).expect("stale manual execute");

    // Enable `author.a` and commit the newer roots.
    let newer_roots = vec![("author.a".to_string(), root_a.clone())];
    *live.lock().unwrap() = newer_roots.clone();
    let fresh_plan = core
        .prepare_authorization_discovery(newer_roots.clone())
        .expect("fresh discovery plan");
    let fresh_executed = execute_plan(fresh_plan, &compiler).expect("fresh discovery execute");
    assert!(core.commit_authorization_discovery(fresh_executed, &newer_roots));
    assert!(core.packs_json()["packs"].to_string().contains("moda"));

    // Stale automatic discovery commit must be rejected and leave `moda` intact.
    assert!(
        !core.commit_authorization_discovery(stale_discovery, &newer_roots),
        "stale PacksOnly commit must be rejected when roots changed"
    );
    assert!(core.packs_json()["packs"].to_string().contains("moda"));

    // Stale manual refresh may still stage the refreshed active pack (`tint`), but must not
    // overwrite the newer `packs` catalogue or `mod_roots` with stale `[]`.
    let status = core
        .commit_manual_refresh(stale_manual, &newer_roots)
        .expect("manual refresh of still-authorized tint succeeds");
    assert_eq!(status["pendingAction"], "refresh");
    assert_eq!(status["pendingPack"], "tint");
    assert!(
        core.packs_json()["packs"].to_string().contains("moda"),
        "stale manual refresh must not drop moda discovered after refresh started"
    );
}
