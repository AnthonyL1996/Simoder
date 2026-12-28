#![allow(unsafe_code)]

//! Owner-bound front-end dispatch through the versioned native semantic host.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde_json::json;
use simoder_mods::{SdHandle, SdResult};

use crate::automation_scope;
use crate::consent::{
    self, ConsentCityNames, ConsentContext, ConsentNameCache, ConsentStore, LoadAdmission,
};
use crate::game_operation_state::{OperationRecord, OperationRegistry, OperationScope};
use crate::game_operations::interaction::{
    InteractionContext, MISSING_INTERACTION_SEAM_DETAIL, installed_interaction_seam,
    route_interaction,
};
use crate::game_operations::{
    PacketRefusal, ROUTER, SandboxTarget, ScopedOperation, enrich_symbol_fields,
    exit_active_identity, exit_after_save,
};
use crate::proxy_ffi::global_simoder_runtime;
use crate::win32_frame_capture::{capture_receipt_valid, capture_scoped};
use crate::win32_semantic_abi::{GameOperationPermitRaw, write_bytes_to_out_buf};
use crate::win32_window_dispatch::run_game_operation_job;

static OPERATIONS: OnceLock<Mutex<OperationRegistry>> = OnceLock::new();

/// In-memory MCP consent stores keyed by the native owner and authenticated client session
/// (`OperationScope` identity), so one session's prompt/grant can never authorize another
/// Never persisted.
static CONSENTS: OnceLock<Mutex<BTreeMap<(SdHandle, u64), ConsentStore>>> = OnceLock::new();

/// Validated catalog names for consent prompts (`(regionId, cityId) -> (regionName, cityName)`),
/// filled from the game-thread `PlayingRegions`/`GetRegionDetails` router replies.
static CONSENT_NAMES: OnceLock<Mutex<ConsentNameCache>> = OnceLock::new();

fn consent_stores() -> &'static Mutex<BTreeMap<(SdHandle, u64), ConsentStore>> {
    CONSENTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Remember validated region/city names from a completed `regions`/`region-details` router reply.
pub(crate) fn cache_catalog_reply(reply: &str) {
    if reply.is_empty() {
        return;
    }
    let mut cache = CONSENT_NAMES
        .get_or_init(|| Mutex::new(ConsentNameCache::default()))
        .lock();
    cache.remember_router_reply(reply);
}

/// Catalog-derived names for one target; `None` when no catalog read has cached the pair yet.
fn cached_city_names(region_id: u32, city_id: u32) -> Option<ConsentCityNames> {
    CONSENT_NAMES
        .get()
        .and_then(|cache| cache.lock().names(region_id, city_id))
}

/// Drain the bounded consent decision lines into the attributed loader log.
fn flush_consent_logs(store: &mut ConsentStore) {
    for line in store.take_decision_lines() {
        let level = if line.contains("decision=allow") {
            simoder_core::LogLevel::Info
        } else {
            simoder_core::LogLevel::Warning
        };
        crate::win32_loader::emit_log(
            level,
            simoder_core::LogSourceType::Loader,
            "simoder.consent",
            &line,
        );
    }
}

/// Feed a UI phase / active identity observation to every session's consent store so stale
/// pending/allowed consent is revoked on city change, region change, return-to-menu or an invalid
/// phase. Called from the UI sync tick (`win32_ui_sync`).
pub(crate) fn observe_consent_context(phase: &str, region_id: Option<u32>, city_uid: Option<u32>) {
    let Some(stores) = CONSENTS.get() else {
        return;
    };
    let context = ConsentContext {
        phase: Some(phase.to_owned()),
        region_id,
        city_uid,
    };
    let now = unix_now();
    let mut map = stores.lock();
    // Stop sessions whose native owner is no longer active (mod unload / owner generation end):
    // revoke pending/allowed consent, flush its decision lines and drop the store so it cannot
    // leak memory or keep stale region-session grants alive.
    let runtime = global_simoder_runtime();
    consent::stop_inactive_sessions(
        &mut map,
        now,
        |owner| runtime.native_owner_active_now(owner),
        flush_consent_logs,
    );
    for store in map.values_mut() {
        store.observe_context(&context, now);
        flush_consent_logs(store);
    }
}

/// Stop every consent session owned by `owner` during native teardown (mod unload or owner
/// generation end), revoking pending/allowed records and flushing decision lines.
///
/// Called from the native module drain in `win32_native`; the UI-sync observation tick applies
/// the same policy to owners whose generation is no longer active.
pub(crate) fn stop_consent_sessions_for_owner(owner: SdHandle, now: u64) {
    let Some(stores) = CONSENTS.get() else {
        return;
    };
    let mut map = stores.lock();
    consent::stop_inactive_sessions(
        &mut map,
        now,
        |candidate| candidate != owner,
        flush_consent_logs,
    );
}

/// Advance every session's pending consent prompt through the Simoder-Base modal port
/// Called from the Base ticks in `win32_ui_sync`; the core
/// `ConsentStore` stays authoritative and the Base modal is its UI copy. A failed Base call leaves
/// the core prompt pending (retried next tick / denied by the core deadline).
pub(crate) fn pump_consent_bridge<P: consent::BaseConsentPrompt>(port: &P) {
    let Some(stores) = CONSENTS.get() else {
        return;
    };
    let now = unix_now();
    let mut map = stores.lock();
    for store in map.values_mut() {
        consent::pump_store_bridge(store, port, now);
        flush_consent_logs(store);
    }
}

/// Keep the controller's callback borrow valid only during the synchronous ABI call.
///
/// The queue can outlive that call after a timeout. Clearing the lease under the same lock used
/// by the checker ensures a late caller cannot touch controller memory or invoke controller code.
struct BorrowedPermit(Arc<Mutex<Option<GameOperationPermitRaw>>>);

impl Drop for BorrowedPermit {
    fn drop(&mut self) {
        self.0.lock().take();
    }
}

fn is_authorized(lease: &Mutex<Option<GameOperationPermitRaw>>) -> bool {
    let active = lease.lock();
    let Some(permit) = *active else { return false };
    global_simoder_runtime().native_owner_active_now(permit.owner)
        && permit
            .check
            .is_some_and(|check| check(permit.context) == SdResult::Ok as u32)
}

/// Borrowed ABI output pointers valid for the duration of one synchronous
/// [`host_scoped_game_operation`] call.
#[derive(Clone, Copy)]
struct AbiOut {
    buf: *mut u8,
    cap: usize,
    len: *mut usize,
    id: *mut u64,
}

impl AbiOut {
    /// Write UTF-8 or raw reply bytes into the caller's buffer.
    fn write_bytes(self, bytes: &[u8]) -> u32 {
        write_bytes_to_out_buf(bytes, self.buf, self.cap, self.len)
    }

    /// Write a diagnostic detail payload and return `status` when the buffer fits it.
    fn write_error(self, status: SdResult, detail: &[u8]) -> u32 {
        let written = self.write_bytes(detail);
        if written == SdResult::Ok as u32 {
            status as u32
        } else {
            written
        }
    }

    /// Write a [`PacketRefusal`] reason and map it to its corresponding [`SdResult`].
    fn write_packet_refusal(self, refusal: PacketRefusal) -> u32 {
        let status = match refusal {
            PacketRefusal::Denied(_) => SdResult::Denied,
            PacketRefusal::Unavailable(_) => SdResult::CapabilityUnavailable,
        };
        self.write_error(status, refusal.reason().as_bytes())
    }
}

/// Reserve an operation record, publish its handle into `out.id`, enqueue the owning-thread work
/// item, and serialize the operation reply into `out.buf`.
///
/// # Safety
/// `out.id` must be a valid, writable caller pointer for the duration of this synchronous call.
unsafe fn dispatch_queued_job<F>(
    registry: &Mutex<OperationRegistry>,
    scope: OperationScope,
    deadline: Instant,
    out: AbiOut,
    job: F,
) -> u32
where
    F: FnOnce(crate::win32_window_dispatch::GameOperationView, Arc<OperationRecord>)
        + Send
        + 'static,
{
    let Some((id, record)) = registry.lock().reserve(scope) else {
        return SdResult::ResourceLimit as u32;
    };
    // SAFETY: The caller provides a writable handle slot until this ABI call returns.
    unsafe { *out.id = id.raw() };
    let remaining_ms = deadline
        .saturating_duration_since(Instant::now())
        .as_millis() as u32;
    if remaining_ms == 0 {
        record.cancel_if_queued("Game operation expired before queue admission".into());
        return out.write_bytes(record.reply(id).as_bytes());
    }
    let worker_record = Arc::clone(&record);
    let queued = run_game_operation_job(remaining_ms, move |view| {
        job(view, worker_record);
        Ok(String::new())
    });
    if let Err(reason) = queued {
        record.cancel_if_queued(reason);
    }
    let reply = record.reply(id);
    out.write_bytes(reply.as_bytes())
}

/// Admit and enqueue one typed world/gesture interaction through the installed
/// [`crate::game_operations::interaction::InteractionSeam`].
///
/// Admission validates the Sandbox scope, shape, and capture receipt before consulting any seam;
/// a build without a qualified seam refuses before reserving a job slot.
///
/// # Safety
/// `out` pointers must remain valid and writable until this synchronous ABI call returns.
unsafe fn dispatch_interaction_operation(
    operation: &ScopedOperation,
    registry: &Mutex<OperationRegistry>,
    scope: OperationScope,
    permit: &Arc<Mutex<Option<GameOperationPermitRaw>>>,
    deadline: Instant,
    out: AbiOut,
) -> u32 {
    let sandbox_scope = automation_scope::effective().map(|effective| effective.scope);
    let admitted = match operation
        .interaction_request(sandbox_scope, |capture_id| {
            capture_receipt_valid(scope, capture_id)
        }) {
        Ok(admitted) => admitted,
        Err(refusal) => return out.write_packet_refusal(refusal),
    };
    let seam = installed_interaction_seam();
    if !seam.operations().contains(&admitted.request.operation()) {
        return out.write_error(
            SdResult::CapabilityUnavailable,
            MISSING_INTERACTION_SEAM_DETAIL.as_bytes(),
        );
    }
    let worker_permit = Arc::clone(permit);
    // SAFETY: Caller guarantees `out.id` is valid and writable for this synchronous call.
    unsafe {
        dispatch_queued_job(registry, scope, deadline, out, move |view, worker_record| {
            let authorize = || interaction_authority(&view, &worker_permit, sandbox_scope);
            let context = InteractionContext {
                authorize: &authorize,
                capture_current: &|capture_id| {
                    authorize() && capture_receipt_valid(scope, capture_id)
                },
                evaluate: &|script, request| view.evaluate(script, request),
                deadline,
            };
            worker_record.run(
                deadline,
                || interaction_authority(&view, &worker_permit, sandbox_scope),
                || match route_interaction(seam, &admitted, &context) {
                    Ok(reply) => Ok(reply),
                    Err(refusal) => Ok(refusal.into_reply()),
                },
            );
        })
    }
}

/// Recheck the owning-thread window binding, Sandbox scope and borrowed permit for one queued
/// interaction before it commits.
fn interaction_authority(
    view: &crate::win32_window_dispatch::GameOperationView,
    permit: &Arc<Mutex<Option<GameOperationPermitRaw>>>,
    sandbox_scope: Option<crate::automation_scope::Scope>,
) -> bool {
    view.is_current()
        && automation_scope::effective().map(|effective| effective.scope) == sandbox_scope
        && is_authorized(permit)
}

/// Dispatch or inspect one named operation. The controller supplies a live authorization callback.
///
/// The operation handle is published before enqueue so it survives a reply or transport error.
pub(crate) extern "C" fn host_scoped_game_operation(
    permit: *const GameOperationPermitRaw,
    request: *const u8,
    request_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_id: *mut u64,
    timeout_ms: u32,
) -> u32 {
    let bounds = crate::game_operations::limits();
    let deadline =
        Instant::now() + Duration::from_millis(u64::from(timeout_ms.min(bounds.max_timeout_ms)));
    if permit.is_null()
        || request.is_null()
        || !(1..=bounds.max_request_bytes).contains(&request_len)
        || out_buf.is_null()
        || out_len.is_null()
        || out_id.is_null()
        || timeout_ms == 0
    {
        return SdResult::Invalid as u32;
    }
    // SAFETY: An admitted native module supplies an aligned permit, initialized request bytes,
    // and writable output scalars for the duration of this synchronous call.
    let (permit, request) = unsafe {
        *out_len = 0;
        *out_id = 0;
        (*permit, std::slice::from_raw_parts(request, request_len))
    };
    if permit.scope == 0 || permit.owner.generation == 0 || permit.check.is_none() {
        return SdResult::Invalid as u32;
    }
    let Ok(operation) = serde_json::from_slice::<ScopedOperation>(request) else {
        return SdResult::Invalid as u32;
    };
    let out = AbiOut {
        buf: out_buf,
        cap: out_cap,
        len: out_len,
        id: out_id,
    };
    let scope = OperationScope {
        owner: permit.owner,
        session: permit.scope,
    };
    let lease = BorrowedPermit(Arc::new(Mutex::new(Some(permit))));
    if !is_authorized(&lease.0) {
        return SdResult::Denied as u32;
    }
    if matches!(operation, ScopedOperation::CaptureFrame { .. }) {
        let Some(capture) = capture_scoped(deadline).filter(|capture| capture.is_current()) else {
            return out.write_error(SdResult::CapabilityUnavailable, b"no_frame");
        };
        if !is_authorized(&lease.0) {
            return SdResult::Denied as u32;
        }
        let written = out.write_bytes(capture.response.as_bytes());
        // Only a fresh presentation issues a capture receipt; a minimized stale last-frame
        // fallback carries fresh:false and must never satisfy capture-status or bind a gesture.
        if written == SdResult::Ok as u32 && capture.fresh() {
            capture.issue(scope);
        }
        return written;
    }
    if let ScopedOperation::CaptureStatus { capture_id } = operation {
        let reply = json!({
            "ok": true,
            "result": {
                "captureId": format!("{capture_id:016x}"),
                "bindingValid": capture_receipt_valid(scope, capture_id)
            }
        });
        return out.write_bytes(reply.to_string().as_bytes());
    }
    let registry = OPERATIONS.get_or_init(|| Mutex::new(OperationRegistry::default()));
    if let ScopedOperation::OperationStatus { operation_id } = operation {
        let Some(record) = registry.lock().find(scope, operation_id) else {
            return SdResult::Stale as u32;
        };
        let reply = record.reply(operation_id);
        return out.write_bytes(reply.as_bytes());
    }
    if let ScopedOperation::ModSettingsSet {
        mod_id,
        values,
        merge,
    } = &operation
    {
        let game_root = global_simoder_runtime().game_root();
        let reply = match crate::region_engine::mcp_introspection::set_mod_settings_snapshot(
            game_root.as_deref(),
            mod_id,
            values,
            *merge,
        ) {
            Ok(result) => json!({"ok": true, "result": result}).to_string(),
            Err(reason) => return out.write_error(SdResult::OperationFailed, reason.as_bytes()),
        };
        return out.write_bytes(reply.as_bytes());
    }
    if let ScopedOperation::ModSettingsReset { mod_id } = &operation {
        let game_root = global_simoder_runtime().game_root();
        let reply = match crate::region_engine::mcp_introspection::reset_mod_settings_snapshot(
            game_root.as_deref(),
            mod_id,
        ) {
            Ok(result) => json!({"ok": true, "result": result}).to_string(),
            Err(reason) => return out.write_error(SdResult::OperationFailed, reason.as_bytes()),
        };
        return out.write_bytes(reply.as_bytes());
    }
    if operation.is_interaction() {
        // SAFETY: `out` wraps the caller's validated output pointers for this synchronous call.
        return unsafe {
            dispatch_interaction_operation(&operation, registry, scope, &lease.0, deadline, out)
        };
    }
    let requires_sandbox = operation.requires_sandbox();
    let sandbox_scope = if requires_sandbox {
        automation_scope::effective().map(|effective| effective.scope)
    } else {
        None
    };
    // An outside-scope `load-city` is routed through the host
    // consent gate before the router packet is built. A pending receipt is written as JSON with
    // `SdResult::Denied` and no game job is reserved or enqueued; a resumed allowed grant is
    // consumed exactly once by `admit_load` before dispatch, and the permitted dispatch scope
    // becomes the consented exact target. In-scope and sandbox-class loads are unchanged.
    let mut dispatch_scope = sandbox_scope;
    if let ScopedOperation::LoadCity {
        region_id,
        city_id,
        city_uid: Some(city_uid),
        consent_id,
    } = &operation
    {
        let requested = SandboxTarget::new(*region_id, *city_id, *city_uid);
        let phase = global_simoder_runtime().get_ui_observation().phase;
        let names =
            cached_city_names(requested.region_id(), requested.city_id()).unwrap_or_else(|| {
                ConsentCityNames {
                    region_name: format!("Region {}", requested.region_id()),
                    city_name: format!("City {}", requested.city_id()),
                }
            });
        let mut stores = consent_stores().lock();
        let store = stores.entry((permit.owner, permit.scope)).or_default();
        let admission = consent::admit_load(
            store,
            requested,
            &names,
            sandbox_scope,
            automation_scope::effective_prompt_policy(),
            "MCP / DevTools",
            &phase,
            consent_id.as_deref(),
            unix_now(),
        );
        flush_consent_logs(store);
        match admission {
            LoadAdmission::Dispatch => {
                dispatch_scope = Some(automation_scope::Scope::Exact(requested));
            }
            LoadAdmission::Pending(receipt) => {
                let Ok(payload) = serde_json::to_vec(&receipt) else {
                    return SdResult::OperationFailed as u32;
                };
                return out.write_error(SdResult::Denied, &payload);
            }
            LoadAdmission::Denied(reason) => {
                return out.write_error(SdResult::Denied, reason.as_bytes());
            }
        }
    }
    // A city the host admitted under a consent grant is outside the
    // configured Sandbox, so the router's `requireActiveSandbox` would reject save/exit for it.
    // When the active `(region, cityUid)` matches the city admitted under consent, authorize
    // exactly that target through the router's `consentedTarget` form; an unconsented or
    // mismatched active city keeps `consented_exit = None` and the existing Sandbox rejection.
    let consented_exit = if operation.is_exit_operation() {
        let runtime = global_simoder_runtime();
        let phase = runtime.get_ui_observation().phase;
        // Inside a loaded city the UI reports no active region/city (`city=-/-/-`),
        // while the native `city_readiness_v1` observation carries the complete active identity
        // (`RegionID`, active box/city id, `ActiveCityUID`). The UI-reported region/UID strings
        // remain a fallback only (`city_id` stays unread); `admit_exit` accepts a region+UID match
        // when the box id is unread and forwards the admitted target to the router, which
        // revalidates all three live ids on the game thread.
        let ui_region = runtime.active_region();
        let ui_city_uid = runtime.active_city_uid();
        let identity = exit_active_identity(
            crate::engine_observations::observed_city_identity(),
            ui_region.as_deref(),
            ui_city_uid.as_deref(),
        );
        let mut stores = consent_stores().lock();
        let store = stores.entry((permit.owner, permit.scope)).or_default();
        let target = store.admit_exit(&phase, identity, unix_now());
        flush_consent_logs(store);
        target
    } else {
        None
    };
    let packet = if let Some(target) = consented_exit {
        let Some(packet) = operation.consented_router_packet(target) else {
            return SdResult::Invalid as u32;
        };
        packet
    } else {
        match operation.router_packet(dispatch_scope) {
            Ok(Some(packet)) => packet,
            Ok(None) => return SdResult::Invalid as u32,
            Err(refusal) => return out.write_packet_refusal(refusal),
        }
    };
    // The exact city this dispatch is about to enter is known now, so publish its city scope on
    // the owning game thread immediately before `loadGame` runs: the engine's first city-specific
    // shader/RT/resource creation already sees the correct profile.
    let dispatch_city = operation.load_dispatch_target(dispatch_scope);
    let prepare_save = match consented_exit {
        Some(target) => operation.consented_exit_save(target),
        None => operation.prepare_exit_save(dispatch_scope),
    };
    let worker_permit = Arc::clone(&lease.0);
    // SAFETY: `out` wraps the caller's validated output pointers for this synchronous call.
    unsafe {
        dispatch_queued_job(registry, scope, deadline, out, move |view, worker_record| {
            let authorize = || {
                view.is_current()
                    && (!requires_sandbox
                        || automation_scope::effective().map(|effective| effective.scope)
                            == sandbox_scope)
                    && is_authorized(&worker_permit)
            };
            worker_record.run(deadline, authorize, || {
                if let Some(target) = dispatch_city {
                    crate::win32_ui_sync::publish_load_dispatch_city_scope(
                        target.region_id(),
                        target.city_uid(),
                    );
                }
                if let Some(save) = &prepare_save {
                    exit_after_save(
                        save,
                        &packet,
                        || Instant::now() < deadline && authorize() && Instant::now() < deadline,
                        |request| {
                            view.evaluate(ROUTER, request)
                                .map(|reply| enrich_symbol_fields(&reply))
                        },
                    )
                } else {
                    view.evaluate(ROUTER, &packet)
                        .map(|reply| enrich_symbol_fields(&reply))
                }
            });
        })
    }
}
