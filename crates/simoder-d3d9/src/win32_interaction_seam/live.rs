#![allow(unsafe_code)]

//! Owning-thread x86 native implementation of the v1 click/drag interaction seam.
//!
//! This module is compiled only for the retail x86 Windows target. It resolves the live game
//! objects from the verified globals, checks the object/vtable layout against the build-pinned
//! targets, and calls the game's own app-mode mouse handlers with client-pixel coordinates. No OS
//! input, window activation, message posting, cursor movement or hook installation is performed.
//!
//! Every read and call is bounded and fail-closed: a missing object, mismatched vtable slot,
//! closed app-mode gate, active UI gate, unready raycast/pick path or unprocessed input-manager
//! event refuses the request instead of approximating a gesture.

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
use simoder_core::{LogLevel, LogSourceType};

use crate::config::MIN_VALID_USER_ADDRESS;
use crate::game_operations::interaction::{
    AdmittedInteraction, InteractionContext, InteractionRefusal, STALE_CAPTURE_REASON,
};
use crate::win32_hook_util::read_struct;

use super::catalogue::{self, InteractionNativeTarget, ResolvedNativeTargets};
use super::geometry::{self, ViewportRect};
use super::gesture;

/// App-mode vtable slot for the mouse-down handler.
const APP_MODE_DOWN_SLOT: u32 = 0x0C;
/// App-mode vtable slot for the mouse-up handler.
const APP_MODE_UP_SLOT: u32 = 0x10;
/// App-mode vtable slot for `cGameAppMode::OnMouseMove` (`0x0063_2840`, `ret 0x0C`).
const APP_MODE_MOVE_SLOT: u32 = 0x14;
/// App-mode recorded press position (x, y floats).
const APP_MODE_DOWN_POSITION: u32 = 0x10C;
/// App-mode recorded current/release position (x, y floats).
const APP_MODE_UP_POSITION: u32 = 0x114;
/// App-mode active city game pointer (`GB::cEcoGame`, vtable `0xD20888`) checked by `OnMouseDown`.
const APP_MODE_GATE_OBJECT: u32 = 0x1F4;
/// App-mode UI object pointer checked by the mouse-up and move handlers.
const APP_MODE_UI_OBJECT: u32 = 0x20C;
/// App-mode active SCUpdateAppMode pointer.
const APP_MODE_SCUPDATE: u32 = 0x210;
/// `GB::cEcoGame::IsActive()` (`[this+0x10] != 0`, foreground-independent).
const GATE_METHOD_OFFSET: u32 = 0x2C;
/// `GB::cEcoGame::Scripts()` getter invoked by `OnMouseUp` after input-manager release enqueue.
const GATE_SCRIPTS_METHOD_OFFSET: u32 = 0x34;
/// UI object method returning whether a game UI surface is active.
const UI_METHOD_OFFSET: u32 = 0x48;
/// View-manager pointer to the camera context.
const VIEW_MANAGER_CAMERA: u32 = 0x4C;
/// View-manager app-mode registry vector begin pointer.
const VIEW_MANAGER_MODES_BEGIN: u32 = 0x14;
/// View-manager app-mode registry vector end pointer.
const VIEW_MANAGER_MODES_END: u32 = 0x18;
/// View-manager active app-mode index.
const VIEW_MANAGER_ACTIVE_INDEX: u32 = 0x24;
/// View-manager vtable slot returning the camera context.
const VIEW_MANAGER_CAMERA_SLOT: u32 = 0x74;
/// Camera object pointer to the viewport structure.
const CAMERA_VIEWPORT: u32 = 0x2A4;
/// Viewport structure left edge (u16).
const VIEWPORT_LEFT: u32 = 0x78;
/// Viewport structure top edge (u16).
const VIEWPORT_TOP: u32 = 0x7C;
/// Viewport structure width (u16).
const VIEWPORT_WIDTH: u32 = 0x80;
/// Viewport structure height (u16).
const VIEWPORT_HEIGHT: u32 = 0x84;
/// Input-manager vtable slot for the mouse-down enqueuer.
const INPUT_MANAGER_DOWN_SLOT: u32 = 0x28;
/// Input-manager vtable slot for the mouse-up enqueuer.
const INPUT_MANAGER_UP_SLOT: u32 = 0x2C;
/// Input-manager press-state flag for button ID 1000.
const INPUT_MANAGER_DOWN_FLAG: u32 = 0x25C;
/// Input-manager pending-release flag for button ID 1000.
const INPUT_MANAGER_UP_PENDING: u32 = 0x261;
/// Physics-world vtable slot for the ray pick used by the move handler.
const PHYSICS_PICK_SLOT: u32 = 0x1C;
/// App-mode registry entry stride.
const MODE_ENTRY_STRIDE: u32 = 0x18;
/// App-mode registry entry hash offset.
const MODE_HASH_OFFSET: u32 = 0x04;
/// Defensive maximum registered app modes.
const MAX_MODES: u32 = 64;
/// Primary mouse button ID used by the left-click/drag handlers.
const PRIMARY_MOUSE_BUTTON: i32 = 1000;

/// One in-flight native gesture guard; rejects overlapping gestures without a hook.
static GESTURE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

/// Live objects and geometry required for one gesture.
struct LiveState {
    /// Verified SimCity app-mode object.
    app_mode: u32,
    /// Verified cGameInputManager object.
    input_manager: u32,
    /// Validated game viewport.
    viewport: ViewportRect,
}

/// RAII guard for the single in-flight native gesture slot.
struct FlightGuard;

impl FlightGuard {
    /// Acquire the slot, refusing an already running gesture.
    fn acquire() -> Result<Self, InteractionRefusal> {
        GESTURE_IN_FLIGHT
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| {
                InteractionRefusal::Denied(
                    "Another native interaction gesture is already in flight",
                )
            })
    }
}

impl Drop for FlightGuard {
    fn drop(&mut self) {
        GESTURE_IN_FLIGHT.store(false, Ordering::Release);
    }
}

/// Execute one admitted click or drag on the owning game thread.
pub(crate) fn apply(
    resolved: &ResolvedNativeTargets,
    admitted: &AdmittedInteraction,
    context: &InteractionContext<'_>,
) -> Result<Value, InteractionRefusal> {
    let plan = gesture::plan(&admitted.request)?;

    // Recheck authority and deadline immediately before touching native state.
    if context.expired() {
        return Err(InteractionRefusal::Denied(
            "The interaction operation expired before the seam applied it",
        ));
    }
    if !(context.authorize)() {
        return Err(InteractionRefusal::Denied(
            "Game operation authority was revoked, busy, or stale",
        ));
    }
    if let Some(capture_id) = admitted.request.capture_id()
        && !(context.capture_current)(capture_id)
    {
        return Err(InteractionRefusal::Denied(STALE_CAPTURE_REASON));
    }

    let _flight = FlightGuard::acquire()?;
    let live = match resolve_live_state(resolved) {
        Ok(live) => live,
        Err(reason) => {
            log_event(LogLevel::Warning, reason);
            return Err(InteractionRefusal::Unavailable(reason));
        }
    };
    let (start_x, start_y) = live
        .viewport
        .normalized_to_pixels(plan.start.0, plan.start.1)
        .ok_or(InteractionRefusal::Denied(
            "Gesture coordinates are outside the normalized viewport",
        ))?;
    let (end_x, end_y) = live
        .viewport
        .normalized_to_pixels(plan.end.0, plan.end.1)
        .ok_or(InteractionRefusal::Denied(
            "Gesture coordinates are outside the normalized viewport",
        ))?;

    let down_va = target_va(resolved, InteractionNativeTarget::AppModeDown)
        .map_err(InteractionRefusal::Unavailable)?;
    let up_va = target_va(resolved, InteractionNativeTarget::AppModeUp)
        .map_err(InteractionRefusal::Unavailable)?;
    let move_va = target_va(resolved, InteractionNativeTarget::AppModeMovePick)
        .map_err(InteractionRefusal::Unavailable)?;
    let down_va =
        verified_text_target(resolved, down_va).map_err(InteractionRefusal::Unavailable)?;
    let up_va = verified_text_target(resolved, up_va).map_err(InteractionRefusal::Unavailable)?;
    let move_va =
        verified_text_target(resolved, move_va).map_err(InteractionRefusal::Unavailable)?;

    // Fail closed when a previous event is still pending: the game's own input-manager update has
    // not consumed it, so the press/release flags observed below would be ambiguous.
    let down_before = input_flag(live.input_manager, INPUT_MANAGER_DOWN_FLAG)
        .map_err(InteractionRefusal::Unavailable)?;
    let up_before = input_flag(live.input_manager, INPUT_MANAGER_UP_PENDING)
        .map_err(InteractionRefusal::Unavailable)?;
    if down_before != 0 || up_before != 0 {
        return Err(InteractionRefusal::Unavailable(
            "The game input manager still holds an unprocessed mouse event; retry after the next frame",
        ));
    }

    // `APP_MODE_MOVE_SLOT` (+0x18) is `cGameAppMode::OnMouseWheel` (0x632870), which checks
    // `cLocalInputState::mButtons` bit 0 (`app_mode + 0x40 & 1`, left button currently down) and
    // therefore always returns 0 before mouse-down. Do not call it pre-press; drag samples invoke
    // it only after `down_va` succeeds.
    let pre_pick: u8 = 0;

    let down_return = call_mouse_button(down_va, live.app_mode, start_x, start_y)
        .map_err(InteractionRefusal::Unavailable)?;
    let down_flag = input_flag(live.input_manager, INPUT_MANAGER_DOWN_FLAG)
        .map_err(|reason| InteractionRefusal::Failed(reason.to_owned()))?;
    if down_flag == 0 {
        log_event(
            LogLevel::Warning,
            "mouse down was not forwarded: no input-manager press state",
        );
        return Err(InteractionRefusal::Unavailable(
            "The app-mode input gate did not forward the mouse down (no input-manager press state)",
        ));
    }
    let down_stored = read_position(live.app_mode, APP_MODE_DOWN_POSITION).is_some_and(|(x, y)| {
        geometry::position_matches(x, start_x) && geometry::position_matches(y, start_y)
    });

    let mut moves_applied = 0u32;
    let mut moves_ran = 0u32;
    for &(normalized_x, normalized_y) in &plan.samples {
        if context.expired() {
            return Err(InteractionRefusal::Failed(
                "The interaction deadline expired during the drag".to_owned(),
            ));
        }
        if !(context.authorize)() {
            return Err(InteractionRefusal::Failed(
                "Game operation authority was revoked during the drag".to_owned(),
            ));
        }
        let (pixel_x, pixel_y) = live
            .viewport
            .normalized_to_pixels(normalized_x, normalized_y)
            .ok_or(InteractionRefusal::Denied(
                "Drag coordinates are outside the normalized viewport",
            ))?;
        let result = call_move_pick(move_va, live.app_mode, pixel_x, pixel_y)
            .map_err(|reason| InteractionRefusal::Failed(reason.to_owned()))?;
        moves_applied += 1;
        if result != 0 {
            moves_ran += 1;
        }
    }

    if context.expired() {
        return Err(InteractionRefusal::Failed(
            "The interaction deadline expired before the mouse up".to_owned(),
        ));
    }
    if !(context.authorize)() {
        return Err(InteractionRefusal::Failed(
            "Game operation authority was revoked before the mouse up".to_owned(),
        ));
    }
    let up_pending_before = input_flag(live.input_manager, INPUT_MANAGER_UP_PENDING)
        .map_err(|reason| InteractionRefusal::Failed(reason.to_owned()))?;
    if up_pending_before != 0 {
        return Err(InteractionRefusal::Failed(
            "The input manager already held a pending mouse-up before the gesture completed"
                .to_owned(),
        ));
    }

    let up_return = call_mouse_button(up_va, live.app_mode, end_x, end_y)
        .map_err(|reason| InteractionRefusal::Failed(reason.to_owned()))?;
    let up_flag = input_flag(live.input_manager, INPUT_MANAGER_UP_PENDING)
        .map_err(|reason| InteractionRefusal::Failed(reason.to_owned()))?;
    if up_flag == 0 {
        log_event(
            LogLevel::Warning,
            "mouse up was not forwarded after the mouse down was accepted",
        );
        return Err(InteractionRefusal::Failed(
            "The app-mode input gate did not forward the mouse up after the mouse down was accepted"
                .to_owned(),
        ));
    }
    let up_stored = read_position(live.app_mode, APP_MODE_UP_POSITION).is_some_and(|(x, y)| {
        geometry::position_matches(x, end_x) && geometry::position_matches(y, end_y)
    });

    let receipt = json!({
        "seam": "native-interaction-v1",
        "gesture": if plan.is_drag { "drag" } else { "click" },
        "settled": true,
        "normalized": {
            "start": [plan.start.0, plan.start.1],
            "end": [plan.end.0, plan.end.1],
        },
        "pixels": {
            "start": [start_x, start_y],
            "end": [end_x, end_y],
            "viewport": [live.viewport.left, live.viewport.top, live.viewport.width, live.viewport.height],
        },
        "accepted": {
            "down": down_flag != 0,
            "up": up_flag != 0,
            "downPositionStored": down_stored,
            "upPositionStored": up_stored,
        },
        "moves": {
            "requested": plan.steps,
            "applied": moves_applied,
            "ran": moves_ran,
        },
        "calls": {
            "preMove": pre_pick,
            "down": down_return,
            "up": up_return,
        },
        "gates": {
            "buildVerified": true,
            "targetsVerified": true,
            "viewManager": true,
            "appMode": true,
            "activeMode": true,
            "inputManager": true,
            "physicsWorld": true,
            "inputFlag": false,
            "appModeGate": true,
            "uiInactive": true,
        },
        "qualification": "probe-only; live qualification pending",
    });
    log_event(
        LogLevel::Info,
        &format!("native interaction receipt {receipt}"),
    );
    Ok(receipt)
}

/// Emit one attributed host log line for the live probe and post-run evidence.
fn log_event(level: LogLevel, message: &str) {
    crate::win32_loader::emit_log(level, LogSourceType::Loader, "simoder.interaction", message);
}

/// Find the registered and active SimCity app mode in the view-manager registry.
fn find_simcity_app_mode(view: u32) -> Result<u32, &'static str> {
    let begin = read_u32_at(add(view, VIEW_MANAGER_MODES_BEGIN)?)
        .ok_or("interaction seam: app-mode registry begin is not readable")?;
    let end = read_u32_at(add(view, VIEW_MANAGER_MODES_END)?)
        .ok_or("interaction seam: app-mode registry end is not readable")?;
    let active_index = read_i32_at(add(view, VIEW_MANAGER_ACTIVE_INDEX)?)
        .ok_or("interaction seam: active app-mode index is not readable")?;
    if begin < MIN_VALID_USER_ADDRESS || end < begin {
        return Err("interaction seam: app-mode registry vector is invalid");
    }
    let span = end
        .checked_sub(begin)
        .ok_or("interaction seam: app-mode registry span overflows")?;
    if span == 0 || span % MODE_ENTRY_STRIDE != 0 {
        return Err("interaction seam: app-mode registry entry stride is invalid");
    }
    let count = span / MODE_ENTRY_STRIDE;
    if count > MAX_MODES {
        return Err("interaction seam: app-mode registry size is out of bounds");
    }
    let mut found = None;
    for index in 0..count {
        let entry = begin
            .checked_add(
                index
                    .checked_mul(MODE_ENTRY_STRIDE)
                    .ok_or("interaction seam: app-mode entry address overflows")?,
            )
            .ok_or("interaction seam: app-mode entry address overflows")?;
        let hash = read_u32_at(add(entry, MODE_HASH_OFFSET)?)
            .ok_or("interaction seam: app-mode registry entry is not readable")?;
        if hash == catalogue::SIMCITY_APP_MODE_HASH {
            let object = read_u32_at(entry)
                .ok_or("interaction seam: app-mode object pointer is not readable")?;
            let index =
                i32::try_from(index).map_err(|_| "interaction seam: app-mode index overflows")?;
            found = Some((index, object));
            break;
        }
    }
    let (index, object) =
        found.ok_or("interaction seam: the SimCity app mode is not registered")?;
    if active_index != index {
        log_event(
            LogLevel::Warning,
            &format!(
                "app-mode registry holds SimCity at index {index} but the active app-mode index is {active_index}"
            ),
        );
        return Err("interaction seam: the SimCity app mode is not the active app mode");
    }
    if object < MIN_VALID_USER_ADDRESS {
        return Err("interaction seam: the SimCity app-mode object is invalid");
    }
    Ok(object)
}

/// Resolve and verify the live game objects and geometry required to gesture.
fn resolve_live_state(resolved: &ResolvedNativeTargets) -> Result<LiveState, &'static str> {
    let image_base = resolved.image_base();
    let image_end = module_image_end(image_base)
        .ok_or("interaction seam: game module PE image bounds are unavailable")?;
    let text_start = resolved.text_start();
    let text_end = resolved.text_end();

    let view = read_global(image_base, catalogue::VIEW_MANAGER_GLOBAL_RVA)
        .ok_or("interaction seam: the app-mode/view manager is not available")?;
    let view_vtable = verify_object_vtable(
        view,
        image_base,
        image_end,
        catalogue::VIEW_MANAGER_VTABLE_RVA,
    )
    .ok_or("interaction seam: the view-manager vtable does not match the verified build")?;
    let view_camera_va = target_va(resolved, InteractionNativeTarget::ViewCamera)?;
    if vtable_slot(view_vtable, VIEW_MANAGER_CAMERA_SLOT)
        .filter(|va| text_contains(*va, text_start, text_end))
        != Some(view_camera_va)
    {
        return Err(
            "interaction seam: the view-manager camera slot does not match the verified target",
        );
    }
    let camera = read_u32_at(add(view, VIEW_MANAGER_CAMERA)?)
        .ok_or("interaction seam: the camera context is not readable")?;
    if camera < MIN_VALID_USER_ADDRESS {
        return Err("interaction seam: the camera context is not initialized");
    }
    let viewport_ptr = read_u32_at(add(camera, CAMERA_VIEWPORT)?)
        .ok_or("interaction seam: the viewport pointer is not readable")?;
    if viewport_ptr < MIN_VALID_USER_ADDRESS {
        return Err("interaction seam: the viewport is not initialized");
    }
    let viewport =
        read_viewport(viewport_ptr).ok_or("interaction seam: the viewport geometry is invalid")?;

    let app_mode = find_simcity_app_mode(view)?;
    let app_mode_vtable = verify_object_vtable(
        app_mode,
        image_base,
        image_end,
        catalogue::APP_MODE_VTABLE_RVA,
    )
    .ok_or("interaction seam: the SimCity app-mode vtable does not match the verified build")?;
    let down_va = target_va(resolved, InteractionNativeTarget::AppModeDown)?;
    let up_va = target_va(resolved, InteractionNativeTarget::AppModeUp)?;
    let move_va = target_va(resolved, InteractionNativeTarget::AppModeMovePick)?;
    if vtable_slot(app_mode_vtable, APP_MODE_DOWN_SLOT) != Some(down_va)
        || vtable_slot(app_mode_vtable, APP_MODE_UP_SLOT) != Some(up_va)
        || vtable_slot(app_mode_vtable, APP_MODE_MOVE_SLOT) != Some(move_va)
    {
        return Err("interaction seam: the app-mode mouse slots do not match the verified targets");
    }

    let input_manager = read_global(image_base, catalogue::INPUT_MANAGER_GLOBAL_RVA)
        .ok_or("interaction seam: the input manager is not available")?;
    let input_vtable = verify_object_vtable(
        input_manager,
        image_base,
        image_end,
        catalogue::INPUT_MANAGER_VTABLE_RVA,
    )
    .ok_or("interaction seam: the input-manager vtable does not match the verified build")?;
    if vtable_slot(input_vtable, INPUT_MANAGER_DOWN_SLOT)
        != Some(target_va(
            resolved,
            InteractionNativeTarget::InputOnMouseDown,
        )?)
        || vtable_slot(input_vtable, INPUT_MANAGER_UP_SLOT)
            != Some(target_va(
                resolved,
                InteractionNativeTarget::InputOnMouseUp,
            )?)
    {
        return Err(
            "interaction seam: the input-manager mouse slots do not match the verified targets",
        );
    }

    let scupdate = read_global(image_base, catalogue::SCUPDATE_GLOBAL_RVA)
        .ok_or("interaction seam: the active mode context is not available")?;
    let active_mode = read_u32_at(add(app_mode, APP_MODE_SCUPDATE)?)
        .ok_or("interaction seam: the app-mode active-mode pointer is not readable")?;
    if active_mode != scupdate {
        return Err(
            "interaction seam: the app-mode active-mode pointer does not match the SCUpdate singleton",
        );
    }
    verify_object_vtable(
        scupdate,
        image_base,
        image_end,
        catalogue::SCUPDATE_VTABLE_RVA,
    )
    .ok_or("interaction seam: the active-mode vtable does not match the verified build")?;

    let physics = read_global(image_base, catalogue::PHYSICS_WORLD_GLOBAL_RVA)
        .ok_or("interaction seam: the physics world is not available")?;
    let physics_vtable = verify_object_vtable(
        physics,
        image_base,
        image_end,
        catalogue::PHYSICS_WORLD_VTABLE_RVA,
    )
    .ok_or("interaction seam: the physics-world vtable does not match the verified build")?;
    if vtable_slot(physics_vtable, PHYSICS_PICK_SLOT)
        != Some(target_va(resolved, InteractionNativeTarget::PhysicsPick)?)
    {
        return Err(
            "interaction seam: the physics ray-pick slot does not match the verified target",
        );
    }

    // Note: `app_mode + 0x40` is `cLocalInputState::mButtons` bit 0 (primary button currently down),
    // NOT a foreground/activation gate; it is 0 when idle even in foreground. Do not gate clicks on it.
    let gate_object = read_u32_at(add(app_mode, APP_MODE_GATE_OBJECT)?)
        .ok_or("interaction seam: the active city game pointer is not readable")?;
    if gate_object < MIN_VALID_USER_ADDRESS {
        return Err("interaction seam: the active city game pointer is not initialized");
    }
    let gate_vtable = object_vtable_in_module(gate_object, image_base, image_end)
        .ok_or("interaction seam: the active city game vtable is outside the game module")?;
    if vtable_slot(gate_vtable, GATE_SCRIPTS_METHOD_OFFSET)
        .filter(|method| text_contains(*method, text_start, text_end))
        .is_none()
    {
        return Err(
            "interaction seam: the active city game scripts method is outside the verified .text",
        );
    }
    if !call_object_bool(
        gate_object,
        GATE_METHOD_OFFSET,
        image_base,
        image_end,
        text_start,
        text_end,
    )? {
        return Err("interaction seam: cEcoGame::IsActive returned false");
    }

    let ui_object = read_u32_at(add(app_mode, APP_MODE_UI_OBJECT)?)
        .ok_or("interaction seam: the app-mode UI object pointer is not readable")?;
    if ui_object >= MIN_VALID_USER_ADDRESS
        && call_object_bool(
            ui_object,
            UI_METHOD_OFFSET,
            image_base,
            image_end,
            text_start,
            text_end,
        )?
    {
        return Err("interaction seam: the game UI is active; refusing to click through it");
    }

    Ok(LiveState {
        app_mode,
        input_manager,
        viewport,
    })
}

/// Read the viewport rectangle from the engine viewport structure.
fn read_viewport(viewport: u32) -> Option<ViewportRect> {
    let left = read_u16_at(viewport.checked_add(VIEWPORT_LEFT)?)?;
    let top = read_u16_at(viewport.checked_add(VIEWPORT_TOP)?)?;
    let width = read_u16_at(viewport.checked_add(VIEWPORT_WIDTH)?)?;
    let height = read_u16_at(viewport.checked_add(VIEWPORT_HEIGHT)?)?;
    ViewportRect::new(left, top, width, height)
}

/// Read the PE32 SizeOfImage for the loaded module and return its image end address.
fn module_image_end(image_base: u32) -> Option<u32> {
    if read_u16_at(image_base)? != 0x5A4D {
        return None;
    }
    let lfanew = read_u32_at(image_base.checked_add(0x3C)?)?;
    if !(0x40..=0x1000).contains(&lfanew) {
        return None;
    }
    let pe_offset = image_base.checked_add(lfanew)?;
    if read_u32_at(pe_offset)? != 0x0000_4550 {
        return None;
    }
    let size_of_image = read_u32_at(pe_offset.checked_add(0x50)?)?;
    if !(0x1000..=0x0400_0000).contains(&size_of_image) {
        return None;
    }
    image_base.checked_add(size_of_image)
}

/// Verify an object pointer's vtable is inside the game module and equals expected_rva.
fn verify_object_vtable(
    object: u32,
    image_base: u32,
    image_end: u32,
    expected_rva: u32,
) -> Option<u32> {
    let vtable = object_vtable_in_module(object, image_base, image_end)?;
    let expected = image_base.checked_add(expected_rva)?;
    (vtable == expected).then_some(vtable)
}

/// Read an object's vtable pointer and require it to lie inside the game module image.
fn object_vtable_in_module(object: u32, image_base: u32, image_end: u32) -> Option<u32> {
    if object < MIN_VALID_USER_ADDRESS {
        return None;
    }
    let vtable = read_u32_at(object)?;
    (vtable >= image_base && vtable < image_end).then_some(vtable)
}

/// Invoke a verified object's zero-stack-argument thiscall boolean method.
fn call_object_bool(
    object: u32,
    method_offset: u32,
    image_base: u32,
    image_end: u32,
    text_start: u32,
    text_end: u32,
) -> Result<bool, &'static str> {
    let vtable = object_vtable_in_module(object, image_base, image_end)
        .ok_or("interaction seam: an app-mode gate object vtable is outside the game module")?;
    let method = vtable_slot(vtable, method_offset)
        .filter(|method| text_contains(*method, text_start, text_end))
        .ok_or("interaction seam: an app-mode gate method is outside the verified .text")?;
    // SAFETY: method is a verified .text entry for a zero-stack-argument thiscall boolean method
    // on a live game object that the engine itself invokes from the app-mode mouse handlers.
    let result = unsafe {
        let function: unsafe extern "thiscall" fn(u32) -> u8 = std::mem::transmute(method as usize);
        function(object)
    };
    Ok(result != 0)
}

/// Read a global object pointer at image_base + rva.
fn read_global(image_base: u32, rva: u32) -> Option<u32> {
    let value = read_u32_at(image_base.checked_add(rva)?)?;
    (value >= MIN_VALID_USER_ADDRESS).then_some(value)
}

/// Read one vtable pointer-sized slot.
fn vtable_slot(vtable: u32, offset: u32) -> Option<u32> {
    read_u32_at(vtable.checked_add(offset)?)
}

/// Return the resolved target VA or a fail-closed resolution error.
fn target_va(
    resolved: &ResolvedNativeTargets,
    target: InteractionNativeTarget,
) -> Result<u32, &'static str> {
    resolved
        .va(target)
        .ok_or("interaction seam: a verified native target address is missing")
}

/// Verify a call target lies inside the loaded .text section.
fn verified_text_target(
    resolved: &ResolvedNativeTargets,
    address: u32,
) -> Result<u32, &'static str> {
    if text_contains(address, resolved.text_start(), resolved.text_end()) {
        Ok(address)
    } else {
        Err("interaction seam: a native call target is outside the verified .text")
    }
}

/// Whether address lies inside the verified text range.
fn text_contains(address: u32, text_start: u32, text_end: u32) -> bool {
    address >= text_start && address < text_end
}

/// Read one input-manager flag byte at base + offset.
fn input_flag(base: u32, offset: u32) -> Result<u8, &'static str> {
    read_u8_at(add(base, offset)?)
        .ok_or("interaction seam: an input-manager state flag is not readable")
}

/// Read an app-mode position pair (x, y floats) at base + offset.
fn read_position(base: u32, offset: u32) -> Option<(f32, f32)> {
    let x = read_f32_at(base.checked_add(offset)?)?;
    let y = read_f32_at(base.checked_add(offset.checked_add(4)?)?)?;
    Some((x, y))
}

/// Checked 32-bit address addition with a fail-closed overflow error.
fn add(base: u32, offset: u32) -> Result<u32, &'static str> {
    base.checked_add(offset)
        .ok_or("interaction seam: address arithmetic overflowed")
}

/// Read a u8 through the shared bounded process-memory helper.
fn read_u8_at(address: u32) -> Option<u8> {
    read_struct::<u8>(address as usize)
}

/// Read a u16 through the shared bounded process-memory helper.
fn read_u16_at(address: u32) -> Option<u16> {
    read_struct::<u16>(address as usize)
}

/// Read a u32 through the shared bounded process-memory helper.
fn read_u32_at(address: u32) -> Option<u32> {
    read_struct::<u32>(address as usize)
}

/// Read an i32 through the shared bounded process-memory helper.
fn read_i32_at(address: u32) -> Option<i32> {
    read_struct::<i32>(address as usize)
}

/// Read an f32 through the shared bounded process-memory helper.
fn read_f32_at(address: u32) -> Option<f32> {
    read_struct::<f32>(address as usize)
}

/// Call the cGameAppMode mouse down/up handler with the primary mouse button.
///
/// The ABI is u8 __thiscall(this, int buttonId, float x, float y, uint flags) with ret 0x10,
/// verified from the app-mode handlers and input-manager enqueuers of the retail build.
fn call_mouse_button(address: u32, app_mode: u32, x: f32, y: f32) -> Result<u8, &'static str> {
    // SAFETY: address is a verified .text entry selected by the target catalogue and checked
    // against the live app-mode vtable slot; the thiscall signature matches the engine handlers.
    let result = unsafe {
        let function: unsafe extern "thiscall" fn(u32, i32, f32, f32, u32) -> u8 =
            std::mem::transmute(address as usize);
        function(app_mode, PRIMARY_MOUSE_BUTTON, x, y, 0)
    };
    Ok(result)
}

/// Call `cGameAppMode::OnMouseMove` (`0x0063_2840`) at one client-pixel position.
///
/// The ABI is `u8 __thiscall(this, float x, float y, uint flags)` with `ret 0x0C`, verified from
/// the live `SimCity.exe 10.3.6.0` prologue (`mov al, 1; ret 0x0C`).
fn call_move_pick(address: u32, app_mode: u32, x: f32, y: f32) -> Result<u8, &'static str> {
    // SAFETY: address is a verified .text entry selected by the target catalogue and checked
    // against the live app-mode vtable slot (+0x14); the 3-arg thiscall matches `ret 0x0C`.
    let result = unsafe {
        let function: unsafe extern "thiscall" fn(u32, f32, f32, u32) -> u8 =
            std::mem::transmute(address as usize);
        function(app_mode, x, y, 0)
    };
    Ok(result)
}
