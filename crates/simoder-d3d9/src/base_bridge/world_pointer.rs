#![forbid(unsafe_code)]

//! Generic world-space pointer capture state shared between `win32_window_dispatch`
//! and `Simoder-Base`'s `world-tool` service (`__simoder_base.worldPointer`).
//!
//! Tracks which mods have an active world-space pointer tool enabled and buffers bounded
//! `(phase, x, y, z, shift, ctrl, alt)` events coalescing adjacent `Drag` updates so
//! interactive brush/placement tools receive low-latency clicks and smooth drags.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

use mlua::{Lua, Table};
use parking_lot::Mutex;

/// Maximum buffered world-pointer events between UI dispatch ticks.
pub const MAX_PENDING_WORLD_POINTER_EVENTS: usize = 32;

/// Lifecycle phase of a captured primary-button world-space interaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorldPointerPhase {
    /// Initial primary-button press over the 3D world.
    Down,
    /// Pointer move or hold tick while primary button remains pressed.
    Drag,
    /// Primary-button release or capture loss.
    Up,
}

impl WorldPointerPhase {
    /// Wire string exposed to Luau scripts.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Down => "down",
            Self::Drag => "drag",
            Self::Up => "up",
        }
    }
}

/// One raycast world-space pointer event captured on the owning game window thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WorldPointerEvent {
    /// Interaction phase (`down`, `drag`, or `up`).
    pub phase: WorldPointerPhase,
    /// World-space X coordinate in meters.
    pub x: f32,
    /// World-space Y coordinate in meters.
    pub y: f32,
    /// World-space Z elevation in meters.
    pub z: f32,
    /// Whether `Shift` was held during the event.
    pub shift: bool,
    /// Whether `Ctrl` was held during the event.
    pub ctrl: bool,
    /// Whether `Alt` was held during the event.
    pub alt: bool,
}

static WORLD_POINTER_ACTIVE: AtomicBool = AtomicBool::new(false);
static WORLD_POINTER_PENDING: AtomicBool = AtomicBool::new(false);
static ACTIVE_OWNERS: Mutex<BTreeSet<String>> = parking_lot::const_mutex(BTreeSet::new());
static PENDING_EVENTS: Mutex<VecDeque<WorldPointerEvent>> =
    parking_lot::const_mutex(VecDeque::new());

/// Enable or disable world-pointer capture for `owner`.
pub(crate) fn set_owner_active(owner: &str, active: bool) {
    if owner.is_empty() {
        return;
    }
    let mut owners = ACTIVE_OWNERS.lock();
    if active {
        owners.insert(owner.to_owned());
    } else {
        owners.remove(owner);
    }
    WORLD_POINTER_ACTIVE.store(!owners.is_empty(), Ordering::Release);
}

/// Clear world-pointer capture for `owner` during mod disable or hot-reload.
pub(crate) fn clear_owner(owner: &str) {
    let mut owners = ACTIVE_OWNERS.lock();
    if owners.remove(owner) {
        WORLD_POINTER_ACTIVE.store(!owners.is_empty(), Ordering::Release);
    }
}

/// Clear all active owners and pending events during host shutdown.
pub(crate) fn clear_all() {
    ACTIVE_OWNERS.lock().clear();
    WORLD_POINTER_ACTIVE.store(false, Ordering::Release);
    PENDING_EVENTS.lock().clear();
    WORLD_POINTER_PENDING.store(false, Ordering::Release);
}

/// Lock-free check indicating whether at least one mod currently captures world clicks.
pub(crate) fn is_active() -> bool {
    WORLD_POINTER_ACTIVE.load(Ordering::Acquire)
}

/// Lock-free check indicating whether buffered world-pointer events await dispatch.
pub(crate) fn has_pending_events() -> bool {
    WORLD_POINTER_PENDING.load(Ordering::Acquire)
}

/// Enqueue a captured world-pointer event, coalescing adjacent `Drag` events in place.
pub(crate) fn push_event(event: WorldPointerEvent) {
    let mut queue = PENDING_EVENTS.lock();
    if event.phase == WorldPointerPhase::Drag
        && let Some(back) = queue.back_mut()
        && back.phase == WorldPointerPhase::Drag
    {
        *back = event;
        WORLD_POINTER_PENDING.store(true, Ordering::Release);
        return;
    }
    if queue.len() >= MAX_PENDING_WORLD_POINTER_EVENTS {
        queue.pop_front();
    }
    queue.push_back(event);
    WORLD_POINTER_PENDING.store(true, Ordering::Release);
}

/// Drain all buffered world-pointer events in FIFO order.
pub(crate) fn drain_events() -> Vec<WorldPointerEvent> {
    let mut queue = PENDING_EVENTS.lock();
    let drained: Vec<WorldPointerEvent> = queue.drain(..).collect();
    WORLD_POINTER_PENDING.store(false, Ordering::Release);
    drained
}

/// Build the frozen host-private `__simoder_base.worldPointer` Luau table.
pub(super) fn build_host_world_pointer_table(lua: &Lua) -> Result<Table, String> {
    let tbl = lua.create_table().map_err(|e| e.to_string())?;
    tbl.set("version", 1u32).map_err(|e| e.to_string())?;
    tbl.set(
        "setActive",
        lua.create_function(|_, (owner, active): (String, bool)| {
            set_owner_active(&owner, active);
            Ok(())
        })
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set(
        "clearOwner",
        lua.create_function(|_, owner: String| {
            clear_owner(&owner);
            Ok(())
        })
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
    tbl.set(
        "pollEvents",
        lua.create_function(|lua, ()| {
            let events = drain_events();
            let out = lua.create_table_with_capacity(events.len(), 0)?;
            for (i, ev) in events.into_iter().enumerate() {
                let row = lua.create_table()?;
                row.set("phase", ev.phase.as_str())?;
                row.set("x", ev.x)?;
                row.set("y", ev.y)?;
                row.set("z", ev.z)?;
                row.set("shift", ev.shift)?;
                row.set("ctrl", ev.ctrl)?;
                row.set("alt", ev.alt)?;
                out.raw_set(i + 1, row)?;
            }
            Ok(out)
        })
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    tbl.set_readonly(true);
    Ok(tbl)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(phase: WorldPointerPhase, x: f32) -> WorldPointerEvent {
        WorldPointerEvent {
            phase,
            x,
            y: 0.0,
            z: 0.0,
            shift: false,
            ctrl: false,
            alt: false,
        }
    }

    #[test]
    fn owners_activate_and_clear_independently() {
        clear_all();
        assert!(!is_active());
        set_owner_active("test.wp.a", true);
        set_owner_active("test.wp.b", true);
        assert!(is_active());
        clear_owner("test.wp.a");
        assert!(is_active());
        set_owner_active("test.wp.b", false);
        assert!(!is_active());
    }

    #[test]
    fn adjacent_drags_coalesce_and_queue_stays_bounded() {
        clear_all();
        push_event(ev(WorldPointerPhase::Down, 1.0));
        push_event(ev(WorldPointerPhase::Drag, 2.0));
        push_event(ev(WorldPointerPhase::Drag, 3.0));
        push_event(ev(WorldPointerPhase::Up, 4.0));
        assert!(has_pending_events());
        let events = drain_events();
        assert!(!has_pending_events());
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].phase, WorldPointerPhase::Down);
        assert_eq!(events[1].phase, WorldPointerPhase::Drag);
        assert_eq!(events[1].x, 3.0);
        assert_eq!(events[2].phase, WorldPointerPhase::Up);

        for i in 0..(MAX_PENDING_WORLD_POINTER_EVENTS + 10) {
            push_event(ev(WorldPointerPhase::Down, i as f32));
        }
        let capped = drain_events();
        assert_eq!(capped.len(), MAX_PENDING_WORLD_POINTER_EVENTS);
        assert_eq!(capped[0].x, 10.0);
    }
}
