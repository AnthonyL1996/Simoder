//! Retail `SC::cVehiclePathPool::Resize` (`0x0089FFB0`) heap pointer-relocation stability fix.
//!
//! In retail `SimCity.exe` (`10.3.6.0`), `SC::cVehiclePathPool` (vtable `0x00D2_6B3C`) inherits an
//! intrusive min-heap `mHeap` (`eastl::vector<PathNode*>`) at `this + 0x58` and owns two directional
//! node buffers: `mNodes[0]` (`this + 0xCC`) and `mNodes[1]` (`this + 0xDC`).
//!
//! `SC::cVehiclePathPool::Init` (`0x0089FE20`) pre-reserves `0x800` (2048) elements in each buffer.
//! Unlike the base class `GB::cPathRouteInfo::ResizeNodes` (`0x00C2D360`), the override
//! `SC::cVehiclePathPool::Resize` (`0x0089FFB0`, vtable slot `+0x20` at `0x00D2_6B5C`) resizes both
//! node vectors without relocating the raw `PathNode*` pointers stored in `mHeap`. When a city
//! exceeds 2048 road edges, those pointers dangle into freed memory and subsequently crash with
//! `0xC0000005` inside `MinHeap::UpdatePriority` (`0x005621BF`) or `MinHeap::SiftDown` (`0x00562054`).
//!
//! This module replaces vtable slot `+0x20` with a thin `extern "thiscall"` wrapper that snapshots
//! `(direction, edge_idx)` origins before invoking the original `Resize`, remaps all surviving
//! heap pointers to the new `mNodes[0]`/`mNodes[1]` buffers afterward, and restores the min-heap
//! invariant if shrinking truncated any queued nodes.

use std::mem::{offset_of, size_of};

/// 16-byte intrusive min-heap node stored in `SC::cVehiclePathPool::mNodes[0]` / `mNodes[1]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PathNode {
    /// Min-heap priority key (`+0x00`).
    pub(crate) priority: f32,
    /// Current index inside `mHeap`, or `-1` when not queued (`+0x04`).
    pub(crate) heap_idx: i32,
    /// Current congestion/path cost value (`+0x08`).
    pub(crate) current: f32,
    /// Target congestion/path cost value (`+0x0C`).
    pub(crate) target: f32,
}

const _: () = {
    assert!(size_of::<PathNode>() == 16);
    assert!(offset_of!(PathNode, heap_idx) == 4);
};

/// Logical origin of one `PathNode*` entry inside `SC::cVehiclePathPool::mHeap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeapEntryOrigin {
    /// Element index inside `mNodes[0]` (`this + 0xCC`).
    Dir0(usize),
    /// Element index inside `mNodes[1]` (`this + 0xDC`).
    Dir1(usize),
    /// Pointer outside both directional buffers, preserved verbatim.
    Foreign(usize),
}

/// Snapshot of an `eastl::vector<PathNode>` header (`begin`, `end`, `cap_end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NodeBufferBounds {
    /// Pointer to the first element (`vec + 0x00`).
    pub(crate) begin: usize,
    /// One-past-the-last active element pointer (`vec + 0x04`).
    pub(crate) end: usize,
    /// One-past-the-last allocated capacity pointer (`vec + 0x08`).
    pub(crate) cap_end: usize,
}

impl NodeBufferBounds {
    /// Number of active [`PathNode`] elements currently stored in the vector.
    pub(crate) const fn len(self) -> usize {
        self.end.saturating_sub(self.begin) / size_of::<PathNode>()
    }

    /// Allocated capacity in [`PathNode`] elements before reallocation is required.
    pub(crate) const fn cap(self) -> usize {
        self.cap_end.saturating_sub(self.begin) / size_of::<PathNode>()
    }
}

/// Return `true` when resizing `mNodes[0]`/`mNodes[1]` to `new_count` can invalidate `mHeap` pointers.
pub(crate) const fn needs_heap_relocation(
    heap_len: usize,
    old0: NodeBufferBounds,
    old1: NodeBufferBounds,
    new_count: usize,
) -> bool {
    heap_len > 0
        && (new_count > old0.cap()
            || new_count > old1.cap()
            || new_count < old0.len()
            || new_count < old1.len())
}

/// Classify each live pointer in `heap_ptrs` against the pre-resize directional node buffers.
pub(crate) fn snapshot_heap_origins(
    heap_ptrs: &[usize],
    old0: NodeBufferBounds,
    old1: NodeBufferBounds,
) -> Vec<HeapEntryOrigin> {
    let stride = size_of::<PathNode>();
    heap_ptrs
        .iter()
        .map(|&ptr| {
            if old0.begin != 0
                && ptr >= old0.begin
                && ptr < old0.end
                && (ptr - old0.begin).is_multiple_of(stride)
            {
                HeapEntryOrigin::Dir0((ptr - old0.begin) / stride)
            } else if old1.begin != 0
                && ptr >= old1.begin
                && ptr < old1.end
                && (ptr - old1.begin).is_multiple_of(stride)
            {
                HeapEntryOrigin::Dir1((ptr - old1.begin) / stride)
            } else {
                HeapEntryOrigin::Foreign(ptr)
            }
        })
        .collect()
}

/// Remap snapshotted heap entry origins into `out_heap` using the post-resize buffer bases.
///
/// Entries whose original index was truncated away by a shrinking resize are omitted.
/// Returns `(kept_count, truncated_any)`.
pub(crate) fn remap_heap_pointers(
    origins: &[HeapEntryOrigin],
    new0_begin: usize,
    new0_len: usize,
    new1_begin: usize,
    new1_len: usize,
    out_heap: &mut [usize],
) -> (usize, bool) {
    let stride = size_of::<PathNode>();
    let mut kept = 0usize;
    let mut truncated_any = false;

    for &origin in origins {
        let remapped = match origin {
            HeapEntryOrigin::Dir0(idx) if new0_begin != 0 && idx < new0_len => {
                new0_begin.checked_add(idx * stride)
            }
            HeapEntryOrigin::Dir1(idx) if new1_begin != 0 && idx < new1_len => {
                new1_begin.checked_add(idx * stride)
            }
            HeapEntryOrigin::Dir0(_) | HeapEntryOrigin::Dir1(_) => None,
            HeapEntryOrigin::Foreign(ptr) => Some(ptr),
        };
        match remapped {
            Some(ptr) => {
                out_heap[kept] = ptr;
                kept += 1;
            }
            None => {
                truncated_any = true;
            }
        }
    }

    (kept, truncated_any)
}

/// Minimal view over an intrusive min-heap used by [`rebuild_min_heap_indices`].
pub(crate) trait MinHeapView {
    /// Number of live slots in the heap.
    fn len(&self) -> usize;
    /// Priority key of the node currently at `slot`.
    fn priority(&self, slot: usize) -> f32;
    /// Swap the pointers stored at `a` and `b` and update both nodes' `heap_idx`.
    fn swap(&mut self, a: usize, b: usize);
    /// Record `heap_idx` on the node currently stored at `slot`.
    fn set_index(&mut self, slot: usize, heap_idx: i32);
}

/// Restore the min-heap ordering (`parent.priority <= child.priority`) and refresh `heap_idx`
/// across `0..heap.len()` after shrinking removed one or more queued entries.
pub(crate) fn rebuild_min_heap_indices(heap: &mut impl MinHeapView) {
    let heap_len = heap.len();
    for idx in 0..heap_len {
        heap.set_index(idx, idx as i32);
    }
    if heap_len <= 1 {
        return;
    }

    for start in (0..(heap_len / 2)).rev() {
        let mut parent = start;
        loop {
            let left = parent * 2 + 1;
            if left >= heap_len {
                break;
            }
            let right = left + 1;
            let smallest = if right < heap_len && heap.priority(left) > heap.priority(right) {
                right
            } else {
                left
            };
            if heap.priority(parent) <= heap.priority(smallest) {
                break;
            }
            heap.swap(parent, smallest);
            parent = smallest;
        }
    }
}

/// Install the `SC::cVehiclePathPool::Resize` (`0x0089FFB0`) heap pointer-relocation fix on
/// verified 32-bit retail `SimCity.exe`.
///
/// Returns the patched vtable slot virtual address on success.
#[cfg_attr(not(all(target_arch = "x86", target_os = "windows", not(test))), allow(dead_code))]
pub(crate) fn install_vehicle_path_pool_resize_fix() -> Result<usize, String> {
    #[cfg(all(target_arch = "x86", target_os = "windows", not(test)))]
    {
        live_x86::install()
    }
    #[cfg(not(all(target_arch = "x86", target_os = "windows", not(test))))]
    {
        Ok(0)
    }
}

/// Restore the retail `SC::cVehiclePathPool::Resize` vtable slot if our wrapper still owns it.
#[cfg_attr(not(all(target_arch = "x86", target_os = "windows", not(test))), allow(dead_code))]
pub(crate) fn uninstall_vehicle_path_pool_resize_fix() {
    #[cfg(all(target_arch = "x86", target_os = "windows", not(test)))]
    {
        live_x86::uninstall();
    }
}

#[cfg(all(target_arch = "x86", target_os = "windows", not(test)))]
#[allow(unsafe_code)]
mod live_x86 {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::time::Duration;

    use simoder_core::{LogLevel, LogSourceType};

    use super::{
        HeapEntryOrigin, MinHeapView, NodeBufferBounds, PathNode, needs_heap_relocation,
        rebuild_min_heap_indices, remap_heap_pointers, snapshot_heap_origins,
    };
    use crate::win32_hook_util::{main_module_base, read_bytes_exact, read_struct};
    use crate::win32_loader::emit_log;
    use crate::win32_pointer_slot::compare_exchange_pointer_slot;

    /// `SC::cVehiclePathPool` vtable slot `+0x20` RVA (`0x00D2_6B5C - 0x0040_0000`).
    const VEHICLE_PATH_POOL_RESIZE_SLOT_RVA: usize = 0x0092_6B5C;
    /// `SC::cVehiclePathPool::Resize` original function RVA (`0x0089_FFB0 - 0x0040_0000`).
    const VEHICLE_PATH_POOL_RESIZE_ORIG_RVA: usize = 0x0049_FFB0;
    /// Verified 20-byte retail `10.3.6.0` prologue of `SC::cVehiclePathPool::Resize`.
    const VEHICLE_PATH_POOL_RESIZE_PROLOGUE: [u8; 20] = [
        0x53, 0x55, 0x56, 0x8B, 0x74, 0x24, 0x10, 0x57, 0x8B, 0xF9, 0x56, 0x8D, 0x8F, 0xAC, 0x00,
        0x00, 0x00, 0xE8, 0x3A, 0x37,
    ];

    /// `mHeap` (`eastl::vector<PathNode*>`) offset inside `SC::cVehiclePathPool`.
    const OFF_HEAP_VEC: usize = 0x58;
    /// `mNodes[0]` (`eastl::vector<PathNode>`) offset inside `SC::cVehiclePathPool`.
    const OFF_NODES0_VEC: usize = 0xCC;
    /// `mNodes[1]` (`eastl::vector<PathNode>`) offset inside `SC::cVehiclePathPool`.
    const OFF_NODES1_VEC: usize = 0xDC;
    /// Defensive sanity ceiling for `mHeap` element count.
    const MAX_HEAP_LEN: usize = 1_000_000;

    type ResizeFn = unsafe extern "thiscall" fn(usize, u32);

    static SLOT_VA: AtomicUsize = AtomicUsize::new(0);
    static ORIG_VA: AtomicUsize = AtomicUsize::new(0);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
    static RELOCATED_COUNT: AtomicU32 = AtomicU32::new(0);

    struct InFlightGuard;

    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        }
    }

    pub(super) fn install() -> Result<usize, String> {
        if INSTALLED.load(Ordering::Acquire) {
            return Ok(SLOT_VA.load(Ordering::Acquire));
        }

        let base = main_module_base()
            .ok_or_else(|| "cannot resolve main executable base address".to_string())?
            as usize;
        let slot_va = base + VEHICLE_PATH_POOL_RESIZE_SLOT_RVA;
        let orig_va = base + VEHICLE_PATH_POOL_RESIZE_ORIG_RVA;

        let current_slot = read_struct::<u32>(slot_va)
            .ok_or_else(|| format!("cannot read cVehiclePathPool vtable slot at 0x{slot_va:08X}"))?
            as usize;
        if current_slot != orig_va {
            return Err(format!(
                "cVehiclePathPool::Resize slot 0x{slot_va:08X} holds 0x{current_slot:08X}, expected 0x{orig_va:08X}"
            ));
        }

        let mut prologue = [0u8; VEHICLE_PATH_POOL_RESIZE_PROLOGUE.len()];
        if !read_bytes_exact(orig_va, &mut prologue) {
            return Err(format!(
                "cannot read cVehiclePathPool::Resize prologue at 0x{orig_va:08X}"
            ));
        }
        if prologue != VEHICLE_PATH_POOL_RESIZE_PROLOGUE {
            return Err(format!(
                "cVehiclePathPool::Resize prologue mismatch at 0x{orig_va:08X}"
            ));
        }

        // Publish targets before exposing the hook pointer to concurrent game threads.
        SLOT_VA.store(slot_va, Ordering::Release);
        ORIG_VA.store(orig_va, Ordering::Release);

        let replacement = hook_vehicle_path_pool_resize as *const () as usize;
        // SAFETY: Verified retail 10.3.6.0 vtable slot `+0x20` and function prologue; both
        // share `void __thiscall(this, u32)` and stay mapped for process lifetime.
        let exchange = unsafe { compare_exchange_pointer_slot(slot_va, orig_va, replacement) }?;
        if exchange.previous != orig_va {
            return Err(format!(
                "cVehiclePathPool::Resize slot 0x{slot_va:08X} raced with 0x{:08X}",
                exchange.previous
            ));
        }

        INSTALLED.store(true, Ordering::Release);
        Ok(slot_va)
    }

    pub(super) fn uninstall() {
        if !INSTALLED.load(Ordering::Acquire) {
            return;
        }
        let slot_va = SLOT_VA.load(Ordering::Acquire);
        let orig_va = ORIG_VA.load(Ordering::Acquire);
        let replacement = hook_vehicle_path_pool_resize as *const () as usize;

        for _ in 0..50 {
            if IN_FLIGHT.load(Ordering::Acquire) == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }

        // SAFETY: Restoring retail vtable slot `+0x20` only when our wrapper still owns it.
        if let Ok(exchange) =
            unsafe { compare_exchange_pointer_slot(slot_va, replacement, orig_va) }
            && (exchange.previous == replacement || exchange.previous == orig_va)
        {
            INSTALLED.store(false, Ordering::Release);
        }
    }

    unsafe fn read_node_bounds(vec_addr: usize) -> NodeBufferBounds {
        // SAFETY: Caller verified `this` is a live `SC::cVehiclePathPool` instance.
        unsafe {
            NodeBufferBounds {
                begin: std::ptr::read(vec_addr as *const usize),
                end: std::ptr::read((vec_addr + 4) as *const usize),
                cap_end: std::ptr::read((vec_addr + 8) as *const usize),
            }
        }
    }

    unsafe fn read_heap_header(this: usize) -> Option<(usize, usize)> {
        // SAFETY: Caller verified `this` is a live `SC::cVehiclePathPool` instance.
        let (begin, end) = unsafe {
            (
                std::ptr::read((this + OFF_HEAP_VEC) as *const usize),
                std::ptr::read((this + OFF_HEAP_VEC + 4) as *const usize),
            )
        };
        if begin == 0 || end < begin {
            return None;
        }
        let byte_len = end - begin;
        if byte_len % std::mem::size_of::<usize>() != 0 {
            return None;
        }
        let len = byte_len / std::mem::size_of::<usize>();
        if len > MAX_HEAP_LEN {
            return None;
        }
        Some((begin, len))
    }

    unsafe fn capture_origins(this: usize, new_count: u32) -> Option<Vec<HeapEntryOrigin>> {
        if this == 0 {
            return None;
        }
        // SAFETY: `this` is a live `SC::cVehiclePathPool` passed from game code.
        let (heap_begin, heap_len) = unsafe { read_heap_header(this)? };
        // SAFETY: Reading `mNodes[0]` and `mNodes[1]` vector headers from live `this`.
        let old0 = unsafe { read_node_bounds(this + OFF_NODES0_VEC) };
        // SAFETY: Reading `mNodes[1]` vector header from live `this`.
        let old1 = unsafe { read_node_bounds(this + OFF_NODES1_VEC) };
        if !needs_heap_relocation(heap_len, old0, old1, new_count as usize) {
            return None;
        }
        // SAFETY: `heap_begin` covers `heap_len` valid `usize` pointers within `mHeap`.
        let heap_ptrs = unsafe { std::slice::from_raw_parts(heap_begin as *const usize, heap_len) };
        Some(snapshot_heap_origins(heap_ptrs, old0, old1))
    }

    unsafe fn apply_relocation(this: usize, new_count: u32, origins: &[HeapEntryOrigin]) {
        // SAFETY: `this` is a live `SC::cVehiclePathPool` after original `Resize` returned.
        let Some((heap_begin, heap_len)) = (unsafe { read_heap_header(this) }) else {
            return;
        };
        if heap_len != origins.len() {
            return;
        }
        // SAFETY: Reading updated `mNodes[0]` and `mNodes[1]` headers after `Resize`.
        let new0 = unsafe { read_node_bounds(this + OFF_NODES0_VEC) };
        // SAFETY: Reading updated `mNodes[1]` header after `Resize`.
        let new1 = unsafe { read_node_bounds(this + OFF_NODES1_VEC) };
        // SAFETY: `heap_begin` covers `heap_len` writable `PathNode*` slots exclusively owned by `this`.
        let out_heap =
            unsafe { std::slice::from_raw_parts_mut(heap_begin as *mut usize, heap_len) };
        let (kept, truncated_any) =
            remap_heap_pointers(origins, new0.begin, new0.len(), new1.begin, new1.len(), out_heap);

        if truncated_any {
            let new_end = heap_begin + kept * std::mem::size_of::<usize>();
            // SAFETY: Updating `mHeap.mpEnd` to reflect dropped out-of-range entries.
            unsafe {
                std::ptr::write((this + OFF_HEAP_VEC + 4) as *mut usize, new_end);
            }
            let mut view = LiveMinHeap {
                heap: &mut out_heap[..kept],
                new0,
                new1,
            };
            rebuild_min_heap_indices(&mut view);
        }

        let count = RELOCATED_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count == 1 || count.is_power_of_two() {
            emit_log(
                LogLevel::Info,
                LogSourceType::Loader,
                "simoder.stability",
                &format!(
                    "Relocated cVehiclePathPool mHeap pointers on resize #{count} (new_count={new_count}, kept={kept}, truncated={truncated_any})"
                ),
            );
        }
    }

    struct LiveMinHeap<'a> {
        heap: &'a mut [usize],
        new0: NodeBufferBounds,
        new1: NodeBufferBounds,
    }

    impl LiveMinHeap<'_> {
        fn is_owned_node(&self, ptr: usize) -> bool {
            let in_dir0 = self.new0.begin != 0 && ptr >= self.new0.begin && ptr < self.new0.end;
            let in_dir1 = self.new1.begin != 0 && ptr >= self.new1.begin && ptr < self.new1.end;
            in_dir0 || in_dir1
        }
    }

    impl MinHeapView for LiveMinHeap<'_> {
        fn len(&self) -> usize {
            self.heap.len()
        }

        fn priority(&self, slot: usize) -> f32 {
            let ptr = self.heap[slot];
            if self.is_owned_node(ptr) {
                // SAFETY: Verified pointer inside live `mNodes[0]` or `mNodes[1]`.
                unsafe { (*(ptr as *const PathNode)).priority }
            } else {
                f32::INFINITY
            }
        }

        fn swap(&mut self, a: usize, b: usize) {
            self.heap.swap(a, b);
            self.set_index(a, a as i32);
            self.set_index(b, b as i32);
        }

        fn set_index(&mut self, slot: usize, heap_idx: i32) {
            let ptr = self.heap[slot];
            if self.is_owned_node(ptr) {
                // SAFETY: Verified pointer inside live `mNodes[0]` or `mNodes[1]`.
                unsafe {
                    (*(ptr as *mut PathNode)).heap_idx = heap_idx;
                }
            }
        }
    }

    unsafe extern "thiscall" fn hook_vehicle_path_pool_resize(this: usize, new_count: u32) {
        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        let _guard = InFlightGuard;

        let orig_va = ORIG_VA.load(Ordering::Acquire);
        if orig_va == 0 {
            return;
        }
        // SAFETY: `orig_va` is the verified retail `SC::cVehiclePathPool::Resize` entry.
        let original: ResizeFn = unsafe { std::mem::transmute(orig_va) };

        let origins = catch_unwind(AssertUnwindSafe(|| unsafe {
            capture_origins(this, new_count)
        }))
        .ok()
        .flatten();

        // SAFETY: Forwarding exact `(this, new_count)` to retail `SC::cVehiclePathPool::Resize`.
        unsafe { original(this, new_count) };

        if let Some(origins) = origins {
            let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                apply_relocation(this, new_count, &origins);
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(begin: usize, len: usize, cap: usize) -> NodeBufferBounds {
        let stride = size_of::<PathNode>();
        NodeBufferBounds {
            begin,
            end: begin + len * stride,
            cap_end: begin + cap * stride,
        }
    }

    fn node(priority: f32, heap_idx: i32) -> PathNode {
        PathNode {
            priority,
            heap_idx,
            current: priority,
            target: priority,
        }
    }

    #[test]
    fn fast_path_skips_relocation_when_within_capacity_or_empty_heap() {
        let b0 = bounds(0x1000_0000, 1024, 2048);
        let b1 = bounds(0x2000_0000, 1024, 2048);

        assert!(!needs_heap_relocation(0, b0, b1, 4096));
        assert!(!needs_heap_relocation(16, b0, b1, 1024));
        assert!(!needs_heap_relocation(16, b0, b1, 2048));
        assert!(needs_heap_relocation(16, b0, b1, 2049));
        assert!(needs_heap_relocation(16, b0, b1, 1023));
    }

    #[test]
    fn growth_relocates_both_directional_buffers_and_preserves_foreign_pointers() {
        let old0 = bounds(0x1000_0000, 4, 4);
        let old1 = bounds(0x2000_0000, 4, 4);
        let foreign = 0x3000_0040;
        let mut heap = [
            old0.begin + 16,     // Dir0(1)
            old1.begin + 2 * 16, // Dir1(2)
            foreign,             // Foreign
            old0.begin + 3 * 16, // Dir0(3)
        ];

        assert!(needs_heap_relocation(heap.len(), old0, old1, 8));
        let origins = snapshot_heap_origins(&heap, old0, old1);
        assert_eq!(
            origins,
            vec![
                HeapEntryOrigin::Dir0(1),
                HeapEntryOrigin::Dir1(2),
                HeapEntryOrigin::Foreign(foreign),
                HeapEntryOrigin::Dir0(3),
            ]
        );

        let new0_begin = 0x4000_0000;
        let new1_begin = 0x5000_0000;
        let (kept, truncated) =
            remap_heap_pointers(&origins, new0_begin, 8, new1_begin, 8, &mut heap);
        assert_eq!(kept, 4);
        assert!(!truncated);
        assert_eq!(
            heap,
            [
                new0_begin + 16,
                new1_begin + 2 * 16,
                foreign,
                new0_begin + 3 * 16,
            ]
        );
    }

    #[test]
    fn shrink_drops_out_of_range_entries_and_restores_min_heap_invariant_and_indices() {
        let old0 = bounds(0x1000_0000, 5, 8);
        let old1 = bounds(0x2000_0000, 5, 8);
        let mut nodes0 = vec![
            node(50.0, 1),
            node(10.0, 2),
            node(30.0, -1),
            node(5.0, 0),
            node(1.0, 3),
        ];
        let mut nodes1 = vec![
            node(40.0, 4),
            node(20.0, 5),
            node(15.0, -1),
            node(2.0, -1),
            node(7.0, -1),
        ];
        let mut heap = vec![
            old0.begin + 3 * 16, // Dir0(3), prio=5.0 -> dropped on shrink to 3
            old0.begin,          // Dir0(0), prio=50.0 -> kept
            old0.begin + 16,     // Dir0(1), prio=10.0 -> kept
            old0.begin + 4 * 16, // Dir0(4), prio=1.0 -> dropped on shrink to 3
            old1.begin,          // Dir1(0), prio=40.0 -> kept
            old1.begin + 16,     // Dir1(1), prio=20.0 -> kept
        ];

        let origins = snapshot_heap_origins(&heap, old0, old1);
        nodes0.truncate(3);
        nodes1.truncate(3);

        let new0_begin = 0x6000_0000;
        let new1_begin = 0x7000_0000;
        let (kept, truncated) = remap_heap_pointers(
            &origins,
            new0_begin,
            nodes0.len(),
            new1_begin,
            nodes1.len(),
            &mut heap,
        );
        assert_eq!(kept, 4);
        assert!(truncated);
        heap.truncate(kept);

        struct TestHeap<'a> {
            heap: &'a mut [usize],
            nodes0: &'a mut [PathNode],
            nodes1: &'a mut [PathNode],
            new0_begin: usize,
            new1_begin: usize,
        }

        impl TestHeap<'_> {
            fn decode(&self, ptr: usize) -> (usize, usize) {
                if ptr >= self.new0_begin && ptr < self.new0_begin + self.nodes0.len() * 16 {
                    (0, (ptr - self.new0_begin) / 16)
                } else {
                    (1, (ptr - self.new1_begin) / 16)
                }
            }
        }

        impl MinHeapView for TestHeap<'_> {
            fn len(&self) -> usize {
                self.heap.len()
            }

            fn priority(&self, slot: usize) -> f32 {
                let (dir, idx) = self.decode(self.heap[slot]);
                if dir == 0 {
                    self.nodes0[idx].priority
                } else {
                    self.nodes1[idx].priority
                }
            }

            fn swap(&mut self, a: usize, b: usize) {
                self.heap.swap(a, b);
                self.set_index(a, a as i32);
                self.set_index(b, b as i32);
            }

            fn set_index(&mut self, slot: usize, heap_idx: i32) {
                let (dir, idx) = self.decode(self.heap[slot]);
                if dir == 0 {
                    self.nodes0[idx].heap_idx = heap_idx;
                } else {
                    self.nodes1[idx].heap_idx = heap_idx;
                }
            }
        }

        let mut test_heap = TestHeap {
            heap: &mut heap,
            nodes0: &mut nodes0,
            nodes1: &mut nodes1,
            new0_begin,
            new1_begin,
        };
        rebuild_min_heap_indices(&mut test_heap);

        assert_eq!(heap.len(), 4);
        for parent in 0..heap.len() {
            let p_prio = {
                let view = TestHeap {
                    heap: &mut heap,
                    nodes0: &mut nodes0,
                    nodes1: &mut nodes1,
                    new0_begin,
                    new1_begin,
                };
                let (dir, idx) = view.decode(view.heap[parent]);
                let stored_idx = if dir == 0 {
                    view.nodes0[idx].heap_idx
                } else {
                    view.nodes1[idx].heap_idx
                };
                assert_eq!(stored_idx, parent as i32);
                view.priority(parent)
            };

            for child in [parent * 2 + 1, parent * 2 + 2] {
                if child < heap.len() {
                    let view = TestHeap {
                        heap: &mut heap,
                        nodes0: &mut nodes0,
                        nodes1: &mut nodes1,
                        new0_begin,
                        new1_begin,
                    };
                    let c_prio = view.priority(child);
                    assert!(p_prio <= c_prio, "heap invariant violated: {p_prio} > {c_prio}");
                }
            }
        }
    }

    #[test]
    fn crossing_2048_edge_boundary_remaps_edge_2050_cleanly() {
        let old0 = bounds(0x1000_0000, 2048, 2048);
        let old1 = bounds(0x2000_0000, 2048, 2048);
        let mut heap = [
            old0.begin,              // Dir0(0)
            old0.begin + 2047 * 16,  // Dir0(2047)
            old1.begin + 1024 * 16,  // Dir1(1024)
            old1.begin + 2047 * 16,  // Dir1(2047)
        ];

        assert!(needs_heap_relocation(heap.len(), old0, old1, 2051));
        let origins = snapshot_heap_origins(&heap, old0, old1);

        let new0_begin = 0x3000_0000;
        let new1_begin = 0x4000_0000;
        let (kept, truncated) =
            remap_heap_pointers(&origins, new0_begin, 2051, new1_begin, 2051, &mut heap);
        assert_eq!(kept, 4);
        assert!(!truncated);
        assert_eq!(
            heap,
            [
                new0_begin,
                new0_begin + 2047 * 16,
                new1_begin + 1024 * 16,
                new1_begin + 2047 * 16,
            ]
        );
    }
}
