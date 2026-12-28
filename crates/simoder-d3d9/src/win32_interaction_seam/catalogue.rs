#![forbid(unsafe_code)]

//! Build-pinned native targets for the v1 click/drag interaction seam.
//!
//! Every target is a verified `SimCity.exe 10.3.6.0` procedure entry used by the seam. Resolution
//! reuses the shared hook build-policy layer ([`crate::hooks::spec`]): a pinned retail profile
//! verifies each exact 16-byte RVA prefix against a live snapshot of the loaded `.text` section,
//! and any mismatch, absent target or non-retail build fails closed before a native call is made.
//! This module installs no hook and writes no game memory.

use std::collections::BTreeMap;

use simoder_core::{LoadedModuleView, ResolutionMethod};
use simoder_scripting::RETAIL_SIMCITY_EXE_SHA256;

use crate::hooks::spec::{InstallKind, TargetProfile, TargetSpec, resolve_target};

/// Expected retail `SimCity.exe 10.3.6.0` full-file SHA-256.
///
/// Kept identical to [`crate::config::SUPPORTED_GAME_FILE_SHA256`] by a unit test; the runtime
/// build gate is the loader-published verified-build assessment, not this constant alone.
pub(crate) const RETAIL_BUILD_SHA256: &str = RETAIL_SIMCITY_EXE_SHA256;

/// RVA of the app-mode/view manager global pointer (`[0x00E4_FF48]`).
pub(crate) const VIEW_MANAGER_GLOBAL_RVA: u32 = 0x00A4_FF48;
/// RVA of the `cGameInputManager` global pointer (`[0x00FE_13C0]`).
pub(crate) const INPUT_MANAGER_GLOBAL_RVA: u32 = 0x00BE_13C0;
/// RVA of the active `SCUpdateAppMode` global pointer (`[0x00FE_13BC]`).
pub(crate) const SCUPDATE_GLOBAL_RVA: u32 = 0x00BE_13BC;
/// RVA of the `cPhysicsWorld` global pointer (`[0x00FD_91F8]`).
pub(crate) const PHYSICS_WORLD_GLOBAL_RVA: u32 = 0x00BD_91F8;

/// RVA of the app-mode/view manager vtable (`0x00D0_2338`).
pub(crate) const VIEW_MANAGER_VTABLE_RVA: u32 = 0x0090_2338;
/// RVA of the `cGameAppMode` main vtable (`0x00D2_1E04`).
pub(crate) const APP_MODE_VTABLE_RVA: u32 = 0x0092_1E04;
/// RVA of the `cGameInputManager` vtable (`0x00D2_D3DC`).
pub(crate) const INPUT_MANAGER_VTABLE_RVA: u32 = 0x0092_D3DC;
/// RVA of the active `SCUpdateAppMode` vtable (`0x00D2_78B4`).
pub(crate) const SCUPDATE_VTABLE_RVA: u32 = 0x0092_78B4;
/// RVA of the `cPhysicsWorld` vtable (`0x00D2_2D14`).
pub(crate) const PHYSICS_WORLD_VTABLE_RVA: u32 = 0x0092_2D14;

/// Hash under which the app-mode manager registers the `SimCity` (`cGameAppMode`) mode.
pub(crate) const SIMCITY_APP_MODE_HASH: u32 = 0x0797_444B;

/// One build-pinned native entry point used or verified by the interaction seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum InteractionNativeTarget {
    /// `cGameAppMode` vtable slot +0x0C: mouse down handler (`0x0063_2540`).
    AppModeDown,
    /// `cGameAppMode` vtable slot +0x10: mouse up handler (`0x0063_2600`).
    AppModeUp,
    /// `cGameAppMode` vtable slot +0x14: mouse move handler (`0x0063_2840`, `ret 0x0C`).
    AppModeMovePick,
    /// `cGameInputManager` vtable slot +0x28: mouse down state enqueuer (`0x008A_5AC0`).
    InputOnMouseDown,
    /// `cGameInputManager` vtable slot +0x2C: mouse up state enqueuer (`0x008A_5B70`).
    InputOnMouseUp,
    /// View-manager camera accessor at vtable slot +0x74 (`0x0079_E390`).
    ViewCamera,
    /// Camera screen-to-ray helper called by the move/pick handler (`0x0043_8230`).
    ScreenToRay,
    /// Physics ray-pick called through the physics vtable +0x1C (`0x0064_DF40`).
    PhysicsPick,
}

impl InteractionNativeTarget {
    /// Every target, in resolution order.
    pub(crate) const ALL: [Self; 8] = [
        Self::AppModeDown,
        Self::AppModeUp,
        Self::AppModeMovePick,
        Self::InputOnMouseDown,
        Self::InputOnMouseUp,
        Self::ViewCamera,
        Self::ScreenToRay,
        Self::PhysicsPick,
    ];

    /// Expected retail `(rva, instruction-prefix)` pair for this target.
    ///
    /// Prefixes are the exact entry bytes verified against the retained runtime images of the
    /// installed `10.3.6.0` executable; they are not a signature match heuristic.
    pub(crate) const fn retail_spec(self) -> (u32, &'static [u8]) {
        match self {
            Self::AppModeDown => (
                0x0023_2540,
                &[
                    0x56, 0x8B, 0xF1, 0x8B, 0x06, 0x8B, 0x50, 0x64, 0xFF, 0xD2, 0x8B, 0x10, 0x8B,
                    0xC8, 0x8B, 0x42,
                ],
            ),
            Self::AppModeUp => (
                0x0023_2600,
                &[
                    0x83, 0xEC, 0x08, 0x56, 0x8B, 0xF1, 0x8B, 0x8E, 0x0C, 0x02, 0x00, 0x00, 0x57,
                    0x33, 0xFF, 0x3B,
                ],
            ),
            Self::AppModeMovePick => (
                0x0023_2840,
                &[
                    0x8B, 0x89, 0x0C, 0x02, 0x00, 0x00, 0x85, 0xC9, 0x74, 0x10, 0x8B, 0x01, 0x8B,
                    0x50, 0x48, 0xFF,
                ],
            ),
            Self::InputOnMouseDown => (
                0x004A_5AC0,
                &[
                    0x83, 0xEC, 0x28, 0x66, 0x8B, 0x44, 0x24, 0x38, 0x53, 0x55, 0x8B, 0x6C, 0x24,
                    0x34, 0x56, 0x57,
                ],
            ),
            Self::InputOnMouseUp => (
                0x004A_5B70,
                &[
                    0x83, 0xEC, 0x20, 0x66, 0x8B, 0x44, 0x24, 0x30, 0x56, 0x57, 0x8B, 0x7C, 0x24,
                    0x2C, 0x66, 0x89,
                ],
            ),
            Self::ViewCamera => (0x0039_E390, &[0x8B, 0x41, 0x4C, 0xC3]),
            Self::ScreenToRay => (
                0x0003_8230,
                &[
                    0x83, 0xEC, 0x10, 0x8B, 0x81, 0xA4, 0x02, 0x00, 0x00, 0x0F, 0xB7, 0x50, 0x78,
                    0xF3, 0x0F, 0x10,
                ],
            ),
            Self::PhysicsPick => (
                0x0024_DF40,
                &[
                    0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0, 0x6A, 0xFF, 0x68, 0x72, 0x92, 0xC4, 0x00,
                    0x64, 0xA1, 0x00,
                ],
            ),
        }
    }

    /// Build-pinned target specification evaluated by [`crate::hooks::spec::resolve_target`].
    ///
    /// The declared kind records that each target is a procedure entry; this seam only resolves
    /// and calls the entries and never installs a detour.
    pub(crate) fn target_spec(self) -> TargetSpec {
        let (rva, prefix) = self.retail_spec();
        TargetSpec::new(
            InstallKind::EntryDetour,
            vec![TargetProfile::pinned_hint(rva, prefix)],
        )
    }
}

/// Fail-closed resolved native targets for the installed retail build.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedNativeTargets {
    /// Runtime image base of `SimCity.exe` used to form every resolved VA.
    image_base: u32,
    /// First address of the loaded `.text` section.
    text_start: u32,
    /// One-past-last address of the loaded `.text` section.
    text_end: u32,
    /// Verified entry virtual address for each catalogued target.
    targets: BTreeMap<InteractionNativeTarget, u32>,
}

impl ResolvedNativeTargets {
    /// Resolve every catalogued target against a loaded module snapshot and build identity.
    ///
    /// Fails closed on a non-retail file digest, a truncated or mismatched `.text` prefix, an
    /// unexpected resolution method, a shifted resolution, or an address outside `.text`. No
    /// target is partially used on failure: the whole batch is rejected.
    pub(crate) fn resolve(view: &LoadedModuleView<'_>, build_sha256: &str) -> Result<Self, String> {
        if !build_sha256.eq_ignore_ascii_case(RETAIL_BUILD_SHA256) {
            return Err(format!(
                "interaction seam requires verified SimCity.exe {RETAIL_BUILD_SHA256}, found '{build_sha256}'"
            ));
        }
        let text_start = view
            .image_base
            .checked_add(view.text_rva)
            .ok_or_else(|| "interaction seam .text start overflows".to_owned())?;
        let text_len = u32::try_from(view.text.len())
            .map_err(|_| "interaction seam .text length exceeds 32-bit range".to_owned())?;
        let text_end = text_start
            .checked_add(text_len)
            .ok_or_else(|| "interaction seam .text end overflows".to_owned())?;
        let mut targets = BTreeMap::new();
        for target in InteractionNativeTarget::ALL {
            let (rva, prefix) = target.retail_spec();
            let expected_va = view.image_base.checked_add(rva).ok_or_else(|| {
                format!("interaction target {target:?} RVA 0x{rva:08X} overflows")
            })?;
            let resolved = resolve_target(view, build_sha256, &target.target_spec()).map_err(
                |error| {
                    format!(
                        "interaction target {target:?} RVA 0x{rva:08X} failed prefix verification ({error})"
                    )
                },
            )?;
            let va = resolved.location.as_address().ok_or_else(|| {
                format!("interaction target {target:?} resolved to a slot instead of an address")
            })?;
            if resolved.shifted
                || resolved.method != ResolutionMethod::VerifiedHint
                || va != expected_va
                || va < text_start
                || va >= text_end
                || prefix.is_empty()
            {
                return Err(format!(
                    "interaction target {target:?} resolved outside its verified .text entry"
                ));
            }
            targets.insert(target, va);
        }
        Ok(Self {
            image_base: view.image_base,
            text_start,
            text_end,
            targets,
        })
    }

    /// Runtime image base of the verified game module.
    pub(crate) fn image_base(&self) -> u32 {
        self.image_base
    }

    /// First address of the loaded `.text` section.
    pub(crate) fn text_start(&self) -> u32 {
        self.text_start
    }

    /// One-past-last address of the loaded `.text` section.
    pub(crate) fn text_end(&self) -> u32 {
        self.text_end
    }

    /// Verified runtime address of `target`, when the batch resolved it.
    pub(crate) fn va(&self, target: InteractionNativeTarget) -> Option<u32> {
        self.targets.get(&target).copied()
    }
}
