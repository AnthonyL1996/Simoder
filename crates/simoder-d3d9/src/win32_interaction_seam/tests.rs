#![forbid(unsafe_code)]

//! Unit tests for the v1 native interaction seam's pure gates, geometry and resolution.
//!
//! No live game is required or claimed: these tests exercise the build/signature catalogue against
//! a synthetic loaded module, the viewport and drag math, the opt-in allowlist and the fail-closed
//! operation set. Live qualification is a separate, explicit Product Owner step.

use std::num::NonZeroU32;

use simoder_core::LoadedModuleView;

use super::catalogue::{self, InteractionNativeTarget, RETAIL_BUILD_SHA256, ResolvedNativeTargets};
use super::geometry::{MAX_DRAG_SAMPLES, ViewportRect, intermediate_samples, position_matches};
use super::gesture;
use super::qualified_operations;
use crate::game_operations::interaction::{
    InteractionOperation, InteractionRefusal, InteractionRequest, MISSING_INTERACTION_SEAM_DETAIL,
    WorldPoint, WorldRoadDrawType, WorldZoneType, installed_interaction_seam,
};

const IMAGE_BASE: u32 = 0x0040_0000;
const TEXT_RVA: u32 = 0x0000_1000;
const OTHER_BUILD: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Build a synthetic loaded text image containing every verified target prefix at its RVA.
fn target_text() -> Vec<u8> {
    let max_rva = InteractionNativeTarget::ALL
        .iter()
        .map(|target| target.retail_spec().0)
        .max()
        .expect("target catalogue is non-empty");
    let mut text = vec![0xCCu8; usize::try_from(max_rva - TEXT_RVA).expect("rva fits") + 16];
    for target in InteractionNativeTarget::ALL {
        let (rva, prefix) = target.retail_spec();
        let offset = usize::try_from(rva - TEXT_RVA).expect("target rva fits");
        text[offset..offset + prefix.len()].copy_from_slice(prefix);
    }
    text
}

/// Borrow a synthetic loaded module view.
fn view(text: &[u8]) -> LoadedModuleView<'_> {
    LoadedModuleView {
        image_base: IMAGE_BASE,
        text_rva: TEXT_RVA,
        text,
        rdata_rva: 0,
        rdata: &[],
    }
}

#[test]
fn retail_build_constant_matches_the_host_build_pin() {
    assert_eq!(
        RETAIL_BUILD_SHA256,
        crate::config::SUPPORTED_GAME_FILE_SHA256
    );
}

#[test]
fn runtime_layout_constants_pin_the_verified_ten_thirty_six_layout() {
    assert_eq!(catalogue::VIEW_MANAGER_GLOBAL_RVA, 0x00A4_FF48);
    assert_eq!(catalogue::INPUT_MANAGER_GLOBAL_RVA, 0x00BE_13C0);
    assert_eq!(catalogue::SCUPDATE_GLOBAL_RVA, 0x00BE_13BC);
    assert_eq!(catalogue::PHYSICS_WORLD_GLOBAL_RVA, 0x00BD_91F8);
    assert_eq!(catalogue::VIEW_MANAGER_VTABLE_RVA, 0x0090_2338);
    assert_eq!(catalogue::APP_MODE_VTABLE_RVA, 0x0092_1E04);
    assert_eq!(catalogue::INPUT_MANAGER_VTABLE_RVA, 0x0092_D3DC);
    assert_eq!(catalogue::SCUPDATE_VTABLE_RVA, 0x0092_78B4);
    assert_eq!(catalogue::PHYSICS_WORLD_VTABLE_RVA, 0x0092_2D14);
    assert_eq!(catalogue::SIMCITY_APP_MODE_HASH, 0x0797_444B);
    assert_eq!(
        catalogue::InteractionNativeTarget::AppModeDown
            .retail_spec()
            .0,
        0x0023_2540
    );
    assert_eq!(
        catalogue::InteractionNativeTarget::AppModeUp
            .retail_spec()
            .0,
        0x0023_2600
    );
    assert_eq!(
        catalogue::InteractionNativeTarget::AppModeMovePick
            .retail_spec()
            .0,
        0x0023_2840
    );
}

#[test]
fn catalogue_has_unique_nonempty_targets_and_only_click_drag_operations() {
    let mut seen = std::collections::BTreeSet::new();
    for target in InteractionNativeTarget::ALL {
        let (rva, prefix) = target.retail_spec();
        assert!(seen.insert(rva), "duplicate target RVA 0x{rva:08X}");
        assert!(!prefix.is_empty(), "{target:?} has an empty prefix");
        assert!(prefix.len() >= 4, "{target:?} prefix is unexpectedly short");
        assert!(
            prefix.len() <= 16,
            "{target:?} prefix exceeds the verified window"
        );
    }
    assert_eq!(seen.len(), 8);
    let operations = qualified_operations(true, true);
    assert_eq!(
        operations,
        &[InteractionOperation::Click, InteractionOperation::Drag]
    );
    for operation in [
        InteractionOperation::BuildRoad,
        InteractionOperation::AssignZone,
        InteractionOperation::PlaceBuilding,
    ] {
        assert!(!operations.contains(&operation));
    }
}

#[test]
fn every_target_resolves_only_with_the_exact_retail_prefix() {
    let text = target_text();
    let resolved = ResolvedNativeTargets::resolve(&view(&text), RETAIL_BUILD_SHA256)
        .expect("all verified prefixes must resolve");
    assert_eq!(resolved.image_base(), IMAGE_BASE);
    assert_eq!(resolved.text_start(), IMAGE_BASE + TEXT_RVA);
    assert_eq!(
        resolved.text_end(),
        IMAGE_BASE + TEXT_RVA + text.len() as u32
    );
    for target in InteractionNativeTarget::ALL {
        let (rva, _prefix) = target.retail_spec();
        assert_eq!(resolved.va(target), Some(IMAGE_BASE + rva), "{target:?}");
    }

    for target in InteractionNativeTarget::ALL {
        let (rva, prefix) = target.retail_spec();
        let offset = usize::try_from(rva - TEXT_RVA).expect("target rva fits");
        let mut corrupted = text.clone();
        corrupted[offset] ^= 0xFF;
        assert!(
            ResolvedNativeTargets::resolve(&view(&corrupted), RETAIL_BUILD_SHA256).is_err(),
            "corrupting the first prefix byte of {target:?} must fail closed"
        );
        let mut corrupted_tail = text.clone();
        corrupted_tail[offset + prefix.len() - 1] ^= 0xFF;
        assert!(
            ResolvedNativeTargets::resolve(&view(&corrupted_tail), RETAIL_BUILD_SHA256).is_err(),
            "corrupting the last prefix byte of {target:?} must fail closed"
        );
    }
}

#[test]
fn non_retail_builds_and_truncated_text_fail_closed() {
    let text = target_text();
    assert!(ResolvedNativeTargets::resolve(&view(&text), OTHER_BUILD).is_err());

    let truncated = &text[..text.len() - 1];
    assert!(ResolvedNativeTargets::resolve(&view(truncated), RETAIL_BUILD_SHA256).is_err());

    let mut no_prefix = text.clone();
    let (rva, prefix) = InteractionNativeTarget::AppModeDown.retail_spec();
    let offset = usize::try_from(rva - TEXT_RVA).expect("target rva fits");
    no_prefix[offset..offset + prefix.len()].fill(0);
    assert!(ResolvedNativeTargets::resolve(&view(&no_prefix), RETAIL_BUILD_SHA256).is_err());
}

#[test]
fn every_gate_is_required_to_advertise_the_probe() {
    assert!(qualified_operations(false, true).is_empty());
    assert!(qualified_operations(true, false).is_empty());
    assert!(qualified_operations(false, false).is_empty());
}

#[test]
fn test_build_keeps_the_native_probe_uninstalled() {
    // The production seam is cfg(all(windows, target_arch = "x86", not(test))); a test build must
    // always report the fail-closed default, even if the probe environment variable is present.
    assert!(installed_interaction_seam().operations().is_empty());
}

#[test]
fn viewport_maps_normalized_points_and_rejects_invalid_geometry() {
    let viewport = ViewportRect::new(100, 50, 800, 600).expect("valid viewport");
    assert_eq!(viewport.normalized_to_pixels(0.0, 0.0), Some((100.0, 50.0)));
    assert_eq!(
        viewport.normalized_to_pixels(0.5, 0.25),
        Some((500.0, 200.0))
    );
    assert_eq!(
        viewport.normalized_to_pixels(1.0, 1.0),
        Some((900.0, 650.0))
    );
    assert_eq!(viewport.normalized_to_pixels(f64::NAN, 0.0), None);
    assert_eq!(viewport.normalized_to_pixels(0.0, f64::INFINITY), None);
    assert_eq!(viewport.normalized_to_pixels(-0.01, 0.0), None);
    assert_eq!(viewport.normalized_to_pixels(0.0, 1.01), None);

    assert!(ViewportRect::new(0, 0, 0, 600).is_none());
    assert!(ViewportRect::new(0, 0, 800, 0).is_none());
    assert!(ViewportRect::new(0, 0, 8193, 1).is_none());
    assert!(ViewportRect::new(8000, 0, 200, 1).is_none());
}

#[test]
fn drag_samples_stay_between_endpoints_and_are_bounded() {
    assert_eq!(MAX_DRAG_SAMPLES, 64);
    assert_eq!(
        intermediate_samples((0.0, 0.0), (1.0, 1.0), 0).map(|s| s.len()),
        Some(0)
    );
    let two = intermediate_samples((0.0, 0.0), (1.0, 1.0), 2).expect("two samples");
    assert_eq!(two.len(), 2);
    assert!((two[0].0 - 1.0 / 3.0).abs() < 1e-12);
    assert!((two[1].0 - 2.0 / 3.0).abs() < 1e-12);
    let maximum =
        intermediate_samples((0.2, 0.3), (0.8, 0.7), MAX_DRAG_SAMPLES).expect("maximum samples");
    assert_eq!(maximum.len(), usize::from(MAX_DRAG_SAMPLES));
    assert!(intermediate_samples((0.0, 0.0), (1.0, 1.0), MAX_DRAG_SAMPLES + 1).is_none());
}

#[test]
fn recorded_positions_compare_with_bounded_tolerance() {
    assert!(position_matches(123.456, 123.456));
    assert!(position_matches(123.456, 123.49));
    assert!(!position_matches(123.456, 123.6));
    assert!(!position_matches(f32::NAN, 1.0));
    assert!(!position_matches(1.0, f32::NAN));
}

#[test]
fn gesture_plan_accepts_click_and_drag_and_refuses_world_requests() {
    let click = InteractionRequest::Click {
        capture_id: 7,
        x: 0.25,
        y: 0.75,
    };
    let plan = gesture::plan(&click).expect("click plan");
    assert!(!plan.is_drag);
    assert_eq!(plan.start, plan.end);
    assert_eq!(plan.start, (0.25, 0.75));
    assert_eq!(plan.steps, 0);
    assert!(plan.samples.is_empty());

    let drag = InteractionRequest::Drag {
        capture_id: 7,
        start_x: 0.1,
        start_y: 0.2,
        end_x: 0.9,
        end_y: 0.8,
        steps: 4,
    };
    let plan = gesture::plan(&drag).expect("drag plan");
    assert!(plan.is_drag);
    assert_eq!(plan.start, (0.1, 0.2));
    assert_eq!(plan.end, (0.9, 0.8));
    assert_eq!(plan.steps, 4);
    assert_eq!(plan.samples.len(), 4);
    for (x, y) in &plan.samples {
        assert!(
            (0.1..=0.9).contains(x),
            "sample x {x} outside the drag span"
        );
        assert!(
            (0.2..=0.8).contains(y),
            "sample y {y} outside the drag span"
        );
    }

    let oversized = InteractionRequest::Drag {
        capture_id: 7,
        start_x: 0.1,
        start_y: 0.2,
        end_x: 0.9,
        end_y: 0.8,
        steps: MAX_DRAG_SAMPLES + 1,
    };
    assert_eq!(
        gesture::plan(&oversized),
        Err(InteractionRefusal::Denied(
            "The v1 interaction seam applies at most 64 drag samples"
        ))
    );

    let world = InteractionRequest::BuildRoad {
        tool_id: None,
        draw_type: WorldRoadDrawType::Straight,
        start: WorldPoint { x: 1.0, y: 2.0 },
        end: WorldPoint { x: 3.0, y: 4.0 },
        steps: 2,
    };
    assert_eq!(
        gesture::plan(&world),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );

    let zone = InteractionRequest::AssignZone {
        zone_type: WorldZoneType::Residential,
        tool_id: None,
        start: WorldPoint { x: 1.0, y: 2.0 },
        end: WorldPoint { x: 3.0, y: 4.0 },
        steps: 2,
    };
    assert_eq!(
        gesture::plan(&zone),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );

    let building = InteractionRequest::PlaceBuilding {
        tool_id: NonZeroU32::MIN,
        position: WorldPoint { x: 1.0, y: 2.0 },
        rotate_steps: None,
    };
    assert_eq!(
        gesture::plan(&building),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );
}
