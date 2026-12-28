//! Unit tests for the interaction wire contract, readiness catalogue and seam dispatch routing.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::automation_scope::Scope;

use super::interaction::{
    INTERACTION_OPERATIONS, InteractionContext, InteractionOperation, InteractionRefusal,
    InteractionSeam, MISSING_INTERACTION_SEAM, MISSING_INTERACTION_SEAM_DETAIL, NoInteractionSeam,
    STALE_CAPTURE_REASON, WorldPoint, installed_interaction_seam, route_interaction,
};
use super::{
    PacketRefusal, ROUTER, SandboxTarget, ScopedOperation, dispatch_with_seam, limits,
    operation_readiness,
};

/// Test-qualified interaction seam. It proves dispatch routing and postcondition reporting without
/// claiming a real native game seam.
struct TestSeam {
    qualified: &'static [InteractionOperation],
    seen: Mutex<Vec<super::interaction::AdmittedInteraction>>,
    receipt: Value,
    failure: Option<InteractionRefusal>,
}

impl TestSeam {
    fn qualified(operations: &'static [InteractionOperation]) -> Self {
        Self {
            qualified: operations,
            seen: Mutex::new(Vec::new()),
            receipt: json!({"queued": true, "settled": true}),
            failure: None,
        }
    }

    fn with_receipt(operations: &'static [InteractionOperation], receipt: Value) -> Self {
        Self {
            receipt,
            ..Self::qualified(operations)
        }
    }

    fn failing(operations: &'static [InteractionOperation], failure: InteractionRefusal) -> Self {
        Self {
            failure: Some(failure),
            ..Self::qualified(operations)
        }
    }

    fn seen(&self) -> Vec<super::interaction::AdmittedInteraction> {
        self.seen.lock().expect("test seam lock").clone()
    }
}

impl InteractionSeam for TestSeam {
    fn operations(&self) -> &'static [InteractionOperation] {
        self.qualified
    }

    fn apply(
        &self,
        admitted: &super::interaction::AdmittedInteraction,
        _context: &InteractionContext<'_>,
    ) -> Result<Value, InteractionRefusal> {
        self.seen
            .lock()
            .expect("test seam lock")
            .push(admitted.clone());
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        Ok(self.receipt.clone())
    }
}

/// Scripted router replies: each expected `(op, result)` is consumed in order and asserted.
fn scripted_router(
    replies: Vec<(&'static str, Value)>,
) -> impl Fn(&str, &str) -> Result<String, String> {
    let replies = Mutex::new(VecDeque::from(replies));
    move |script: &str, request: &str| {
        assert_eq!(
            script, ROUTER,
            "postcondition reads use the embedded router"
        );
        let packet: Value = serde_json::from_str(request).expect("router request JSON");
        let (expected_op, result) = replies
            .lock()
            .expect("scripted router lock")
            .pop_front()
            .unwrap_or_else(|| panic!("unexpected postcondition read: {packet}"));
        assert_eq!(packet["op"], expected_op, "postcondition read order");
        Ok(json!({"ok": true, "result": result}).to_string())
    }
}

fn sandbox() -> SandboxTarget {
    SandboxTarget::new(
        NonZeroU32::new(6).unwrap(),
        NonZeroU32::new(34).unwrap(),
        NonZeroU32::new(1026).unwrap(),
    )
}

fn active_city_observe(target: SandboxTarget) -> Value {
    json!({
        "phase": "city",
        "loadingFinalized": true,
        "nativeMode": "singlePlayer",
        "offlineMode": true,
        "regionId": target.region_id().to_string(),
        "cityId": target.city_id().to_string(),
        "cityUid": target.city_uid().to_string(),
    })
}

fn active_sandbox_region(target: SandboxTarget) -> Value {
    json!({
        "id": target.region_id().to_string(),
        "sandbox": true,
        "boxes": [{
            "id": target.city_id().to_string(),
            "uid": target.city_uid().to_string(),
            "isClaimed": true,
        }],
    })
}

fn with_sandbox_preconditions(
    target: SandboxTarget,
    tail: Vec<(&'static str, Value)>,
) -> Vec<(&'static str, Value)> {
    let mut replies = vec![
        ("observe", active_city_observe(target)),
        ("region-details", active_sandbox_region(target)),
    ];
    replies.extend(tail);
    replies
}

fn decode(request: &str) -> ScopedOperation {
    serde_json::from_str(request).unwrap_or_else(|error| panic!("{request}: {error}"))
}

/// A capture-bound click decodes strictly and admission requires a fresh receipt and normalized
/// coordinates.
#[test]
fn click_and_drag_require_canonical_capture_and_normalized_coordinates() {
    let click = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#);
    assert!(click.is_interaction());
    assert!(click.requires_sandbox());
    let admitted = click
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("fresh capture is admitted");
    assert!(matches!(
        admitted.request,
        super::interaction::InteractionRequest::Click { capture_id: 4, x, y }
        if (x - 0.5).abs() < f64::EPSILON && (y - 0.25).abs() < f64::EPSILON
    ));

    assert_eq!(
        click.interaction_request(None, |_| true),
        Err(PacketRefusal::Denied(
            "No automation Sandbox is configured in Simoder"
        ))
    );
    assert_eq!(
        click.interaction_request(Some(Scope::Exact(sandbox())), |_| false),
        Err(PacketRefusal::Denied(STALE_CAPTURE_REASON))
    );

    let drag = decode(
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":0.8,"endY":0.9,"steps":16}"#,
    );
    let admitted = drag
        .interaction_request(Some(Scope::Exact(sandbox())), |id| id == 4)
        .expect("fresh capture is admitted");
    assert!(matches!(
        admitted.request,
        super::interaction::InteractionRequest::Drag {
            capture_id: 4,
            steps: 16,
            ..
        }
    ));
    assert_eq!(
        drag.interaction_request(Some(Scope::Exact(sandbox())), |_| false),
        Err(PacketRefusal::Denied(STALE_CAPTURE_REASON))
    );

    // Missing, non-canonical or zero capture identities never decode, and steps are bounded at
    // decode so an oversized gesture cannot become unbounded owning-thread work.
    for invalid in [
        r#"{"op":"click","x":0.5,"y":0.25}"#,
        r#"{"op":"click","captureId":"0000000000000000","x":0.5,"y":0.25}"#,
        r#"{"op":"click","captureId":"4","x":0.5,"y":0.25}"#,
        r#"{"op":"click","captureId":"00000000000000AB","x":0.5,"y":0.25}"#,
        r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25,"extra":1}"#,
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":0.8,"endY":0.9}"#,
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":0.8,"endY":0.9,"steps":0}"#,
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":0.8,"endY":0.9,"steps":257}"#,
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":0.8,"endY":0.9,"steps":65535}"#,
    ] {
        assert!(
            serde_json::from_str::<ScopedOperation>(invalid).is_err(),
            "{invalid} must not decode"
        );
    }

    // Normalized bounds are checked during admission, not during decoding.
    for invalid in [
        r#"{"op":"click","captureId":"0000000000000004","x":1.5,"y":0.25}"#,
        r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":-0.01}"#,
        r#"{"op":"drag","captureId":"0000000000000004","startX":0.1,"startY":0.2,"endX":1.2,"endY":0.9,"steps":4}"#,
    ] {
        let operation = decode(invalid);
        assert_eq!(
            operation.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
            Err(PacketRefusal::Denied(
                "Gesture coordinates must be normalized into 0..=1"
            )),
            "{invalid} must be refused"
        );
    }
}

/// World requests decode strictly and admission rejects non-finite points, bad steps, rotation out
/// of range, unknown fields and zero tool identities.
#[test]
fn world_requests_validate_points_steps_and_rotation() {
    let road = decode(
        r#"{"op":"build-road","toolId":7,"drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    );
    assert!(road.is_interaction() && road.requires_sandbox());
    let admitted = road
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("finite road request is admitted");
    assert!(matches!(
        admitted.request,
        super::interaction::InteractionRequest::BuildRoad { steps: 8, .. }
    ));
    assert_eq!(
        road.interaction_request(None, |_| true),
        Err(PacketRefusal::Denied(
            "No automation Sandbox is configured in Simoder"
        ))
    );

    let zone = decode(
        r#"{"op":"assign-zone","zoneType":"residential","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":10}"#,
    );
    assert!(matches!(
        zone.interaction_request(Some(Scope::Exact(sandbox())), |_| true)
            .expect("zone request is admitted")
            .request,
        super::interaction::InteractionRequest::AssignZone {
            steps: 10,
            tool_id: None,
            ..
        }
    ));

    let placement =
        decode(r#"{"op":"place-building","toolId":9,"position":{"x":10,"y":20},"rotateSteps":2}"#);
    assert!(matches!(
        placement
            .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
            .expect("placement is admitted")
            .request,
        super::interaction::InteractionRequest::PlaceBuilding {
            rotate_steps: Some(2),
            ..
        }
    ));

    // Rotation bounds are inclusive (-16..=16) and refused outside the range.
    for rotate in [-16, 0, 16] {
        let request = format!(
            r#"{{"op":"place-building","toolId":9,"position":{{"x":10,"y":20}},"rotateSteps":{rotate}}}"#
        );
        let operation = decode(&request);
        assert!(
            operation
                .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
                .is_ok()
        );
    }
    for rotate in [-17, 17] {
        let request = format!(
            r#"{{"op":"place-building","toolId":9,"position":{{"x":10,"y":20}},"rotateSteps":{rotate}}}"#
        );
        let operation = decode(&request);
        assert_eq!(
            operation.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
            Err(PacketRefusal::Denied(
                "Building rotation steps must be within -16..=16"
            ))
        );
    }

    // Non-finite world points are refused at admission even when constructed in-process.
    let not_finite = ScopedOperation::BuildRoad {
        tool_id: None,
        draw_type: super::interaction::WorldRoadDrawType::Straight,
        start: WorldPoint {
            x: f64::NAN,
            y: 20.0,
        },
        end: WorldPoint { x: 30.0, y: 20.0 },
        steps: 8,
    };
    assert_eq!(
        not_finite.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
        Err(PacketRefusal::Denied(
            "World coordinates must be finite ground-plane positions"
        ))
    );
    let not_finite_placement = ScopedOperation::PlaceBuilding {
        tool_id: NonZeroU32::new(9).unwrap(),
        position: WorldPoint {
            x: f64::INFINITY,
            y: 20.0,
        },
        rotate_steps: None,
    };
    assert_eq!(
        not_finite_placement.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
        Err(PacketRefusal::Denied(
            "World coordinates must be finite ground-plane positions"
        ))
    );
    let bad_steps = ScopedOperation::AssignZone {
        zone_type: super::interaction::WorldZoneType::Residential,
        tool_id: None,
        start: WorldPoint { x: 10.0, y: 20.0 },
        end: WorldPoint { x: 30.0, y: 20.0 },
        steps: 257,
    };
    assert_eq!(
        bad_steps.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
        Err(PacketRefusal::Denied(
            "Interaction step count must be within 1..=256"
        ))
    );

    // Finite f64 coordinates that overflow f32 (such as 1e300) are refused at admission so a
    // native 32-bit seam can never narrow them to f32::INFINITY.
    for overflowing in [
        r#"{"op":"build-road","drawType":"straight","start":{"x":1e300,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"assign-zone","zoneType":"residential","start":{"x":10,"y":-1e300},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"place-building","toolId":9,"position":{"x":10,"y":1e300}}"#,
    ] {
        let operation = decode(overflowing);
        assert_eq!(
            operation.interaction_request(Some(Scope::Exact(sandbox())), |_| true),
            Err(PacketRefusal::Denied(
                "World coordinates must be finite ground-plane positions"
            )),
            "{overflowing} must be refused when outside finite f32 range"
        );
    }
    assert!(
        WorldPoint {
            x: f64::from(f32::MAX),
            y: -f64::from(f32::MAX),
        }
        .is_finite()
    );
    assert!(
        !WorldPoint {
            x: f64::from(f32::MAX) * 2.0,
            y: 0.0,
        }
        .is_finite()
    );

    // Malformed and unknown members are rejected at decode.
    for invalid in [
        r#"{"op":"build-road","drawType":"spiral","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20,"z":1},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":0}"#,
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20}}"#,
        r#"{"op":"build-road","toolId":0,"drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8,"extra":1}"#,
        r#"{"op":"assign-zone","zoneType":"park","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
        r#"{"op":"assign-zone","zoneType":"residential","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8,"extra":1}"#,
        r#"{"op":"place-building","position":{"x":10,"y":20}}"#,
        r#"{"op":"place-building","toolId":0,"position":{"x":10,"y":20}}"#,
        r#"{"op":"place-building","toolId":9,"position":{"x":10,"y":20},"rotateSteps":2,"extra":1}"#,
    ] {
        assert!(
            serde_json::from_str::<ScopedOperation>(invalid).is_err(),
            "{invalid} must not decode"
        );
    }
}

/// The fail-closed default seam reports no operations and refuses every interaction.
#[test]
fn default_seam_is_fail_closed_and_reports_nothing_ready() {
    assert!(installed_interaction_seam().operations().is_empty());
    let test_default = NoInteractionSeam;
    let admitted = decode(
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("admission succeeds before the seam is consulted");
    let authorize = || true;
    let capture_current = |_| true;
    let evaluate = |_: &str, _: &str| -> Result<String, String> {
        panic!("a fail-closed seam must not read the game router")
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    assert_eq!(
        route_interaction(&test_default, &admitted, &context),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );
    let ready = operation_readiness(true, true, installed_interaction_seam().operations());
    for operation in INTERACTION_OPERATIONS {
        let entry = ready
            .iter()
            .find(|entry| entry.operation == operation.name())
            .unwrap_or_else(|| panic!("{} missing from readiness", operation.name()));
        assert_eq!(entry.unavailable, Some(MISSING_INTERACTION_SEAM));
    }
}

/// The trait's default `apply` is fail-closed even when a stub advertises the operation: it must
/// never fall through to a success receipt without an implementation.
#[test]
fn default_trait_apply_refuses_a_claimed_operation() {
    struct DefaultApplySeam;
    impl InteractionSeam for DefaultApplySeam {
        fn operations(&self) -> &'static [InteractionOperation] {
            &INTERACTION_OPERATIONS
        }
    }
    let admitted = decode(
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("road admitted");
    let authorize = || true;
    let capture_current = |_| true;
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![("unit-snapshot", json!({"unitRefs": [], "total": 0}))],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    assert_eq!(
        route_interaction(&DefaultApplySeam, &admitted, &context),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );
}

/// Readiness reports each interaction operation ready only when the seam qualifies it and a
/// Sandbox scope is configured.
#[test]
fn readiness_gates_each_interaction_operation_on_the_seam_and_scope() {
    let ready = operation_readiness(true, true, &INTERACTION_OPERATIONS);
    for operation in INTERACTION_OPERATIONS {
        let entry = ready
            .iter()
            .find(|entry| entry.operation == operation.name())
            .expect("operation is catalogued");
        assert_eq!(
            entry.unavailable,
            None,
            "{} must be ready",
            operation.name()
        );
    }

    let partial = operation_readiness(true, true, &[InteractionOperation::Click]);
    let reason = |catalogue: &[super::OperationReadiness], name: &str| {
        catalogue
            .iter()
            .find(|entry| entry.operation == name)
            .unwrap_or_else(|| panic!("{name} missing"))
            .unavailable
    };
    assert_eq!(reason(&partial, "click"), None);
    for operation in [
        InteractionOperation::Drag,
        InteractionOperation::BuildRoad,
        InteractionOperation::AssignZone,
        InteractionOperation::PlaceBuilding,
    ] {
        assert_eq!(
            reason(&partial, operation.name()),
            Some(MISSING_INTERACTION_SEAM),
            "{} is not qualified by this seam",
            operation.name()
        );
    }

    let unconfigured = operation_readiness(false, true, &INTERACTION_OPERATIONS);
    for operation in INTERACTION_OPERATIONS {
        assert_eq!(
            reason(&unconfigured, operation.name()),
            Some(super::SANDBOX_UNCONFIGURED),
            "{} needs a configured scope",
            operation.name()
        );
    }
}

/// Capabilities advertise interaction routes and report readiness only when the installed seam
/// qualifies them and a Sandbox scope is configured.
#[test]
fn capabilities_advertise_interaction_routes_only_when_ready() {
    let ready_dispatcher = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let reply = dispatch_with_seam(
        br#"{"op":"capabilities"}"#,
        1,
        true,
        |_, _, _| Ok(String::new()),
        limits(),
        &ready_dispatcher,
    )
    .expect("capabilities reply");
    let value: Value = serde_json::from_str(&reply).expect("capabilities JSON");
    assert_eq!(value["result"]["contractVersion"], super::CONTRACT_VERSION);
    let authorized = value["result"]["authorizedRoutes"]
        .as_array()
        .expect("authorized routes");
    for operation in INTERACTION_OPERATIONS {
        assert!(
            authorized.iter().any(|route| route == operation.name()),
            "{} must be advertised when the seam qualifies it",
            operation.name()
        );
        let entry = value["result"]["operations"]
            .as_array()
            .expect("operations")
            .iter()
            .find(|entry| entry["operation"] == operation.name())
            .unwrap_or_else(|| panic!("{} readiness entry", operation.name()));
        assert_eq!(entry["ready"], true);
        assert!(entry["reason"].is_null());
    }

    // Without a seam (the shipped default), the interaction routes stay unpublished and point at
    // the concrete missing-seam reason instead of a hardcoded availability claim.
    let reply = dispatch_with_seam(
        br#"{"op":"capabilities"}"#,
        1,
        true,
        |_, _, _| Ok(String::new()),
        limits(),
        installed_interaction_seam(),
    )
    .expect("capabilities reply");
    let value: Value = serde_json::from_str(&reply).expect("capabilities JSON");
    let authorized = value["result"]["authorizedRoutes"]
        .as_array()
        .expect("authorized routes");
    for operation in INTERACTION_OPERATIONS {
        assert!(
            !authorized.iter().any(|route| route == operation.name()),
            "{} must stay unpublished without a seam",
            operation.name()
        );
        let entry = value["result"]["operations"]
            .as_array()
            .expect("operations")
            .iter()
            .find(|entry| entry["operation"] == operation.name())
            .unwrap_or_else(|| panic!("{} readiness entry", operation.name()));
        assert_eq!(entry["ready"], false);
        assert_eq!(entry["reason"], MISSING_INTERACTION_SEAM);
    }

    // A partial seam plus an unconfigured scope advertises nothing and reports the scope blocker.
    let click_only = TestSeam::qualified(&[InteractionOperation::Click]);
    let reply = dispatch_with_seam(
        br#"{"op":"capabilities"}"#,
        1,
        false,
        |_, _, _| Ok(String::new()),
        limits(),
        &click_only,
    )
    .expect("capabilities reply");
    let value: Value = serde_json::from_str(&reply).expect("capabilities JSON");
    let authorized = value["result"]["authorizedRoutes"]
        .as_array()
        .expect("authorized routes");
    assert!(!authorized.iter().any(|route| route == "click"));
    let entry = value["result"]["operations"]
        .as_array()
        .expect("operations")
        .iter()
        .find(|entry| entry["operation"] == "click")
        .expect("click readiness");
    assert_eq!(entry["ready"], false);
    assert_eq!(entry["reason"], super::SANDBOX_UNCONFIGURED);
}

/// A test-qualified seam proves dispatch routing and postcondition reporting; the installed seam
/// stays fail-closed.
#[test]
fn test_qualified_seam_proves_dispatch_routing_and_postconditions() {
    // build-road: unit-snapshot before/after diff.
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let admitted = decode(
        r#"{"op":"build-road","toolId":7,"drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("road admitted");
    let authorize = || true;
    let capture_current = |_| true;
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![
            (
                "unit-snapshot",
                json!({"unitRefs": ["0,1", "0,2"], "total": 2}),
            ),
            (
                "unit-snapshot",
                json!({"unitRefs": ["0,1", "0,2", "0,3", "0,4"], "total": 4}),
            ),
        ],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let reply = route_interaction(&seam, &admitted, &context).expect("road dispatch receipt");
    let reply: Value = serde_json::from_str(&reply).expect("receipt JSON");
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["result"]["operation"], "build-road");
    assert_eq!(
        reply["result"]["target"],
        json!({"regionId": 6, "cityId": 34, "cityUid": 1026})
    );
    assert_eq!(reply["result"]["postcondition"]["kind"], "unit-snapshot");
    assert_eq!(reply["result"]["postcondition"]["verified"], true);
    assert_eq!(reply["result"]["postcondition"]["before"], 2);
    assert_eq!(reply["result"]["postcondition"]["after"], 4);
    assert_eq!(
        reply["result"]["postcondition"]["added"],
        json!(["0,3", "0,4"])
    );
    assert_eq!(reply["result"]["postcondition"]["addedTotal"], 2);
    assert_eq!(
        reply["result"]["receipt"],
        json!({"queued": true, "settled": true})
    );
    assert_eq!(seam.seen(), vec![admitted.clone()]);

    // The installed production seam still refuses the same admitted request.
    assert_eq!(
        route_interaction(installed_interaction_seam(), &admitted, &context),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );

    // assign-zone: zone-lots before/after.
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let admitted = decode(
        r#"{"op":"assign-zone","zoneType":"residential","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":10}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("zone admitted");
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![
            (
                "zone-lots",
                json!({"residential": 1, "commercial": 0, "industrial": null}),
            ),
            (
                "zone-lots",
                json!({"residential": 3, "commercial": 0, "industrial": null}),
            ),
        ],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let reply = route_interaction(&seam, &admitted, &context).expect("zone dispatch receipt");
    let reply: Value = serde_json::from_str(&reply).expect("receipt JSON");
    assert_eq!(reply["result"]["postcondition"]["kind"], "zone-lots");
    assert_eq!(
        reply["result"]["postcondition"]["before"],
        json!({"residential": 1, "commercial": 0, "industrial": null})
    );
    assert_eq!(
        reply["result"]["postcondition"]["after"],
        json!({"residential": 3, "commercial": 0, "industrial": null})
    );

    // click: selected-tool state before/after from get-build-tools.
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let admitted = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#)
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("click admitted");
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![
            ("get-build-tools", json!({"selectedToolId": null})),
            ("get-build-tools", json!({"selectedToolId": 123})),
        ],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let reply = route_interaction(&seam, &admitted, &context).expect("click dispatch receipt");
    let reply: Value = serde_json::from_str(&reply).expect("receipt JSON");
    assert_eq!(reply["result"]["operation"], "click");
    assert_eq!(reply["result"]["postcondition"]["kind"], "tool-selection");
    assert_eq!(reply["result"]["postcondition"]["before"], Value::Null);
    assert_eq!(reply["result"]["postcondition"]["after"], 123);
    assert_eq!(seam.seen().len(), 1);
}

/// Routing refuses before the seam applies when the operation is unqualified, authority is gone,
/// the capture is stale, or the deadline passed; the game router is never read in those cases.
#[test]
fn dispatch_refuses_before_apply_when_unqualified_or_stale() {
    let admitted = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#)
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("click admitted");
    let authorize = || true;
    let capture_current = |_| true;
    let evaluate = |_: &str, _: &str| -> Result<String, String> {
        panic!("a refused interaction must not read the game router")
    };
    let live_context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };

    let click_only = TestSeam::qualified(&[InteractionOperation::Click]);
    let road = decode(
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("road admitted");
    assert_eq!(
        route_interaction(&click_only, &road, &live_context),
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL
        ))
    );
    assert!(click_only.seen().is_empty());

    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let denied = || false;
    let context = InteractionContext {
        authorize: &denied,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(
            "Game operation authority was revoked, busy, or stale"
        ))
    );
    assert!(seam.seen().is_empty());

    let stale_capture = |_| false;
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &stale_capture,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(STALE_CAPTURE_REASON))
    );
    assert!(seam.seen().is_empty());

    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() - Duration::from_millis(1),
    };
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(
            "The interaction operation expired before the seam applied it"
        ))
    );
    assert!(seam.seen().is_empty());
}

/// Seam refusals and malformed or unsettled receipts keep the outcome truthful.
#[test]
fn seam_refusals_and_unsettled_receipts_are_reported_truthfully() {
    let authorize = || true;
    let capture_current = |_| true;
    let admitted = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#)
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("click admitted");

    // A seam that refuses before applying keeps `dispatched: false` (record -> rejected).
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::failing(
        &INTERACTION_OPERATIONS,
        InteractionRefusal::Denied("The active city is not the configured Sandbox city"),
    );
    let refusal = route_interaction(&seam, &admitted, &context).expect_err("seam refusal");
    assert_eq!(
        refusal.clone(),
        InteractionRefusal::Denied("The active city is not the configured Sandbox city")
    );
    let record: Value = serde_json::from_str(&refusal.into_reply()).expect("refusal reply");
    assert_eq!(record["ok"], false);
    assert_eq!(record["dispatched"], false);
    assert_eq!(
        record["error"],
        "The active city is not the configured Sandbox city"
    );

    // A seam that queued the gesture over later frames reports an unobserved postcondition.
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": 7}))],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::with_receipt(
        &INTERACTION_OPERATIONS,
        json!({"queued": true, "settled": false}),
    );
    let reply = route_interaction(&seam, &admitted, &context).expect("unsettled receipt");
    let reply: Value = serde_json::from_str(&reply).expect("receipt JSON");
    assert_eq!(reply["result"]["postcondition"]["kind"], "unobserved");
    assert_eq!(reply["result"]["postcondition"]["verified"], false);
    assert!(
        reply["result"]["postcondition"]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("queued")),
        "unsettled reason: {reply}"
    );

    // A failed post-apply observation still reports the applied operation, but as unobserved.
    let post_replies = Mutex::new(VecDeque::from(vec![
        Ok(json!({"ok": true, "result": active_city_observe(sandbox())}).to_string()),
        Ok(json!({"ok": true, "result": active_sandbox_region(sandbox())}).to_string()),
        Ok(json!({"ok": true, "result": {"selectedToolId": 7}}).to_string()),
        Ok(r#"{"ok":false,"error":"City simulation is not active"}"#.to_string()),
    ]));
    let evaluate = move |_: &str, _: &str| -> Result<String, String> {
        post_replies
            .lock()
            .expect("reply queue")
            .pop_front()
            .expect("expected router call")
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    let reply = route_interaction(&seam, &admitted, &context).expect("unobserved receipt");
    let reply: Value = serde_json::from_str(&reply).expect("receipt JSON");
    assert_eq!(reply["result"]["postcondition"]["kind"], "unobserved");
    assert_eq!(reply["result"]["postcondition"]["verified"], false);
    assert!(
        reply["result"]["postcondition"]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("postcondition read failed")),
        "unobserved reason: {reply}"
    );
    assert_eq!(
        seam.seen().len(),
        1,
        "the seam applied the admitted request before the post-apply read failed"
    );

    // A malformed seam receipt is an indeterminate failure, never a success or a refusal.
    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::with_receipt(&INTERACTION_OPERATIONS, json!(["not", "an", "object"]));
    let refusal = route_interaction(&seam, &admitted, &context).expect_err("malformed receipt");
    assert!(matches!(refusal, InteractionRefusal::Failed(_)));
    let record: Value = serde_json::from_str(&refusal.into_reply()).expect("failure reply");
    assert_eq!(record["dispatched"], true);

    let evaluate = scripted_router(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::with_receipt(&INTERACTION_OPERATIONS, json!({"settled": "yes"}));
    assert!(matches!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Failed(_))
    ));
}

/// Active-city Sandbox verification refuses non-Sandbox, unclaimed, Multiplayer, main-menu,
/// non-finalized, and mismatched cities before invoking `seam.apply`.
#[test]
fn precondition_rejects_non_sandbox_multiplayer_menu_and_target_mismatch() {
    let authorize = || true;
    let capture_current = |_| true;
    let exact_admitted = decode(
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
    .expect("exact road admitted");

    let other_target = SandboxTarget::new(
        NonZeroU32::new(6).unwrap(),
        NonZeroU32::new(35).unwrap(),
        NonZeroU32::new(1027).unwrap(),
    );

    let denied_cases: Vec<(&str, Vec<(&'static str, Value)>)> = vec![
        (
            "main menu",
            vec![(
                "observe",
                json!({"phase": "main_menu", "loadingFinalized": false, "nativeMode": "singlePlayer", "offlineMode": true}),
            )],
        ),
        (
            "non-finalized city",
            vec![(
                "observe",
                json!({"phase": "city", "loadingFinalized": false, "nativeMode": "singlePlayer", "offlineMode": true, "regionId": "6", "cityId": "34", "cityUid": "1026"}),
            )],
        ),
        (
            "multiplayer nativeMode",
            vec![(
                "observe",
                json!({"phase": "city", "loadingFinalized": true, "nativeMode": "multiplayer", "offlineMode": true, "regionId": "6", "cityId": "34", "cityUid": "1026"}),
            )],
        ),
        (
            "offlineMode false",
            vec![(
                "observe",
                json!({"phase": "city", "loadingFinalized": true, "nativeMode": "singlePlayer", "offlineMode": false, "regionId": "6", "cityId": "34", "cityUid": "1026"}),
            )],
        ),
        (
            "offlineMode invalid",
            vec![(
                "observe",
                json!({"phase": "city", "loadingFinalized": true, "nativeMode": "singlePlayer", "offlineMode": "invalid", "regionId": "6", "cityId": "34", "cityUid": "1026"}),
            )],
        ),
        (
            "exact target mismatch",
            vec![("observe", active_city_observe(other_target))],
        ),
        (
            "non-sandbox region",
            vec![
                ("observe", active_city_observe(sandbox())),
                (
                    "region-details",
                    json!({"id": "6", "sandbox": false, "boxes": [{"id": "34", "uid": "1026", "isClaimed": true}]}),
                ),
            ],
        ),
        (
            "unclaimed city box",
            vec![
                ("observe", active_city_observe(sandbox())),
                (
                    "region-details",
                    json!({"id": "6", "sandbox": true, "boxes": [{"id": "34", "uid": "1026", "isClaimed": false}]}),
                ),
            ],
        ),
        (
            "city uid mismatch in region catalog",
            vec![
                ("observe", active_city_observe(sandbox())),
                (
                    "region-details",
                    json!({"id": "6", "sandbox": true, "boxes": [{"id": "34", "uid": "9999", "isClaimed": true}]}),
                ),
            ],
        ),
    ];

    for (label, replies) in denied_cases {
        let evaluate = scripted_router(replies);
        let context = InteractionContext {
            authorize: &authorize,
            capture_current: &capture_current,
            evaluate: &evaluate,
            deadline: Instant::now() + Duration::from_secs(5),
        };
        let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
        let refusal = route_interaction(&seam, &exact_admitted, &context)
            .expect_err(&format!("{label} must be refused"));
        assert!(
            matches!(refusal, InteractionRefusal::Denied(_)),
            "{label} must return Denied, got {refusal:?}"
        );
        assert!(
            seam.seen().is_empty(),
            "{label} must never invoke seam.apply"
        );
    }

    // SandboxClass admits any claimed SinglePlayer Sandbox city, and rejects non-Sandbox cities.
    let class_admitted = decode(
        r#"{"op":"build-road","drawType":"straight","start":{"x":10,"y":20},"end":{"x":30,"y":20},"steps":8}"#,
    )
    .interaction_request(Some(Scope::SandboxClass), |_| true)
    .expect("sandboxClass road admitted");

    let evaluate = scripted_router(with_sandbox_preconditions(
        other_target,
        vec![
            ("unit-snapshot", json!({"unitRefs": ["0,1"], "total": 1})),
            (
                "unit-snapshot",
                json!({"unitRefs": ["0,1", "0,2"], "total": 2}),
            ),
        ],
    ));
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    route_interaction(&seam, &class_admitted, &context)
        .expect("sandboxClass must allow a verified claimed SinglePlayer Sandbox city");
    assert_eq!(seam.seen().len(), 1);

    let evaluate = scripted_router(vec![
        ("observe", active_city_observe(other_target)),
        (
            "region-details",
            json!({"id": "6", "sandbox": false, "boxes": [{"id": "35", "uid": "1027", "isClaimed": true}]}),
        ),
    ]);
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert!(matches!(
        route_interaction(&seam, &class_admitted, &context),
        Err(InteractionRefusal::Denied(_))
    ));
    assert!(
        seam.seen().is_empty(),
        "sandboxClass must refuse non-Sandbox cities before seam.apply"
    );
}

/// Precondition router errors (observe, region-details, or pre-apply observation) fail closed
/// without ever invoking `seam.apply`.
#[test]
fn precondition_router_errors_fail_closed_without_invoking_seam() {
    let authorize = || true;
    let capture_current = |_| true;
    let admitted = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#)
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("click admitted");

    // Router error on `observe`.
    let evaluate = |_: &str, _: &str| -> Result<String, String> {
        Ok(r#"{"ok":false,"error":"City simulation is not active"}"#.to_string())
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert!(matches!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(_))
    ));
    assert!(seam.seen().is_empty());

    // Router error on `region-details`.
    let region_err_replies = Mutex::new(VecDeque::from(vec![
        Ok(json!({"ok": true, "result": active_city_observe(sandbox())}).to_string()),
        Ok(r#"{"ok":false,"error":"GetRegionDetails failed"}"#.to_string()),
    ]));
    let evaluate = move |_: &str, _: &str| -> Result<String, String> {
        region_err_replies
            .lock()
            .expect("reply queue")
            .pop_front()
            .expect("expected router call")
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert!(matches!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(_))
    ));
    assert!(seam.seen().is_empty());

    // Router error on pre-apply observation (`get-build-tools`).
    let obs_err_replies = Mutex::new(VecDeque::from(vec![
        Ok(json!({"ok": true, "result": active_city_observe(sandbox())}).to_string()),
        Ok(json!({"ok": true, "result": active_sandbox_region(sandbox())}).to_string()),
        Ok(r#"{"ok":false,"error":"City simulation is not active"}"#.to_string()),
    ]));
    let evaluate = move |_: &str, _: &str| -> Result<String, String> {
        obs_err_replies
            .lock()
            .expect("reply queue")
            .pop_front()
            .expect("expected router call")
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert!(matches!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(_))
    ));
    assert!(
        seam.seen().is_empty(),
        "precondition observation failure must fail closed before seam.apply"
    );
}

/// Authority revocation, stale capture, or deadline expiry after precondition reads refuses
/// immediately before `seam.apply`.
#[test]
fn post_observation_revocation_stale_capture_and_expiry_refuse_before_apply() {
    let admitted = decode(r#"{"op":"click","captureId":"0000000000000004","x":0.5,"y":0.25}"#)
        .interaction_request(Some(Scope::Exact(sandbox())), |_| true)
        .expect("click admitted");

    // Revoked authority after `read_observation`.
    let authorized = AtomicBool::new(true);
    let authorize = || authorized.load(Ordering::SeqCst);
    let capture_current = |_| true;
    let replies = Mutex::new(VecDeque::from(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    )));
    let evaluate = |_: &str, request: &str| -> Result<String, String> {
        let packet: Value = serde_json::from_str(request).expect("request JSON");
        let (expected_op, result) = replies
            .lock()
            .expect("replies")
            .pop_front()
            .expect("router call");
        assert_eq!(packet["op"], expected_op);
        if expected_op == "get-build-tools" {
            authorized.store(false, Ordering::SeqCst);
        }
        Ok(json!({"ok": true, "result": result}).to_string())
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(
            "Game operation authority was revoked, busy, or stale"
        ))
    );
    assert!(seam.seen().is_empty());

    // Capture becomes stale after `read_observation`.
    let authorize = || true;
    let capture_fresh = AtomicBool::new(true);
    let capture_current = |_| capture_fresh.load(Ordering::SeqCst);
    let replies = Mutex::new(VecDeque::from(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    )));
    let evaluate = |_: &str, request: &str| -> Result<String, String> {
        let packet: Value = serde_json::from_str(request).expect("request JSON");
        let (expected_op, result) = replies
            .lock()
            .expect("replies")
            .pop_front()
            .expect("router call");
        assert_eq!(packet["op"], expected_op);
        if expected_op == "get-build-tools" {
            capture_fresh.store(false, Ordering::SeqCst);
        }
        Ok(json!({"ok": true, "result": result}).to_string())
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline: Instant::now() + Duration::from_secs(5),
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(STALE_CAPTURE_REASON))
    );
    assert!(seam.seen().is_empty());

    // Deadline expires during `read_observation`.
    let capture_current = |_| true;
    let replies = Mutex::new(VecDeque::from(with_sandbox_preconditions(
        sandbox(),
        vec![("get-build-tools", json!({"selectedToolId": null}))],
    )));
    let deadline = Instant::now() + Duration::from_millis(15);
    let evaluate = |_: &str, request: &str| -> Result<String, String> {
        let packet: Value = serde_json::from_str(request).expect("request JSON");
        let (expected_op, result) = replies
            .lock()
            .expect("replies")
            .pop_front()
            .expect("router call");
        assert_eq!(packet["op"], expected_op);
        if expected_op == "get-build-tools" {
            while Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        Ok(json!({"ok": true, "result": result}).to_string())
    };
    let context = InteractionContext {
        authorize: &authorize,
        capture_current: &capture_current,
        evaluate: &evaluate,
        deadline,
    };
    let seam = TestSeam::qualified(&INTERACTION_OPERATIONS);
    assert_eq!(
        route_interaction(&seam, &admitted, &context),
        Err(InteractionRefusal::Denied(
            "The interaction operation expired before the seam applied it"
        ))
    );
    assert!(seam.seen().is_empty());
}
