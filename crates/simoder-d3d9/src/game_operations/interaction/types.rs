#![forbid(unsafe_code)]

//! Typed world/gesture interaction wire models, bounds constants, and admission validation.

use std::num::NonZeroU32;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::automation_scope::Scope;

use super::super::{PacketRefusal, SandboxTarget, ScopedOperation};

/// Host readiness reason for an interaction operation with no qualified seam installed.
pub(crate) const MISSING_INTERACTION_SEAM: &str = "missing-interaction-seam";
/// Client-visible refusal text for an interaction operation with no qualified seam installed.
pub(crate) const MISSING_INTERACTION_SEAM_DETAIL: &str =
    "Simoder has no qualified background interaction seam for world mutation";
/// Smallest interaction step count admitted for drag and world gestures.
pub(crate) const MIN_INTERACTION_STEPS: u16 = 1;
/// Largest interaction step count admitted for drag and world gestures (`256`).
pub(crate) const MAX_INTERACTION_STEPS: u16 = 256;
/// Smallest building rotation step admitted (`-16`).
pub(crate) const MIN_ROTATION_STEPS: i32 = -16;
/// Largest building rotation step admitted (`16`).
pub(crate) const MAX_ROTATION_STEPS: i32 = 16;
/// Client-visible refusal for a gesture whose capture receipt is missing, stale, foreign or from
/// a previous window geometry.
pub(crate) const STALE_CAPTURE_REASON: &str = "The gesture capture is stale, belongs to another session, or its window or geometry changed; capture a fresh frame first";

/// One named interaction operation in the host's readiness catalogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum InteractionOperation {
    /// Capture-bound normalized click gesture (`click`).
    Click,
    /// Capture-bound normalized drag gesture (`drag`).
    Drag,
    /// World-space road segment (`build-road`).
    BuildRoad,
    /// World-space RCI zoning rectangle (`assign-zone`).
    AssignZone,
    /// World-space building placement (`place-building`).
    PlaceBuilding,
}

impl InteractionOperation {
    /// Canonical wire and readiness-catalogue name (`op` member).
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Drag => "drag",
            Self::BuildRoad => "build-road",
            Self::AssignZone => "assign-zone",
            Self::PlaceBuilding => "place-building",
        }
    }
}

/// Every interaction operation, in readiness-catalogue order.
pub(crate) const INTERACTION_OPERATIONS: [InteractionOperation; 5] = [
    InteractionOperation::Click,
    InteractionOperation::Drag,
    InteractionOperation::BuildRoad,
    InteractionOperation::AssignZone,
    InteractionOperation::PlaceBuilding,
];

/// One world-space point in the city's ground plane, in game world units.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorldPoint {
    /// World x coordinate.
    pub(crate) x: f64,
    /// World y coordinate.
    pub(crate) y: f64,
}

impl WorldPoint {
    /// Whether the point is a finite coordinate representable in the 32-bit engine's `f32`
    /// ground plane.
    pub(crate) const fn is_finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && (self.x as f32).is_finite()
            && (self.y as f32).is_finite()
    }
}

/// Road drawing geometry the road tool accepts (`kRoadType*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WorldRoadDrawType {
    /// Freehand curved road (`0`).
    Curvy,
    /// Straight segment (`1`).
    Straight,
    /// Rectangular grid (`2`).
    Grid,
    /// Circular arc (`3`).
    Arc,
    /// Closed circle (`4`).
    Circle,
}

/// RCI zoning mode for a zone assignment request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WorldZoneType {
    /// Residential (`LotZoneResidential`).
    Residential,
    /// Commercial (`LotZoneCommercial`).
    Commercial,
    /// Industrial (`LotZoneIndustrial`).
    Industrial,
    /// Remove existing zoning (`Dezone`).
    Unzone,
}

/// Decode a required interaction step count in `1..=256`.
///
/// Out-of-range or non-integer values are rejected at decode so an oversized gesture cannot become
/// unbounded owning-thread work once a seam exists.
pub(crate) fn deserialize_steps<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<u16, D::Error> {
    let steps = u16::deserialize(input)?;
    if (MIN_INTERACTION_STEPS..=MAX_INTERACTION_STEPS).contains(&steps) {
        Ok(steps)
    } else {
        Err(serde::de::Error::custom(
            "Interaction step count is out of range (1..=256)",
        ))
    }
}

/// Whether a gesture coordinate is normalized into `0..=1`.
fn normalized(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

/// Sandbox scope an interaction request was admitted under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InteractionTarget {
    /// Only the exact configured Sandbox city.
    Exact(SandboxTarget),
    /// Any claimed SinglePlayer Sandbox city (`sandboxClass` scope).
    SandboxClass,
}

impl InteractionTarget {
    /// Resolve the admitted target from the configured automation scope.
    pub(crate) fn from_scope(scope: Scope) -> Self {
        match scope {
            Scope::Exact(target) => Self::Exact(target),
            Scope::SandboxClass => Self::SandboxClass,
        }
    }

    /// Project the target into the receipt fields.
    pub(super) fn to_json(self) -> Value {
        match self {
            Self::Exact(target) => json!({
                "regionId": target.region_id(),
                "cityId": target.city_id(),
                "cityUid": target.city_uid(),
            }),
            Self::SandboxClass => json!({"sandboxClass": true}),
        }
    }
}

/// One admitted interaction request. Every field has already passed admission validation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum InteractionRequest {
    /// Capture-bound normalized click in the identified renderer frame.
    Click {
        /// Canonical nonzero renderer capture identity.
        capture_id: u64,
        /// Normalized screen x (`0..=1`).
        x: f64,
        /// Normalized screen y (`0..=1`).
        y: f64,
    },
    /// Capture-bound normalized left-button drag in the identified renderer frame.
    Drag {
        /// Canonical nonzero renderer capture identity.
        capture_id: u64,
        /// Normalized start x (`0..=1`).
        start_x: f64,
        /// Normalized start y (`0..=1`).
        start_y: f64,
        /// Normalized end x (`0..=1`).
        end_x: f64,
        /// Normalized end y (`0..=1`).
        end_y: f64,
        /// Bounded number of discrete gesture steps (`1..=256`).
        steps: u16,
    },
    /// Road segment in world coordinates.
    BuildRoad {
        /// Optional explicit road tool identity; the seam resolves the active tool when absent.
        tool_id: Option<NonZeroU32>,
        /// Road drawing geometry.
        draw_type: WorldRoadDrawType,
        /// Segment start in world coordinates.
        start: WorldPoint,
        /// Segment end in world coordinates.
        end: WorldPoint,
        /// Bounded number of discrete gesture steps (`1..=256`).
        steps: u16,
    },
    /// RCI zoning rectangle in world coordinates.
    AssignZone {
        /// Zoning mode.
        zone_type: WorldZoneType,
        /// Optional explicit zone tool identity; the seam resolves the active tool when absent.
        tool_id: Option<NonZeroU32>,
        /// Rectangle start in world coordinates.
        start: WorldPoint,
        /// Rectangle end in world coordinates.
        end: WorldPoint,
        /// Bounded number of discrete gesture steps (`1..=256`).
        steps: u16,
    },
    /// Building placement at one world position.
    PlaceBuilding {
        /// Positive building tool identity.
        tool_id: NonZeroU32,
        /// World position of the placement.
        position: WorldPoint,
        /// Optional bounded rotation steps (`-16..=16`); absent means the game default rotation.
        rotate_steps: Option<i32>,
    },
}

impl InteractionRequest {
    /// The catalogued operation this request carries.
    pub(crate) const fn operation(&self) -> InteractionOperation {
        match self {
            Self::Click { .. } => InteractionOperation::Click,
            Self::Drag { .. } => InteractionOperation::Drag,
            Self::BuildRoad { .. } => InteractionOperation::BuildRoad,
            Self::AssignZone { .. } => InteractionOperation::AssignZone,
            Self::PlaceBuilding { .. } => InteractionOperation::PlaceBuilding,
        }
    }

    /// The renderer capture identity for a capture-bound gesture, if this request is one.
    pub(crate) const fn capture_id(&self) -> Option<u64> {
        match self {
            Self::Click { capture_id, .. } | Self::Drag { capture_id, .. } => Some(*capture_id),
            _ => None,
        }
    }
}

/// One admitted interaction: validated shape plus the Sandbox scope it was admitted under.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AdmittedInteraction {
    /// Sandbox scope the request was admitted under.
    pub(crate) target: InteractionTarget,
    /// Validated request handed to the seam.
    pub(crate) request: InteractionRequest,
}

impl ScopedOperation {
    /// Whether this is one of the five typed world/gesture interaction operations.
    pub(crate) fn is_interaction(&self) -> bool {
        matches!(
            self,
            Self::BuildRoad { .. }
                | Self::AssignZone { .. }
                | Self::PlaceBuilding { .. }
                | Self::Click { .. }
                | Self::Drag { .. }
        )
    }

    /// Admit an interaction operation: validate the Sandbox scope and request shape, then return
    /// the typed seam request.
    ///
    /// `capture_valid` answers whether a gesture's `captureId` names a fresh renderer receipt for
    /// the caller's owner/session and current window geometry. It is consulted only for
    /// capture-bound gestures; production passes the capture ledger check and tests pass a stub.
    /// Every refusal is returned before any seam is consulted.
    pub(crate) fn interaction_request(
        &self,
        scope: Option<Scope>,
        capture_valid: impl Fn(u64) -> bool,
    ) -> Result<AdmittedInteraction, PacketRefusal> {
        let scope = scope.ok_or(PacketRefusal::Denied(
            "No automation Sandbox is configured in Simoder",
        ))?;
        let target = InteractionTarget::from_scope(scope);
        let request = match self {
            Self::BuildRoad {
                tool_id,
                draw_type,
                start,
                end,
                steps,
            } => {
                validate_steps(*steps)?;
                if !start.is_finite() || !end.is_finite() {
                    return Err(PacketRefusal::Denied(
                        "World coordinates must be finite ground-plane positions",
                    ));
                }
                InteractionRequest::BuildRoad {
                    tool_id: *tool_id,
                    draw_type: *draw_type,
                    start: *start,
                    end: *end,
                    steps: *steps,
                }
            }
            Self::AssignZone {
                zone_type,
                tool_id,
                start,
                end,
                steps,
            } => {
                validate_steps(*steps)?;
                if !start.is_finite() || !end.is_finite() {
                    return Err(PacketRefusal::Denied(
                        "World coordinates must be finite ground-plane positions",
                    ));
                }
                InteractionRequest::AssignZone {
                    zone_type: *zone_type,
                    tool_id: *tool_id,
                    start: *start,
                    end: *end,
                    steps: *steps,
                }
            }
            Self::PlaceBuilding {
                tool_id,
                position,
                rotate_steps,
            } => {
                if !position.is_finite() {
                    return Err(PacketRefusal::Denied(
                        "World coordinates must be finite ground-plane positions",
                    ));
                }
                if rotate_steps.is_some_and(|steps| {
                    !(MIN_ROTATION_STEPS..=MAX_ROTATION_STEPS).contains(&steps)
                }) {
                    return Err(PacketRefusal::Denied(
                        "Building rotation steps must be within -16..=16",
                    ));
                }
                InteractionRequest::PlaceBuilding {
                    tool_id: *tool_id,
                    position: *position,
                    rotate_steps: *rotate_steps,
                }
            }
            Self::Click { capture_id, x, y } => {
                if !normalized(*x) || !normalized(*y) {
                    return Err(PacketRefusal::Denied(
                        "Gesture coordinates must be normalized into 0..=1",
                    ));
                }
                if !capture_valid(*capture_id) {
                    return Err(PacketRefusal::Denied(STALE_CAPTURE_REASON));
                }
                InteractionRequest::Click {
                    capture_id: *capture_id,
                    x: *x,
                    y: *y,
                }
            }
            Self::Drag {
                capture_id,
                start_x,
                start_y,
                end_x,
                end_y,
                steps,
            } => {
                validate_steps(*steps)?;
                if !normalized(*start_x)
                    || !normalized(*start_y)
                    || !normalized(*end_x)
                    || !normalized(*end_y)
                {
                    return Err(PacketRefusal::Denied(
                        "Gesture coordinates must be normalized into 0..=1",
                    ));
                }
                if !capture_valid(*capture_id) {
                    return Err(PacketRefusal::Denied(STALE_CAPTURE_REASON));
                }
                InteractionRequest::Drag {
                    capture_id: *capture_id,
                    start_x: *start_x,
                    start_y: *start_y,
                    end_x: *end_x,
                    end_y: *end_y,
                    steps: *steps,
                }
            }
            _ => {
                return Err(PacketRefusal::Denied(
                    "The operation is not a typed interaction request",
                ));
            }
        };
        Ok(AdmittedInteraction { target, request })
    }
}

/// Reject an interaction step count outside the admitted `1..=256` range.
fn validate_steps(steps: u16) -> Result<(), PacketRefusal> {
    if (MIN_INTERACTION_STEPS..=MAX_INTERACTION_STEPS).contains(&steps) {
        Ok(())
    } else {
        Err(PacketRefusal::Denied(
            "Interaction step count must be within 1..=256",
        ))
    }
}
