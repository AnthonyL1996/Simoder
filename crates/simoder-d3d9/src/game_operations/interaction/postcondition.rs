#![forbid(unsafe_code)]

//! Owning-thread active Sandbox precondition verification, seam receipt validation, and
//! postcondition observation for typed world/gesture interactions.

use std::collections::HashSet;
use std::num::NonZeroU32;

use serde_json::{Value, json};

use super::{
    InteractionContext, InteractionOperation, InteractionRefusal, InteractionTarget,
};

/// Largest number of added unit references carried in one postcondition receipt.
const MAX_ADDED_UNIT_REFS: usize = 64;
/// Maximum UTF-8 bytes allowed in a seam receipt attached to an interaction result.
const MAX_SEAM_RECEIPT_BYTES: usize = 4096;
/// Maximum number of top-level members allowed in a seam receipt.
const MAX_SEAM_RECEIPT_MEMBERS: usize = 16;

/// Observed RCI lot counts from the host's `zone-lots` read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ZoneLotCounts {
    /// Residential lot count, when observable.
    residential: Option<u64>,
    /// Commercial lot count, when observable.
    commercial: Option<u64>,
    /// Industrial lot count, when observable.
    industrial: Option<u64>,
}

impl ZoneLotCounts {
    /// Project the counts into a receipt object.
    fn to_json(self) -> Value {
        json!({
            "residential": self.residential,
            "commercial": self.commercial,
            "industrial": self.industrial,
        })
    }
}

/// Typed postcondition observed after an applied interaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InteractionPostcondition {
    /// Unit-reference diff from the game's `unit-snapshot` read.
    UnitSnapshot {
        /// Unit reference count before the interaction.
        before: usize,
        /// Unit reference count after the interaction.
        after: usize,
        /// Added canonical `slot,stamp` references, bounded to 64 entries.
        added: Vec<String>,
        /// Total number of added references, even when `added` is truncated.
        added_total: usize,
    },
    /// RCI lot-count diff from the game's `zone-lots` read.
    ZoneLots {
        /// Lot counts before the interaction.
        before: ZoneLotCounts,
        /// Lot counts after the interaction.
        after: ZoneLotCounts,
    },
    /// Selected-tool state from the game's `get-build-tools` read.
    ToolSelection {
        /// Selected tool ID before the interaction, when observable.
        before: Option<u32>,
        /// Selected tool ID after the interaction, when observable.
        after: Option<u32>,
    },
    /// The host could not observe a settled postcondition; never reported as verified.
    Unobserved {
        /// Concrete reason the postcondition was not observed.
        reason: String,
    },
}

impl InteractionPostcondition {
    /// Project the observation into the public receipt shape.
    pub(super) fn to_json(&self) -> Value {
        match self {
            Self::UnitSnapshot {
                before,
                after,
                added,
                added_total,
            } => json!({
                "kind": "unit-snapshot",
                "verified": true,
                "before": before,
                "after": after,
                "added": added,
                "addedTotal": added_total,
            }),
            Self::ZoneLots { before, after } => json!({
                "kind": "zone-lots",
                "verified": true,
                "before": before.to_json(),
                "after": after.to_json(),
            }),
            Self::ToolSelection { before, after } => json!({
                "kind": "tool-selection",
                "verified": true,
                "before": before,
                "after": after,
            }),
            Self::Unobserved { reason } => json!({
                "kind": "unobserved",
                "verified": false,
                "reason": reason,
            }),
        }
    }
}

/// Raw observation read from the router for one postcondition kind.
pub(super) enum Observation {
    /// Canonical `slot,stamp` unit references.
    Units(Vec<String>),
    /// RCI lot counts.
    ZoneLots(ZoneLotCounts),
    /// Selected tool identifier.
    ToolSelection(Option<u32>),
}

/// Verify on the owning game thread that the active session is a finalized SinglePlayer Sandbox
/// city matching `target`.
///
/// Mirrors the router's `requireActiveSandbox` and `verifySandboxCity` invariants in typed Rust so
/// non-city, non-finalized, Multiplayer, non-Sandbox, unclaimed, mismatched, or unreadable states
/// fail closed before any interaction seam is invoked.
pub(super) fn verify_active_sandbox(
    target: InteractionTarget,
    context: &InteractionContext<'_>,
) -> Result<(), InteractionRefusal> {
    let world = context
        .evaluate_router(&json!({"op": "observe"}))
        .map_err(|_| {
            InteractionRefusal::Denied(
                "Could not verify the active game state before applying the interaction",
            )
        })?;
    if world.get("phase").and_then(Value::as_str) != Some("city")
        || world.get("loadingFinalized").and_then(Value::as_bool) != Some(true)
    {
        return Err(InteractionRefusal::Denied(
            "The interaction requires an active finalized city simulation",
        ));
    }
    let single_player = world.get("nativeMode").and_then(Value::as_str) == Some("singlePlayer");
    let offline_allowed = matches!(
        world.get("offlineMode"),
        None | Some(Value::Null) | Some(Value::Bool(true))
    );
    if !single_player || !offline_allowed {
        return Err(InteractionRefusal::Denied(
            "The interaction requires an active SinglePlayer session",
        ));
    }
    let (Some(region_id), Some(city_id), Some(city_uid)) = (
        parse_positive_u32(world.get("regionId")),
        parse_positive_u32(world.get("cityId")),
        parse_positive_u32(world.get("cityUid")),
    ) else {
        return Err(InteractionRefusal::Denied(
            "The active city identity is incomplete or invalid",
        ));
    };
    if let InteractionTarget::Exact(expected) = target
        && (region_id.get() != expected.region_id()
            || city_id.get() != expected.city_id()
            || city_uid.get() != expected.city_uid())
    {
        return Err(InteractionRefusal::Denied(
            "The active city does not match the configured Sandbox target",
        ));
    }

    let region = context
        .evaluate_router(&json!({"op": "region-details", "regionId": region_id.get()}))
        .map_err(|_| {
            InteractionRefusal::Denied(
                "Could not verify the active Sandbox region before applying the interaction",
            )
        })?;
    let Some(boxes) = region.get("boxes").and_then(Value::as_array) else {
        return Err(InteractionRefusal::Denied(
            "The active city is not in a Sandbox region",
        ));
    };
    if parse_positive_u32(region.get("id")) != Some(region_id)
        || !is_truthy_flag(region.get("sandbox"))
    {
        return Err(InteractionRefusal::Denied(
            "The active city is not in a Sandbox region",
        ));
    }
    let mut matching_boxes = boxes
        .iter()
        .filter(|candidate| parse_positive_u32(candidate.get("id")) == Some(city_id));
    let Some(active_box) = matching_boxes.next() else {
        return Err(InteractionRefusal::Denied(
            "The active city is not a claimed Sandbox city",
        ));
    };
    if matching_boxes.next().is_some()
        || parse_positive_u32(active_box.get("uid")) != Some(city_uid)
        || !is_truthy_flag(active_box.get("isClaimed"))
    {
        return Err(InteractionRefusal::Denied(
            "The active city is not a claimed Sandbox city",
        ));
    }
    Ok(())
}

/// Parse one positive canonical native `u32` identifier from a decimal string or unsigned integer.
fn parse_positive_u32(value: Option<&Value>) -> Option<NonZeroU32> {
    match value {
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|raw| u32::try_from(raw).ok())
            .and_then(NonZeroU32::new),
        Some(Value::String(text)) => {
            if text.is_empty()
                || text.len() > 10
                || text.starts_with('0')
                || !text.bytes().all(|byte| byte.is_ascii_digit())
            {
                return None;
            }
            text.parse::<u32>().ok().and_then(NonZeroU32::new)
        }
        _ => None,
    }
}

/// Whether a native EAWebKit JSON flag is `true` or `"true"`.
fn is_truthy_flag(value: Option<&Value>) -> bool {
    matches!(value, Some(Value::Bool(true)))
        || matches!(value, Some(Value::String(text)) if text == "true")
}

/// Validate the seam's receipt object before it is attached to a receipt.
pub(super) fn validate_seam_receipt(receipt: &Value) -> Result<(), InteractionRefusal> {
    let Some(map) = receipt.as_object() else {
        return Err(InteractionRefusal::Failed(
            "The interaction seam returned a receipt that is not a JSON object".to_owned(),
        ));
    };
    if map.len() > MAX_SEAM_RECEIPT_MEMBERS || receipt.to_string().len() > MAX_SEAM_RECEIPT_BYTES {
        return Err(InteractionRefusal::Failed(
            "The interaction seam receipt exceeds the bounded receipt shape".to_owned(),
        ));
    }
    if map.get("settled").is_some_and(|value| !value.is_boolean()) {
        return Err(InteractionRefusal::Failed(
            "The interaction seam receipt has a non-boolean settled member".to_owned(),
        ));
    }
    Ok(())
}

/// Read one typed postcondition observation through the game's bounded router.
pub(super) fn read_observation(
    operation: InteractionOperation,
    context: &InteractionContext<'_>,
) -> Result<Observation, String> {
    match operation {
        InteractionOperation::BuildRoad | InteractionOperation::PlaceBuilding => {
            let result = context.evaluate_router(&json!({"op": "unit-snapshot"}))?;
            let refs = result
                .get("unitRefs")
                .and_then(Value::as_array)
                .ok_or_else(|| "the unit-snapshot reply has no unitRefs array".to_owned())?;
            if refs.len() > 100_000 {
                return Err("the unit-snapshot reply exceeds 100000 references".to_owned());
            }
            let mut units = Vec::with_capacity(refs.len());
            for entry in refs {
                let text = entry
                    .as_str()
                    .ok_or_else(|| "a unit-snapshot reference is not a string".to_owned())?;
                if text.is_empty() || text.len() > 64 {
                    return Err("a unit-snapshot reference is outside its bound".to_owned());
                }
                units.push(text.to_owned());
            }
            Ok(Observation::Units(units))
        }
        InteractionOperation::AssignZone => {
            let result = context.evaluate_router(&json!({"op": "zone-lots"}))?;
            Ok(Observation::ZoneLots(ZoneLotCounts {
                residential: zone_lot_count(&result, "residential")?,
                commercial: zone_lot_count(&result, "commercial")?,
                industrial: zone_lot_count(&result, "industrial")?,
            }))
        }
        InteractionOperation::Click | InteractionOperation::Drag => {
            let result = context.evaluate_router(&json!({"op": "get-build-tools"}))?;
            let selected = match result.get("selectedToolId") {
                None | Some(Value::Null) => None,
                Some(value) => Some(
                    value
                        .as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(|| {
                            "get-build-tools selectedToolId is not a tool identifier".to_owned()
                        })?,
                ),
            };
            Ok(Observation::ToolSelection(selected))
        }
    }
}

/// Read one optional numeric lot count from a `zone-lots` result.
fn zone_lot_count(result: &Value, field: &str) -> Result<Option<u64>, String> {
    match result.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("zone-lots field '{field}' is not a lot count")),
    }
}

/// Build the typed postcondition from the verified pre-apply observation and the post-apply read.
pub(super) fn build_postcondition(
    operation: InteractionOperation,
    before: Observation,
    after: Result<Observation, String>,
) -> InteractionPostcondition {
    let after = match after {
        Ok(observation) => observation,
        Err(reason) => {
            return InteractionPostcondition::Unobserved {
                reason: format!("postcondition read failed: {reason}"),
            };
        }
    };
    match (operation, before, after) {
        (
            InteractionOperation::BuildRoad | InteractionOperation::PlaceBuilding,
            Observation::Units(before),
            Observation::Units(after),
        ) => {
            let previous: HashSet<&str> = before.iter().map(String::as_str).collect();
            let mut added = Vec::new();
            let mut added_total = 0usize;
            for reference in &after {
                if !previous.contains(reference.as_str()) {
                    added_total += 1;
                    if added.len() < MAX_ADDED_UNIT_REFS {
                        added.push(reference.clone());
                    }
                }
            }
            InteractionPostcondition::UnitSnapshot {
                before: before.len(),
                after: after.len(),
                added,
                added_total,
            }
        }
        (
            InteractionOperation::AssignZone,
            Observation::ZoneLots(before),
            Observation::ZoneLots(after),
        ) => InteractionPostcondition::ZoneLots { before, after },
        (
            InteractionOperation::Click | InteractionOperation::Drag,
            Observation::ToolSelection(before),
            Observation::ToolSelection(after),
        ) => InteractionPostcondition::ToolSelection { before, after },
        _ => InteractionPostcondition::Unobserved {
            reason: "the observed state did not match the requested interaction kind".to_owned(),
        },
    }
}
