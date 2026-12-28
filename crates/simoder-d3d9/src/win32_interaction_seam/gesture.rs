#![forbid(unsafe_code)]

//! Pure click/drag planning for the v1 native interaction seam.
//!
//! Admission has already validated the request shape. This module maps an admitted `click` or
//! `drag` to a bounded normalized path and refuses every world-space operation, so no native code
//! can be reached for `build-road`, `assign-zone` or `place-building`.

use crate::game_operations::interaction::{
    InteractionRefusal, InteractionRequest, MISSING_INTERACTION_SEAM_DETAIL,
};

use super::geometry;

/// A planned normalized gesture with its precomputed intermediate samples.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GesturePlan {
    /// Normalized start point.
    pub(crate) start: (f64, f64),
    /// Normalized end point.
    pub(crate) end: (f64, f64),
    /// Intermediate normalized points strictly between start and end.
    pub(crate) samples: Vec<(f64, f64)>,
    /// Admitted step count (`0` for a click).
    pub(crate) steps: u16,
    /// Whether the request is a drag.
    pub(crate) is_drag: bool,
}

/// Decode an admitted request into a click or drag plan.
///
/// A click has no intermediate samples and uses the same point for down and up. A drag admits
/// `1..=64` samples; a larger admitted step count is refused explicitly instead of truncating the
/// gesture. Any world-space request is refused because this v1 seam does not implement it.
pub(crate) fn plan(request: &InteractionRequest) -> Result<GesturePlan, InteractionRefusal> {
    match request {
        InteractionRequest::Click { x, y, .. } => Ok(GesturePlan {
            start: (*x, *y),
            end: (*x, *y),
            samples: Vec::new(),
            steps: 0,
            is_drag: false,
        }),
        InteractionRequest::Drag {
            start_x,
            start_y,
            end_x,
            end_y,
            steps,
            ..
        } => {
            let samples =
                geometry::intermediate_samples((*start_x, *start_y), (*end_x, *end_y), *steps)
                    .ok_or(InteractionRefusal::Denied(
                        "The v1 interaction seam applies at most 64 drag samples",
                    ))?;
            Ok(GesturePlan {
                start: (*start_x, *start_y),
                end: (*end_x, *end_y),
                samples,
                steps: *steps,
                is_drag: true,
            })
        }
        _ => Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL,
        )),
    }
}
