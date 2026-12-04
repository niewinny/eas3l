//! Neutral checked curve/profile snapshots through one staged scene transaction.

use crate::curve::{CheckedCurveTable, CurveCheckError};
use crate::ir::{DirtyRanges, SceneDelta, SceneIR};
use crate::profile::{CheckedProfileTable, ProfileError};
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckedSourceError {
    Curve(CurveCheckError),
    Profile(ProfileError),
}

impl fmt::Display for CheckedSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Curve(error) => error.fmt(formatter),
            Self::Profile(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for CheckedSourceError {}

impl From<CurveCheckError> for CheckedSourceError {
    fn from(error: CurveCheckError) -> Self {
        Self::Curve(error)
    }
}

impl From<ProfileError> for CheckedSourceError {
    fn from(error: ProfileError) -> Self {
        Self::Profile(error)
    }
}

/// Keep complete immutable profile plans paired with the raw source that was
/// serialized, including on content-hash skips. Both outer tables align with
/// dirty chains, including empty per-chain tables. Curve-only callers retain
/// their existing entry point without profile scratch or validation work.
pub fn stage_scene_delta_with_checked_sources(
    current: Option<&SceneIR>,
    delta: &SceneDelta,
    curves: &[CheckedCurveTable],
    profiles: &[CheckedProfileTable],
) -> Result<(SceneIR, DirtyRanges), CheckedSourceError> {
    if curves.len() != delta.dirty.len() {
        return Err(CurveCheckError::CacheMismatch(format!(
            "{} checked curve tables for {} dirty chains",
            curves.len(),
            delta.dirty.len()
        ))
        .into());
    }
    if profiles.len() != delta.dirty.len() {
        return Err(ProfileError::new(
            "PROFILE_ATTACHMENT",
            format!(
                "{} checked profile tables for {} dirty chains",
                profiles.len(),
                delta.dirty.len()
            ),
        )
        .into());
    }
    let paired: Vec<_> = curves.iter().zip(profiles).collect();
    crate::scene_build::stage_checked_scene(
        current,
        delta,
        &paired,
        |raw, (curves, profiles)| {
            let chain = crate::scene_build::build_chain_checked_for_render(raw, curves, profiles)?;
            if let Some(error) = &chain.profile_error {
                return Err(CheckedSourceError::Profile(error.clone()));
            }
            Ok(chain)
        },
        |raw, (curves, profiles)| {
            crate::scene_build::validate_skipped_curve_inputs(raw, curves)?;
            crate::profile::prepare_sources(raw, profiles)?;
            Ok(())
        },
    )
}
