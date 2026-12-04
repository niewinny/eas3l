//! One checked source through the common compiler, retaining its admitted data.
use super::{ResolvedSource, Result};
use crate::compile::cpu::{prepare_chain_with_checked_sources, CompiledCpuChain};
use crate::cpu::{CpuCompileOptions, CpuInputs, CurveInputs};
use eas3l_compile::profile::ProfilePlan;
use eas3l_model::{ChainKind, ObjectId, RawChainDelta};
use serde::Serialize;
use std::sync::Arc;

/// Source spatial data, rather than legacy curve/f32 transform reconstruction.
/// Bounds are absent only when the common compiler certifies KnownEmpty.
#[derive(Clone, Debug, Serialize)]
pub struct SourceSpatialPacket {
    #[serde(rename = "type")]
    pub primitive_type: u32,
    pub inv_matrix: [[f64; 4]; 4],
    pub flat_inv_matrix: [f64; 16],
    pub half_extents: [f64; 3],
    pub bbox_center: [f64; 3],
    pub bbox_min: Option<[f64; 3]>,
    pub bbox_max: Option<[f64; 3]>,
    pub min_scale: f64,
    pub rounding: f64,
    pub profile: f64,
    pub chamfer_smooth: f64,
    pub bevel: f64,
    pub bevel_profile: f64,
    pub bevel_chamfer_smooth: f64,
    pub taper: f64,
    pub shape_param: f64,
    pub known_empty: bool,
}

/// CPU result and source metadata admitted by the same single compilation.
pub struct PreparedSource {
    pub compiled: CompiledCpuChain,
    pub spatial: SourceSpatialPacket,
    pub checked_profile: Option<Arc<ProfilePlan>>,
}

impl ResolvedSource {
    /// Compile a standalone source without reimporting a retained profile plan,
    /// repacking its curves, or serializing its geometry through transport.
    pub fn prepare_cpu(&self) -> Result<PreparedSource> {
        let mut primitive = self.primitive.clone();
        primitive.obj = ObjectId(1);
        let raw = RawChainDelta {
            base: ObjectId(1),
            kind: if self.modifiers.is_empty() {
                ChainKind::Standalone
            } else {
                ChainKind::Chain
            },
            content_hash: 0,
            prims: vec![primitive],
            modifiers: self.modifiers.clone(),
            modifier_ranges: vec![(0, self.modifiers.len())],
            scopes: vec![],
            curve_splines: self.spline.iter().cloned().collect(),
            profile_sources: self
                .profile_source()
                .into_iter()
                .map(|source| (*source).clone())
                .collect(),
            object_names: vec![ObjectId(1)],
            mix: None,
        };
        let curves: Vec<_> = self
            .checked_curve()
            .map(|curve| vec![Some(curve)])
            .unwrap_or_default();
        let profiles: Vec<_> = self
            .checked_profile()
            .map(|plan| vec![Some(plan)])
            .unwrap_or_default();
        let prepared = prepare_chain_with_checked_sources(
            &raw,
            CpuCompileOptions::default(),
            &curves,
            &profiles,
        )?;
        let chain = prepared.chain_ir();
        let primitive = &chain.prims[0];
        let inverse = chain
            .profile_owner_inverses
            .first()
            .copied()
            .flatten()
            .unwrap_or_else(|| primitive.inv_matrix.map(f64::from));
        let mut spatial = SourceSpatialPacket {
            primitive_type: primitive.prim_type,
            inv_matrix: std::array::from_fn(|row| {
                std::array::from_fn(|col| inverse[col * 4 + row])
            }),
            flat_inv_matrix: inverse,
            half_extents: primitive.half_extents.map(f64::from),
            bbox_center: raw.prims[0].bbox_center,
            bbox_min: None,
            bbox_max: None,
            min_scale: f64::from(primitive.min_scale),
            rounding: f64::from(primitive.rounding),
            profile: f64::from(primitive.profile),
            chamfer_smooth: f64::from(primitive.chamfer_smooth),
            bevel: f64::from(primitive.bevel),
            bevel_profile: f64::from(primitive.bevel_profile),
            bevel_chamfer_smooth: f64::from(primitive.bevel_chamfer_smooth),
            taper: f64::from(primitive.taper),
            shape_param: f64::from(primitive.shape_param),
            known_empty: false,
        };
        let checked_profile = prepared.checked_profiles().first().cloned().flatten();
        let mut inputs = CpuInputs::default();
        if !prepared.checked_curves().is_empty() {
            inputs.curves = CurveInputs::Overrides(prepared.canonical_curve_rows());
        }
        for asset in &self.assets {
            inputs.mesh_grids.insert(asset.hash, asset.samples.as_ref());
        }
        let compiled = prepared.compile(inputs)?;
        if let Some([minimum, maximum]) = compiled.bounds {
            spatial.bbox_min = Some(minimum);
            spatial.bbox_max = Some(maximum);
        } else {
            spatial.known_empty = true;
        }
        Ok(PreparedSource {
            compiled,
            spatial,
            checked_profile,
        })
    }
}
