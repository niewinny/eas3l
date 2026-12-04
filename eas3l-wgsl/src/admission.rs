//! Finite-domain admission for the new field-tape operations.
//!
//! This certificate covers GPU factor/correction arithmetic in the supplied
//! query domain. It is deliberately distinct from unbounded CPU exact queries.
//! The immutable borrow prevents a caller from editing an admitted tape.

use crate::encode::{chain_flat_bytes, chain_flat_bytes_with_profiles, ChainFlatBytes};
use crate::profile::ProfileRowsReceipt;
use crate::source::FieldAxes;
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_model::layout::ScopeSlot;
use eas3l_schema::opcodes::*;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

mod operations;
pub mod payload;
mod primitive;
mod profile;
mod warps;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderDomain {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl RenderDomain {
    pub fn contains(self, query: Self) -> bool {
        (0..3).all(|i| {
            self.min[i].is_finite()
                && self.max[i].is_finite()
                && query.min[i].is_finite()
                && query.max[i].is_finite()
                && self.min[i] <= query.min[i]
                && query.min[i] <= query.max[i]
                && query.max[i] <= self.max[i]
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTapeErrorKind {
    InvalidTape,
    UnsupportedTape,
    NumericDomain,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuTapeError {
    pub kind: GpuTapeErrorKind,
    pub instruction: Option<usize>,
    pub message: String,
}

impl GpuTapeError {
    pub fn code(&self) -> &'static str {
        match self.kind {
            GpuTapeErrorKind::InvalidTape => "INVALID_GPU_TAPE",
            GpuTapeErrorKind::UnsupportedTape => "UNSUPPORTED_GPU_TAPE",
            GpuTapeErrorKind::NumericDomain => "UNREPRESENTABLE_GPU_DOMAIN",
        }
    }
}

impl fmt::Display for GpuTapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(at) = self.instruction {
            write!(f, "instruction {at}: ")?;
        }
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for GpuTapeError {}

#[derive(Debug)]
pub struct FieldTapeAdmission<'a> {
    chain: &'a ChainIR,
    domain: RenderDomain,
    axes: FieldAxes,
    minimum_factor: f32,
    maximum_residual: f64,
    required_registers: u32,
    required_points: u32,
    required_rail_capacity: u32,
}

impl<'a> FieldTapeAdmission<'a> {
    pub fn chain(&self) -> &'a ChainIR {
        self.chain
    }

    pub fn domain(&self) -> RenderDomain {
        self.domain
    }

    pub fn axes(&self) -> FieldAxes {
        self.axes
    }

    pub fn minimum_factor(&self) -> f32 {
        self.minimum_factor
    }

    pub fn maximum_residual(&self) -> f64 {
        self.maximum_residual
    }

    pub fn required_registers(&self) -> u32 {
        self.required_registers
    }

    pub fn required_points(&self) -> u32 {
        self.required_points
    }
    pub fn required_rail_capacity(&self) -> u32 {
        self.required_rail_capacity
    }
    pub fn verify_rail_capacity(&self, capacity: u32) -> Result<(), GpuTapeError> {
        if capacity < self.required_rail_capacity {
            return Err(GpuTapeError {
                kind: GpuTapeErrorKind::UnsupportedTape,
                instruction: None,
                message: format!(
                    "field requires Rail walk capacity{} but selected source provides{capacity}",
                    self.required_rail_capacity
                ),
            });
        }
        Ok(())
    }
}

/// A renderer/query host can retain this receipt without copying source rows.
/// Editing another Arc through make_mut preserves this admitted snapshot.
#[derive(Clone, Debug)]
pub struct OwnedFieldTapeAdmission {
    chain: Arc<ChainIR>,
    resources: Arc<[payload::QuantizedGridProof]>,
    profile_rows: Option<Arc<ProfileRowsReceipt>>,
    domain: RenderDomain,
    axes: FieldAxes,
    minimum_factor: f32,
    maximum_residual: f64,
    required_registers: u32,
    required_points: u32,
    required_rail_capacity: u32,
    domain_unproved: bool,
}

impl OwnedFieldTapeAdmission {
    pub fn chain_arc(&self) -> &Arc<ChainIR> {
        &self.chain
    }

    /// Extend the query proof using the same field and inspected resources.
    /// No scalar-grid payload is retained or scanned again, and the profile
    /// rows already encoded for this exact chain are reused rather than rebuilt.
    pub fn for_domain(&self, domain: RenderDomain) -> Result<Self, GpuTapeError> {
        admit_owned_field_tape_with_rows(
            self.chain.clone(),
            domain,
            self.resources.clone(),
            self.profile_rows.clone(),
        )
    }

    /// The same field and receipts over a domain the arithmetic proof could not
    /// certify. The tape itself was still validated, so a host may render it.
    pub fn with_unproved_domain(&self, domain: RenderDomain) -> Self {
        Self {
            domain,
            domain_unproved: true,
            ..self.clone()
        }
    }

    /// Whether this receipt's domain went past what the proof could certify.
    pub fn domain_unproved(&self) -> bool {
        self.domain_unproved
    }

    /// The immutable rows and owner ranges of this exact chain, when it has any
    /// emitted profile instruction.
    pub fn profile_rows(&self) -> Option<&Arc<ProfileRowsReceipt>> {
        self.profile_rows.as_ref()
    }

    /// Curve-stream records this admission publishes. Allocation, clean-skip
    /// and the byte encoder must all read the same count.
    pub fn curve_row_count(&self) -> u32 {
        match &self.profile_rows {
            Some(rows) => rows.combined_row_count(),
            None => self.chain.curve_verts.len() as u32,
        }
    }

    /// The final field streams of this exact chain, with profile owners
    /// pointing at their row ranges. The chain's own primitive records are
    /// never edited; that is why this reads the receipt and not `PrimIR`.
    pub fn flat_bytes(&self, mesh_slots: &HashMap<u64, u32>) -> ChainFlatBytes {
        match &self.profile_rows {
            Some(rows) => chain_flat_bytes_with_profiles(rows, mesh_slots),
            None => chain_flat_bytes(&self.chain, mesh_slots),
        }
    }

    pub fn view(&self) -> FieldTapeAdmission<'_> {
        FieldTapeAdmission {
            chain: &self.chain,
            domain: self.domain,
            axes: self.axes,
            minimum_factor: self.minimum_factor,
            maximum_residual: self.maximum_residual,
            required_registers: self.required_registers,
            required_points: self.required_points,
            required_rail_capacity: self.required_rail_capacity,
        }
    }
}

pub fn admit_owned_field_tape_with_resources(
    chain: Arc<ChainIR>,
    domain: RenderDomain,
    resources: Arc<[payload::QuantizedGridProof]>,
) -> Result<OwnedFieldTapeAdmission, GpuTapeError> {
    let profile_rows = crate::profile::prepare_profile_rows(chain.clone())?;
    admit_owned_field_tape_with_rows(chain, domain, resources, profile_rows)
}

fn admit_owned_field_tape_with_rows(
    chain: Arc<ChainIR>,
    domain: RenderDomain,
    resources: Arc<[payload::QuantizedGridProof]>,
    profile_rows: Option<Arc<ProfileRowsReceipt>>,
) -> Result<OwnedFieldTapeAdmission, GpuTapeError> {
    let proof = admit_field_tape_with_resources(&chain, domain, &resources)?;
    let required_rail_capacity = proof.required_rail_capacity;
    let (axes, minimum_factor, maximum_residual, required_registers, required_points) = (
        proof.axes,
        proof.minimum_factor,
        proof.maximum_residual,
        proof.required_registers,
        proof.required_points,
    );
    Ok(OwnedFieldTapeAdmission {
        chain,
        resources,
        profile_rows,
        domain,
        axes,
        minimum_factor,
        maximum_residual,
        required_registers,
        required_points,
        required_rail_capacity,
        domain_unproved: false,
    })
}

/// A valid field whose arithmetic the proof could not certify over any domain the
/// host asked for. Everything about the tape, its resources and its rows is checked
/// exactly as in [`admit_owned_field_tape_with_resources`]; only the per-query
/// bounds are not, so its `minimum_factor` and `maximum_residual` carry no claim.
pub fn admit_owned_field_tape_unproved(
    chain: Arc<ChainIR>,
    domain: RenderDomain,
    resources: Arc<[payload::QuantizedGridProof]>,
) -> Result<OwnedFieldTapeAdmission, GpuTapeError> {
    let profile_rows = crate::profile::prepare_profile_rows(chain.clone())?;
    let (axes, required_registers, required_points) = admit_tape_structure(&chain, &resources)?;
    let required_rail_capacity = payload::required_rail_capacity(&chain)?;
    Ok(OwnedFieldTapeAdmission {
        chain,
        resources,
        profile_rows,
        domain,
        axes,
        minimum_factor: 0.0,
        maximum_residual: 0.0,
        required_registers,
        required_points,
        required_rail_capacity,
        domain_unproved: true,
    })
}

fn numeric(at: usize, message: impl Into<String>) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::NumericDomain,
        instruction: Some(at),
        message: message.into(),
    }
}

fn scalar_bound(value: f64, at: usize, label: &str) -> Result<f64, GpuTapeError> {
    // Reserve room for elementary sums/products and backend contraction.
    if !value.is_finite() || value < 0.0 || value > f64::from(f32::MAX) / 1024.0 {
        return Err(numeric(
            at,
            format!("{label} has no finite f32 range proof"),
        ));
    }
    Ok(rounded_bound(value))
}

fn point_bound(value: [f64; 3], at: usize) -> Result<[f64; 3], GpuTapeError> {
    scalar_bound(value.iter().map(|x| x * x).sum(), at, "point squared norm")?;
    Ok(value)
}

fn rounded_bound(value: f64) -> f64 {
    value * (1.0 + 32.0 * f64::from(f32::EPSILON)) + 16.0 * f64::from(f32::MIN_POSITIVE)
}

/// The encoded mat4 applied to the current point before a primitive reads it.
fn owner_local_bound(
    primitive: &PrimIR,
    absolute: [f64; 3],
    at: usize,
) -> Result<[f64; 3], GpuTapeError> {
    let local = std::array::from_fn(|r| {
        rounded_bound(
            f64::from(primitive.inv_matrix[12 + r]).abs()
                + (0..3)
                    .map(|c| f64::from(primitive.inv_matrix[c * 4 + r]).abs() * absolute[c])
                    .sum::<f64>(),
        )
    });
    point_bound(local, at)
}

fn local_bound(p: [f64; 3], slot: &ScopeSlot, at: usize) -> Result<[f64; 3], GpuTapeError> {
    let rel: [f64; 3] = std::array::from_fn(|i| p[i] + f64::from(slot.origin[i]).abs());
    point_bound(
        [slot.axis_x, slot.axis_y, slot.axis_z]
            .map(|axis| rounded_bound((0..3).map(|i| rel[i] * f64::from(axis[i]).abs()).sum())),
        at,
    )
}

fn world_bound(q: [f64; 3], slot: &ScopeSlot, at: usize) -> Result<[f64; 3], GpuTapeError> {
    point_bound(
        std::array::from_fn(|i| {
            rounded_bound(
                f64::from(slot.origin[i]).abs()
                    + q[0] * f64::from(slot.axis_x[i]).abs()
                    + q[1] * f64::from(slot.axis_y[i]).abs()
                    + q[2] * f64::from(slot.axis_z[i]).abs(),
            )
        }),
        at,
    )
}

fn factor_bound(value: f32, at: usize) -> Result<f64, GpuTapeError> {
    if !value.is_finite() || !(f32::MIN_POSITIVE..=1.0).contains(&value) {
        return Err(numeric(
            at,
            "factor may be zero, subnormal or nonfinite on the GPU",
        ));
    }
    if value == 1.0 {
        return Ok(1.0);
    }
    let lower = value.next_down();
    if lower < f32::MIN_POSITIVE {
        return Err(numeric(at, "factor has no normal-f32 lower bound"));
    }
    Ok(f64::from(lower))
}

/// f32 mirror of WGSL `deformW` for Twist and Bend (`mirror.wgsl`): `reach` is
/// the content's largest distance from the deform axis, read from the op's
/// `aux1`; zero keeps the older `1 / (1 + |k|)`. The twist arm takes two square
/// roots on the GPU, so its bound gives up eight ulps before `factor_bound`
/// gives up one more.
fn deform_factor(twist: bool, strength: f32, reach: f32) -> f32 {
    let k = strength.abs();
    if reach.is_nan() || reach <= 0.0 {
        return 1.0 / (1.0 + k);
    }
    let m = k * reach;
    if twist {
        (1.0 / (1.0 + 0.5 * m * m + m * (1.0 + 0.25 * m * m).sqrt()).sqrt())
            * (1.0 - 8.0 * f32::EPSILON)
    } else {
        1.0 / (1.0 + m)
    }
}

fn product_bound(a: f64, b: f64, at: usize) -> Result<f64, GpuTapeError> {
    if a == 1.0 {
        return Ok(b);
    }
    if b == 1.0 {
        return Ok(a);
    }
    factor_bound((a * b) as f32, at)
}

#[derive(Clone, Copy)]
struct PointProof {
    absolute: [f64; 3],
    factor: f64,
    safety: f64,
}

#[derive(Clone, Copy)]
struct ValueProof {
    factor: f64,
    safety: f64,
    magnitude: f64,
}

fn lattice_bound(
    point: [f64; 3],
    head: &ScopeSlot,
    payload: &[ScopeSlot],
    at: usize,
) -> Result<([f64; 3], f64), GpuTapeError> {
    let axes = [head.axis_x, head.axis_y, head.axis_z];
    let mut rows = [0.0; 3];
    for (i, row) in axes.iter().enumerate() {
        let square: f64 = row[..3].iter().map(|x| f64::from(*x).powi(2)).sum();
        if square < 1e-24 || !square.is_finite() {
            return Err(numeric(
                at,
                "lattice cage frame cannot be decoded as finite f32",
            ));
        }
        scalar_bound(square, at, "lattice cage row norm")?;
        rows[i] = square.sqrt();
    }
    let control_displacement = payload
        .iter()
        .flat_map(|s| [s.origin, s.axis_x, s.axis_y, s.axis_z])
        .flat_map(|lane| lane.into_iter().take(3))
        .map(|x| f64::from(x).abs())
        .fold(0.0, f64::max);
    let band = f64::from(head.blend_radius.max(0.0));
    // Linear/B-spline basis L1=1. For Cardinal/Catmull the negative weights
    // sum to -fc*t*(1-t), so L1 <= 1+fc/2 <= 1.355. Use 1.36 per axis and
    // a Euclidean component bound: sqrt(3)*1.36^3 < 4.5.
    let displacement = scalar_bound(4.5 * control_displacement, at, "lattice displacement")?;
    let residual = displacement.max(band);
    let dimensions = head.flags as u32;
    let count = [
        dimensions & 255,
        (dimensions >> 8) & 255,
        (dimensions >> 16) & 255,
    ];
    let n = f64::from(count.into_iter().max().unwrap_or(1));
    let falloff = if band == 0.0 {
        0.0
    } else {
        if !(1.0_f32 / band as f32).is_finite() {
            return Err(numeric(at, "lattice falloff reciprocal is nonfinite"));
        }
        16.0 / band
    };
    // Derivative basis L1 <= 4.5, hence each tensor derivative L1 is below
    // 4.5*1.36^2 < 8.4. Sum over the three cage rows and leave rounding room.
    let row_sum: f64 = rows.into_iter().sum();
    let jacobian = scalar_bound(
        rounded_bound(1.0 + 9.0 * control_displacement * n * row_sum + displacement * falloff),
        at,
        "lattice Jacobian",
    )?;
    scalar_bound(6.0 * jacobian.powi(3), at, "lattice determinant")?;
    // Inversion is entered only for |det| >= 1e-4. Its adjugate has two
    // products per lane, so this also bounds every candidate Newton step.
    let inverse = scalar_bound(20_000.0 * jacobian.powi(2), at, "lattice inverse")?;
    scalar_bound(9.0 * inverse.powi(2), at, "lattice inverse norm")?;
    let cage_coordinates = local_bound(point, head, at)?;
    // ffdWarp can execute BOTH seeds before choosing its winner. Bound the
    // displaced rest-cage seed's initial residual independently; bounding
    // only the eventually selected residual leaves the discarded Newton
    // run's inverse/line-search arithmetic outside the certificate.
    let seed_offset = std::array::from_fn(|i| rounded_bound((0.5 + cage_coordinates[i]) / rows[i]));
    let _ = point_bound(seed_offset, at)?;
    let run_residual = scalar_bound(
        rounded_bound(seed_offset.into_iter().sum::<f64>() + displacement).max(displacement),
        at,
        "lattice second-seed residual",
    )?;
    let maximum = point.into_iter().fold(0.0, f64::max);
    // Each accepted iterate reduces its own seed residual. W(x)=x+D(x),
    // |D(x)|<=displacement, bounds that iterate; trial Newton steps are
    // bounded by three inverse-matrix lanes times that run's residual.
    let iterate = rounded_bound(maximum + displacement + run_residual);
    let candidate = rounded_bound(iterate + 3.0 * inverse * run_residual);
    let _ = point_bound([candidate; 3], at)?;
    let _ = local_bound([candidate; 3], head, at)?;
    // Accepted Newton iterates never increase their seed residual. The plain
    // seed starts at p; even the selected second seed satisfies either the
    // plain residual or the band-relative convergence threshold. Since
    // W(x)=x+bounded displacement, accepted x stays in this enlarged box.
    Ok((
        point_bound(
            point.map(|x| rounded_bound(x + 2.0 * displacement + band)),
            at,
        )?,
        residual,
    ))
}

/// Validate the shared dataflow contract and prove normal finite GPU factors
/// and correction division for every point in this explicit finite domain.
/// With no resources it refuses sampled grids: a host binding actual mesh
/// resources supplies their exact finite-quantized receipts here.
pub fn admit_field_tape_with_resources<'a>(
    chain: &'a ChainIR,
    domain: RenderDomain,
    resources: &[payload::QuantizedGridProof],
) -> Result<FieldTapeAdmission<'a>, GpuTapeError> {
    let (axes, required_registers, required_points) = admit_tape_structure(chain, resources)?;
    let absolute = std::array::from_fn(|i| domain.min[i].abs().max(domain.max[i].abs()));
    if domain
        .min
        .into_iter()
        .chain(domain.max)
        .any(|v| !v.is_finite())
        || (0..3).any(|i| domain.min[i] > domain.max[i])
    {
        return Err(numeric(0, "render domain must be finite and ordered"));
    }
    prove_field_domain(
        chain,
        domain,
        absolute,
        axes,
        required_registers,
        required_points,
    )
}

/// What holds of a tape at every query: it is valid, its stacks fit, its payloads
/// are finite and its resources are the ones it names. Returns the axes and the
/// register and point stack sizes the tape needs.
fn admit_tape_structure(
    chain: &ChainIR,
    resources: &[payload::QuantizedGridProof],
) -> Result<(FieldAxes, u32, u32), GpuTapeError> {
    eas3l_compile::cpu::validate_compiled_tape(chain).map_err(|error| GpuTapeError {
        kind: GpuTapeErrorKind::InvalidTape,
        instruction: None,
        message: error.to_string(),
    })?;
    let axes = FieldAxes::from_instructions(&chain.instructions);
    let required_registers = chain
        .instructions
        .iter()
        .flat_map(|ins| [ins.dst, ins.src_a, ins.src_b])
        .max()
        .map_or(1, |index| index as u32 + 1);
    let mut depth = 1_u32;
    let mut required_points = depth;
    for ins in &chain.instructions {
        match ins.op_type as u32 {
            OP_FRAME_ENTER | OP_PUSH_POINT => {
                depth += 1;
                required_points = required_points.max(depth);
            }
            OP_FRAME_EXIT | OP_POP_POINT => depth -= 1,
            _ => {}
        }
    }
    let selector_registers = chain
        .instructions
        .iter()
        .filter(|ins| ins.op_type == OP_SMOOTH_UNION_N as i32)
        .flat_map(|ins| {
            (0..ins.idx as usize).map(move |i| {
                let word = if i < 8 { ins.pad0 } else { ins._pad1 } as u32;
                ((word >> (4 * (i % 8))) & 15) + 1
            })
        })
        .max()
        .unwrap_or(1);
    let required_registers = required_registers.max(selector_registers);
    if required_registers > 16
        || required_points > 16
        || chain.reg_peak < required_registers
        || chain.reg_peak > 16
        || chain.pt_peak < required_points
        || chain.pt_peak > 16
    {
        return Err(GpuTapeError {
            kind: GpuTapeErrorKind::InvalidTape,
            instruction: None,
            message: "reported register/point requirements do not cover the actual tape".into(),
        });
    }
    for primitive in &chain.prims {
        if primitive.prim_type == eas3l_schema::primitives::PRIM_MESH {
            let grid = &primitive.grid;
            let proof = resources
                .iter()
                .find(|proof| {
                    proof.descriptor_matches(grid.hash, grid.dims, grid.origin, grid.spacing)
                })
                .ok_or_else(|| GpuTapeError {
                    kind: GpuTapeErrorKind::UnsupportedTape,
                    instruction: None,
                    message: "mesh primitive has no exact finite quantized-grid receipt".into(),
                })?;
            proof.validate_sampler_descriptor(0)?;
        }
        if primitive
            .inv_matrix
            .into_iter()
            .chain(primitive.half_extents)
            .chain(primitive.material_color)
            .chain([
                primitive.min_scale,
                primitive.rounding,
                primitive.profile,
                primitive.chamfer_smooth,
                primitive.shape_param,
                primitive.bevel,
                primitive.bevel_profile,
                primitive.bevel_chamfer_smooth,
                primitive.taper,
                primitive.material_blend,
                primitive.material_mix,
            ])
            .any(|value| !value.is_finite())
            || primitive.half_extents.into_iter().any(|value| value < 0.0)
            || primitive.min_scale < 0.0
        {
            return Err(GpuTapeError {
                kind: GpuTapeErrorKind::InvalidTape,
                instruction: None,
                message: "primitive payload must be finite with nonnegative dimensions/scale"
                    .into(),
            });
        }
        let _ = point_bound(primitive.half_extents.map(f64::from), 0)?;
        // OWNER's inverse-transpose normal and SHADE's primitive gradient
        // share this encoded linear map. A finite point transform alone
        // does not prove their squared-length normalization remains finite.
        for column in 0..3 {
            let _ = point_bound(
                std::array::from_fn(|row| f64::from(primitive.inv_matrix[column * 4 + row]).abs()),
                0,
            )?;
        }
        for value in primitive.material_color {
            scalar_bound(
                32.0 * f64::from(value).abs(),
                0,
                "material color sum/interpolation",
            )?;
        }
        scalar_bound(
            f64::from(primitive.material_blend).abs(),
            0,
            "material reach",
        )?;
    }
    for row in &chain.curve_verts {
        if row.data.into_iter().any(|value| !value.is_finite()) {
            return Err(GpuTapeError {
                kind: GpuTapeErrorKind::InvalidTape,
                instruction: None,
                message: "curve rows must be finite".into(),
            });
        }
    }
    Ok((axes, required_registers, required_points))
}

/// The per-query arithmetic over `domain`, conservatively from coordinate bounds.
fn prove_field_domain(
    chain: &ChainIR,
    domain: RenderDomain,
    absolute: [f64; 3],
    axes: FieldAxes,
    required_registers: u32,
    required_points: u32,
) -> Result<FieldTapeAdmission<'_>, GpuTapeError> {
    prove_mix_overlay(chain, absolute)?;
    let mut points = vec![PointProof {
        absolute: point_bound(absolute, 0)?,
        factor: 1.0,
        safety: 1.0,
    }];
    let mut saved_bias = Vec::new();
    let mut bias = 0.0;
    let mut maximum_residual: f64 = 0.0;
    let mut minimum_factor: f64 = 1.0;
    let mut result_register = 0;
    let mut values = [ValueProof {
        factor: 1.0,
        safety: 1.0,
        magnitude: 0.0,
    }; 16];
    for (at, ins) in chain.instructions.iter().enumerate() {
        let op = ins.op_type as u32;
        let top = *points
            .last()
            .expect("shared dataflow validator admitted root");
        let slot = || &chain.mirror_slots[ins.idx as usize];
        match op {
            OP_FRAME_ENTER => {
                // Shared structural admission bounds each encoded Gram lane
                // within16eps of identity. The shader's Gershgorin margin,
                // reciprocal and next-down stay above this conservative floor.
                let frame_safety = f64::from(1.0 - 64.0 * f32::EPSILON);
                points.push(PointProof {
                    absolute: local_bound(top.absolute, slot(), at)?,
                    factor: 1.0,
                    safety: product_bound(top.safety, frame_safety, at)?,
                });
                saved_bias.push(bias);
                bias = 0.0;
            }
            OP_FRAME_EXIT => {
                let child = values[ins.src_a as usize];
                scalar_bound(bias / child.factor, at, "child residual correction")?;
                values[ins.dst as usize].magnitude = scalar_bound(
                    child.magnitude + bias / child.factor,
                    at,
                    "corrected child value",
                )?;
                points.pop();
                let parent = points.last().expect("validated frame parent");
                values[ins.dst as usize].factor = product_bound(parent.factor, child.factor, at)?;
                values[ins.dst as usize].safety = child.safety;
                bias = saved_bias.pop().expect("validated saved frame context");
            }
            OP_PUSH_POINT => points.push(top),
            OP_POP_POINT => {
                points.pop();
            }
            OP_EVAL_PRIM => {
                let primitive = &chain.prims[ins.idx as usize];
                let local = owner_local_bound(primitive, top.absolute, at)?;
                values[ins.dst as usize].factor = top.factor;
                values[ins.dst as usize].safety = top.safety;
                values[ins.dst as usize].magnitude =
                    primitive::magnitude(chain, primitive, local, ins, at)?;
            }
            OP_PROFILE_LEAF => {
                let owner = ins.idx as usize;
                let local = owner_local_bound(&chain.prims[owner], top.absolute, at)?;
                values[ins.dst as usize] = ValueProof {
                    factor: top.factor,
                    safety: top.safety,
                    magnitude: profile::leaf(chain, owner, ins.pad0 as usize, local, at)?,
                };
            }
            OP_PROFILE_COMBINE => {
                let a = values[ins.src_a as usize];
                let b = values[ins.src_b as usize];
                values[ins.dst as usize] = ValueProof {
                    factor: a.factor.min(b.factor),
                    safety: a.safety.min(b.safety),
                    magnitude: profile::combine(a.magnitude, b.magnitude, ins.blend, at)?,
                };
            }
            OP_PROFILE_LIFT => {
                let owner = ins.idx as usize;
                let primitive = &chain.prims[owner];
                let local = owner_local_bound(primitive, top.absolute, at)?;
                let phi = values[ins.src_a as usize].magnitude;
                values[ins.dst as usize] = ValueProof {
                    factor: top.factor,
                    safety: top.safety,
                    magnitude: profile::lift(chain, owner, primitive, phi, local, at)?,
                };
            }
            OP_SMOOTH_UNION_N => {
                let count = ins.idx as usize;
                let smoothing = count >= 2 && ins.blend >= f32::from_bits(0x38d1_b717);
                if smoothing {
                    scalar_bound(
                        f64::from(ins.blend).powi(2) * count as f64 * 4.0,
                        at,
                        "N-way projection squared width",
                    )?;
                }
                let mut factor: f64 = 1.0;
                let mut safety: f64 = 1.0;
                let mut magnitude: f64 = 0.0;
                for i in 0..count {
                    let word = if i < 8 { ins.pad0 } else { ins._pad1 } as u32;
                    let source = values[((word >> (4 * (i % 8))) & 15) as usize];
                    factor = factor.min(source.factor);
                    safety = safety.min(source.safety);
                    magnitude = magnitude.max(source.magnitude);
                }
                values[ins.dst as usize].factor = factor;
                values[ins.dst as usize].safety = safety;
                values[ins.dst as usize].magnitude = scalar_bound(
                    magnitude + if smoothing { f64::from(ins.blend) } else { 0.0 },
                    at,
                    "N-way field magnitude",
                )?;
            }
            OP_MIRROR => {
                let s = slot();
                let local =
                    local_bound(top.absolute, s, at)?.map(|v| v + f64::from(s.blend_radius).abs());
                points.last_mut().unwrap().absolute = world_bound(local, s, at)?;
            }
            OP_TWIST | OP_BEND | OP_REVOLVE | OP_ELONGATE => {
                let s = slot();
                let mut local = local_bound(top.absolute, s, at)?;
                let norm = local.iter().map(|x| x * x).sum::<f64>().sqrt();
                let factor = if op == OP_TWIST || op == OP_BEND {
                    let angle_coordinate = if op == OP_BEND && s.flip_flags & 1 != 0 {
                        // The angle reads clamp(q[axis],lo,hi), so a far
                        // limit can dominate even a point at the origin.
                        norm.max(f64::from(s.origin[3]).abs())
                            .max(f64::from(f32::from_bits(s._pad5 as u32)).abs())
                    } else {
                        norm
                    };
                    scalar_bound(
                        angle_coordinate * f64::from(s.blend_radius).abs(),
                        at,
                        "deformation angle",
                    )?;
                    local = [norm; 3];
                    deform_factor(op == OP_TWIST, s.blend_radius, ins.aux1)
                } else if op == OP_ELONGATE {
                    local = [rounded_bound((norm + f64::from(s.blend_radius).abs()) * 10_000.0); 3];
                    if s.blend_radius > 0.0 && s.origin[3] > 0.0 {
                        s.origin[3].min(1.0) / (1.0 + (s.origin[3] - 1.0).abs())
                    } else {
                        1.0
                    }
                } else {
                    local = [norm + f64::from(s.blend_radius).abs(); 3];
                    1.0
                };
                let state = points.last_mut().unwrap();
                state.absolute = world_bound(local, s, at)?;
                state.factor = product_bound(top.factor, factor_bound(factor, at)?, at)?;
            }
            OP_TAPER if ins.aux1 <= 0.5 => {
                let s = slot();
                let width = f32::from_bits(s._pad5 as u32) - s.origin[3];
                let radius = f32::from_bits(s.flip_flags as u32);
                if !width.is_finite() || !radius.is_finite() {
                    return Err(numeric(at, "Taper encoded width/radius is nonfinite"));
                }
                if s.blend_radius != 0.0 && width > 1e-9 && radius > 0.0 {
                    let amount = s.blend_radius.clamp(-1.0, 0.99);
                    let factor = 1.0_f32.min(1.0 - amount) / (1.0 + amount.abs() * radius / width);
                    let local = local_bound(top.absolute, s, at)?.map(|v| v * 101.0);
                    let state = points.last_mut().unwrap();
                    state.absolute = world_bound(local, s, at)?;
                    state.factor = product_bound(top.factor, factor_bound(factor, at)?, at)?;
                }
            }
            OP_LATTICE => {
                let start = ins.pad0 as usize;
                let end = start + (ins.aux1 as usize).div_ceil(4);
                let (absolute, residual) =
                    lattice_bound(top.absolute, slot(), &chain.mirror_slots[start..end], at)?;
                let state = points.last_mut().unwrap();
                state.absolute = absolute;
                state.factor = product_bound(top.factor, factor_bound(0.05, at)?, at)?;
                bias = rounded_bound(bias + residual);
                maximum_residual = maximum_residual.max(bias);
                scalar_bound(bias / state.factor, at, "lattice residual correction")?;
            }
            OP_CURVE_SWEEP | OP_LOFT_COLLAPSE => {
                let s = slot();
                let absolute = if op == OP_CURVE_SWEEP {
                    let start = ins.pad0 as usize;
                    warps::sweep(
                        top.absolute,
                        s,
                        &chain.mirror_slots[start..start + ins.aux1 as usize],
                        at,
                    )?
                } else {
                    warps::loft_collapse(
                        top.absolute,
                        s,
                        &chain.mirror_slots[ins.pad0 as usize],
                        ins.aux1 > 0.5,
                        at,
                    )?
                };
                let state = points.last_mut().unwrap();
                state.absolute = absolute;
                if op == OP_CURVE_SWEEP {
                    state.factor = product_bound(top.factor, factor_bound(0.7, at)?, at)?;
                }
            }
            OP_HARD_BOOLEAN | OP_BOOLEAN | OP_EMBOSS | OP_CARVE | OP_LOFT => {
                let a = values[ins.src_a as usize];
                let b = values[ins.src_b as usize];
                if op == OP_BOOLEAN && ins.aux1 >= 0.0 {
                    scalar_bound(
                        f64::from(ins.blend).abs() * f64::from(ins.aux1),
                        at,
                        "Boolean material width product",
                    )?;
                }
                let mut factor = a.factor.min(b.factor);
                if op == OP_LOFT {
                    factor = product_bound(factor, factor_bound(0.7, at)?, at)?;
                }
                values[ins.dst as usize].factor = factor;
                values[ins.dst as usize].safety = a.safety.min(b.safety);
                values[ins.dst as usize].magnitude = match op {
                    OP_HARD_BOOLEAN => a.magnitude.max(b.magnitude),
                    OP_BOOLEAN => operations::combine(
                        a.magnitude,
                        b.magnitude,
                        ins.blend,
                        ins.profile,
                        ins.smooth,
                        at,
                    )?,
                    OP_CARVE => operations::combine(
                        a.magnitude,
                        scalar_bound(
                            b.magnitude + f64::from(ins.aux2).abs(),
                            at,
                            "Carve shifted operand",
                        )?,
                        ins.blend,
                        ins.profile,
                        ins.smooth,
                        at,
                    )?,
                    OP_EMBOSS if ins.blend == 0.0 => a.magnitude,
                    OP_EMBOSS => {
                        let shifted = scalar_bound(
                            a.magnitude + f64::from(ins.blend).abs(),
                            at,
                            "Emboss depth shift",
                        )?;
                        let inner = operations::combine(
                            shifted,
                            b.magnitude,
                            ins.aux1,
                            ins.pad0 as f32,
                            ins.aux2,
                            at,
                        )?;
                        operations::combine(
                            a.magnitude,
                            inner,
                            ins.profile,
                            ins.idx as f32,
                            ins.smooth,
                            at,
                        )?
                    }
                    OP_LOFT => warps::loft_scalar(
                        top.absolute,
                        slot(),
                        &chain.mirror_slots[ins.pad0 as usize],
                        a.magnitude,
                        b.magnitude,
                        at,
                    )?,
                    _ => unreachable!("matched scalar binary family"),
                };
            }
            OP_SOLIDIFY => {
                values[ins.dst as usize] = values[ins.src_a as usize];
                values[ins.dst as usize].safety = values[ins.dst as usize].safety.min(top.safety);
                let magnitude = values[ins.dst as usize].magnitude;
                values[ins.dst as usize].magnitude = scalar_bound(
                    magnitude + f64::from(ins.blend).abs(),
                    at,
                    "unary field magnitude",
                )?;
            }
            OP_SWEEP_CAP => {
                let source = values[ins.src_a as usize];
                let start = ins.idx as usize;
                let magnitude = warps::sweep_cap(
                    top.absolute,
                    &chain.mirror_slots[start..start + ins.pad0 as usize],
                    source.magnitude,
                    at,
                )?;
                values[ins.dst as usize] = ValueProof {
                    magnitude,
                    safety: source.safety.min(top.safety),
                    ..source
                };
            }
            OP_BISECT | OP_POLYLINE_BISECT => {
                let source = values[ins.src_a as usize];
                let count = if op == OP_BISECT {
                    1
                } else {
                    ins.pad0 as usize
                };
                let mut fence = 0.0_f64;
                for s in &chain.mirror_slots[ins.idx as usize..ins.idx as usize + count] {
                    let plane = scalar_bound(
                        (0..3)
                            .map(|i| {
                                rounded_bound(top.absolute[i] + f64::from(s.origin[i]).abs())
                                    * f64::from(s.axis_z[i]).abs()
                            })
                            .sum(),
                        at,
                        "cut plane dot product",
                    )?;
                    fence = if op == OP_BISECT {
                        plane
                    } else {
                        operations::combine(
                            fence,
                            plane,
                            s.blend_radius,
                            (s.flip_flags & 255) as f32,
                            (s.flip_flags >> 8) as f32 / 4096.0,
                            at,
                        )?
                    };
                }
                values[ins.dst as usize] = ValueProof {
                    factor: source.factor,
                    safety: source.safety.min(top.safety),
                    magnitude: operations::combine(
                        source.magnitude,
                        fence,
                        ins.blend,
                        ins.profile,
                        ins.smooth,
                        at,
                    )?,
                };
            }
            OP_INFILL => {
                let source = values[ins.src_a as usize];
                values[ins.dst as usize].factor = values[ins.src_a as usize].factor.min(top.factor);
                values[ins.dst as usize].safety = values[ins.src_a as usize].safety.min(top.safety);
                let s = slot();
                let _ = local_bound(top.absolute, s, at)?;
                let mut sum_length = 0.0;
                let mut square_sum = 0.0;
                for axis in [s.axis_x, s.axis_y, s.axis_z] {
                    let square = scalar_bound(
                        axis[..3].iter().map(|x| f64::from(*x).powi(2)).sum(),
                        at,
                        "infill axis norm",
                    )?;
                    square_sum += square;
                    sum_length += square.sqrt();
                }
                scalar_bound(square_sum, at, "infill combined squared norm")?;
                scalar_bound(sum_length * 2.0, at, "infill gradient bound")?;
                let nominal = rounded_bound(0.8660254037844386 * square_sum.sqrt());
                let offset = scalar_bound(
                    f64::from(ins.smooth).abs() * nominal,
                    at,
                    "infill offset times nominal",
                )?;
                let wall = scalar_bound(
                    0.5 * f64::from(ins.blend).abs() * nominal,
                    at,
                    "infill wall times nominal",
                )?;
                // The branch executes only above 1e-12. Reserve relative
                // rounding slack on the encoded axes' actual length sum;
                // the threshold remains the lower bound near that branch.
                let denominator = (sum_length * (1.0 - 32.0 * f64::from(f32::EPSILON))).max(1e-12);
                let pattern = scalar_bound(
                    (4.0 + offset + wall) / denominator,
                    at,
                    "infill normalized pattern",
                )?
                .max(1e10);
                values[ins.dst as usize].magnitude = scalar_bound(
                    source.magnitude.max(pattern) + f64::from(ins.profile).abs(),
                    at,
                    "infill field magnitude",
                )?;
            }
            OP_TAPER => {}
            _ => {
                return Err(GpuTapeError {
                    kind: GpuTapeErrorKind::UnsupportedTape,
                    instruction: Some(at),
                    message: "operation has no finite-domain field-tape proof".into(),
                })
            }
        }
        let current = points.last().unwrap();
        minimum_factor = minimum_factor.min(product_bound(current.factor, current.safety, at)?);
        if matches!(
            op,
            OP_EVAL_PRIM
                | OP_PROFILE_LIFT
                | OP_FRAME_EXIT
                | OP_SMOOTH_UNION_N
                | OP_HARD_BOOLEAN
                | OP_BOOLEAN
                | OP_EMBOSS
                | OP_CARVE
                | OP_LOFT
                | OP_SOLIDIFY
                | OP_BISECT
                | OP_POLYLINE_BISECT
                | OP_SWEEP_CAP
                | OP_INFILL
        ) {
            let value = values[ins.dst as usize];
            // Every active blendH/emboss material ramp divides only above
            // its encoded .0001 threshold. Cover the pre-clamp quotient,
            // including large intermediate fields later cancelled by CSG.
            scalar_bound(
                4.0 * value.magnitude / f64::from(eas3l_schema::booleans::HARD_BLEND_FLOOR),
                at,
                "material interpolation quotient",
            )?;
            result_register = ins.dst as usize;
            minimum_factor = minimum_factor.min(product_bound(value.factor, value.safety, at)?);
        }
    }
    // calcNormal's tetrahedral four-tap sum has each component bounded by
    // four scalar magnitudes; length then forms its squared norm. The
    // existing zero/near-zero fallback is retained, but an overflowing
    // positive length must not masquerade as a valid zero normal.
    let normal_component = rounded_bound(8.0 * (values[result_register].magnitude + bias));
    let _ = point_bound(
        [normal_component; 3],
        chain.instructions.len().saturating_sub(1),
    )?;
    Ok(FieldTapeAdmission {
        chain,
        domain,
        axes,
        minimum_factor: minimum_factor as f32,
        maximum_residual,
        required_registers,
        required_points,
        required_rail_capacity: payload::required_rail_capacity(chain)?,
    })
}

/// The external material field is evaluated at the original chain-local
/// point, independently of the geometry tape and its frame stack. It uses
/// evalPrimitive (analytic/default dispatch), not evalBasePrim/curve rows.
fn prove_mix_overlay(chain: &ChainIR, point: [f64; 3]) -> Result<(), GpuTapeError> {
    let Some(mix) = &chain.mix else {
        return Ok(());
    };
    if mix
        .inv_matrix
        .into_iter()
        .chain(mix.half_extents)
        .chain(mix.color)
        .chain([mix.rounding, mix.min_scale, mix.shape_param, mix.smoothness])
        .any(|x| !x.is_finite())
        || mix.half_extents.into_iter().any(|x| x < 0.0)
        || mix.min_scale < 0.0
    {
        return Err(numeric(
            0,
            "external Mix field must have finite nonnegative dimensions/scale",
        ));
    }
    if mix.field_type > i32::MAX as u32 - 128 {
        return Err(numeric(
            0,
            "external Mix type cannot be converted to shader i32",
        ));
    }
    let local = std::array::from_fn(|r| {
        rounded_bound(
            f64::from(mix.inv_matrix[12 + r]).abs()
                + (0..3)
                    .map(|c| f64::from(mix.inv_matrix[c * 4 + r]).abs() * point[c])
                    .sum::<f64>(),
        )
    });
    let _ = point_bound(local, 0)?;
    use eas3l_schema::primitives::*;
    let value = if matches!(
        mix.field_type,
        PRIM_BOX
            | PRIM_SPHERE
            | PRIM_CYLINDER
            | PRIM_CONE
            | PRIM_TORUS
            | PRIM_CAPSULE
            | PRIM_PRISM
            | PRIM_TRAPEZOID
            | PRIM_OBLONG
    ) {
        // Structural validation guarantees a nonempty geometry tape. These
        // assignments cover every lane read by evalPrimitive's analytic arm;
        // material, asset and curve lanes of the template are never read.
        let mut primitive = chain.prims[0].clone();
        primitive.prim_type = mix.field_type;
        primitive.half_extents = mix.half_extents;
        primitive.rounding = mix.rounding;
        primitive.shape_param = mix.shape_param;
        primitive.min_scale = mix.min_scale;
        primitive.profile = 0.0;
        primitive.chamfer_smooth = 0.0;
        primitive.bevel = 0.0;
        primitive.bevel_profile = 0.0;
        primitive.bevel_chamfer_smooth = 0.0;
        primitive.taper = 0.0;
        primitive::magnitude(chain, &primitive, local, &Default::default(), 0)?
    } else {
        scalar_bound(
            1e10 * f64::from(mix.min_scale),
            0,
            "external Mix default field",
        )?
    };
    let width = f64::from(mix.smoothness.max(0.001));
    scalar_bound(2.0 * width, 0, "Mix smoothstep denominator")?;
    scalar_bound(
        (value + width) / (2.0 * width),
        0,
        "Mix smoothstep quotient",
    )?;
    for color in mix.color {
        scalar_bound(4.0 * f64::from(color).abs(), 0, "Mix color interpolation")?;
    }
    Ok(())
}
