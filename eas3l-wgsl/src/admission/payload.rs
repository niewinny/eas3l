//! Range proofs for the payloads read by the field shaders.
//!
//! These are proofs of the encoded rows and descriptor, not geometric bounds
//! inferred from an author's source box. Grid receipts retain metadata only.

use super::{numeric, point_bound, rounded_bound, scalar_bound, GpuTapeError, GpuTapeErrorKind};
use eas3l_compile::ir::{ChainIR, PrimIR};
use eas3l_model::layout::CurveSample;
use eas3l_schema::primitives::*;

fn invalid(at: Option<usize>, message: impl Into<String>) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::InvalidTape,
        instruction: at,
        message: message.into(),
    }
}

fn unsupported(at: usize, message: impl Into<String>) -> GpuTapeError {
    GpuTapeError {
        kind: GpuTapeErrorKind::UnsupportedTape,
        instruction: Some(at),
        message: message.into(),
    }
}

/// Immutable proof of the exact uploaded grid descriptor and finite half
/// samples. It owns no sample buffer and does not imply that a particular
/// query domain, or a flat allocation, is safe for trilinear sampling.
#[derive(Clone, Copy, Debug)]
pub struct QuantizedGridProof {
    hash: u64,
    dims: [u32; 3],
    origin: [f32; 3],
    spacing: f32,
    sample_count: u64,
    fingerprint: u64,
}

impl PartialEq for QuantizedGridProof {
    fn eq(&self, other: &Self) -> bool {
        self.descriptor_matches(other.hash, other.dims, other.origin, other.spacing)
            && self.sample_count == other.sample_count
            && self.fingerprint == other.fingerprint
    }
}

impl Eq for QuantizedGridProof {}

impl QuantizedGridProof {
    /// Inspect the original little-endian f32 bytes in the existing upload
    /// fingerprint pass. NaNs remain NaNs after the shared half conversion;
    /// infinities intentionally retain its established finite-clamp policy.
    pub fn inspect(
        hash: u64,
        dims: [u32; 3],
        origin: [f32; 3],
        spacing: f32,
        f32_le: &[u8],
    ) -> Result<Self, GpuTapeError> {
        let expected = dims
            .iter()
            .try_fold(4usize, |size, dim| size.checked_mul(*dim as usize))
            .ok_or_else(|| invalid(None, "mesh-grid dimensions overflow the payload length"))?;
        if hash == 0 || dims.contains(&0) || f32_le.len() != expected {
            return Err(invalid(
                None,
                "mesh-grid descriptor and payload length disagree",
            ));
        }
        if !spacing.is_finite() || spacing <= 0.0 || origin.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                None,
                "mesh-grid origin and positive spacing must be finite",
            ));
        }

        // The fingerprint is byte-for-byte the pool's original FNV variant:
        // u64 words first, then individual remainder bytes. NaN inspection
        // shares those loaded words rather than rescanning or packing samples.
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        let (words, remainder) = f32_le.as_chunks::<8>();
        for bytes in words {
            let word = u64::from_le_bytes(*bytes);
            if nan_bits(word as u32) || nan_bits((word >> 32) as u32) {
                return Err(invalid(None, "mesh-grid payload contains NaN half samples"));
            }
            fingerprint ^= word;
            fingerprint = fingerprint.wrapping_mul(PRIME);
        }
        if let Some(bytes) = remainder.as_chunks::<4>().0.first() {
            if nan_bits(u32::from_le_bytes(*bytes)) {
                return Err(invalid(None, "mesh-grid payload contains NaN half samples"));
            }
        }
        for byte in remainder {
            fingerprint ^= u64::from(*byte);
            fingerprint = fingerprint.wrapping_mul(PRIME);
        }
        Ok(Self {
            hash,
            dims,
            origin,
            spacing,
            sample_count: (f32_le.len() / 4) as u64,
            fingerprint,
        })
    }

    pub fn hash(&self) -> u64 {
        self.hash
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn sample_count(&self) -> u64 {
        self.sample_count
    }

    /// Exact uploaded metadata, including signed zero. The hash alone is not
    /// a certificate that a candidate references the resident scalar field.
    pub fn descriptor_matches(
        &self,
        hash: u64,
        dims: [u32; 3],
        origin: [f32; 3],
        spacing: f32,
    ) -> bool {
        self.hash == hash
            && self.dims == dims
            && self.origin.map(f32::to_bits) == origin.map(f32::to_bits)
            && self.spacing.to_bits() == spacing.to_bits()
    }

    /// A pool allocation may be flat; the shader's eight-tap sampler may not.
    pub fn validate_sampler_descriptor(&self, at: usize) -> Result<(), GpuTapeError> {
        sampler_limits(self.dims, self.origin, self.spacing, at)?;
        self.validate_addressing(0, at)
    }

    /// Validate the actual sample base of this immutable pool extent. Padding
    /// is excluded; the largest referenced tap is base + count - 1.
    pub fn validate_addressing(&self, base: u64, at: usize) -> Result<(), GpuTapeError> {
        if base
            .checked_add(self.sample_count - 1)
            .is_none_or(|last| last > u64::from(u32::MAX))
        {
            return Err(numeric(at, "mesh-grid sample address exceeds u32"));
        }
        Ok(())
    }
}

fn nan_bits(bits: u32) -> bool {
    bits & 0x7fff_ffff > 0x7f80_0000
}

fn bound(value: f64, at: usize, label: &str) -> Result<f64, GpuTapeError> {
    scalar_bound(rounded_bound(value), at, label)
}

fn norm(absolute: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    point_bound(absolute, at)?;
    bound(
        absolute.into_iter().map(|x| x * x).sum::<f64>().sqrt(),
        at,
        "payload norm",
    )
}

fn scaled(primitive: &PrimIR, value: f64, at: usize) -> Result<f64, GpuTapeError> {
    bound(
        value * f64::from(primitive.min_scale),
        at,
        "payload scaled value",
    )
}

fn sampler_limits(
    dims: [u32; 3],
    origin: [f32; 3],
    spacing: f32,
    at: usize,
) -> Result<([f32; 3], [f32; 3]), GpuTapeError> {
    if dims.iter().any(|&n| n < 2 || n > i32::MAX as u32)
        || !spacing.is_normal()
        || spacing <= 0.0
        || !origin.into_iter().all(f32::is_finite)
    {
        return Err(numeric(
            at,
            "mesh-grid sampler needs finite origin, normal positive spacing and dimensions >=2",
        ));
    }
    let reciprocal = 1.0_f32 / spacing;
    if !reciprocal.is_finite() || reciprocal == 0.0 {
        return Err(numeric(
            at,
            "mesh-grid spacing reciprocal is not representable",
        ));
    }
    let count = dims
        .iter()
        .try_fold(1u64, |n, &dim| n.checked_mul(u64::from(dim)));
    if count.is_none_or(|n| n > u64::from(u32::MAX) + 1) {
        return Err(numeric(at, "mesh-grid trilinear indexing exceeds u32"));
    }
    let lo = origin.map(|x| x + 0.5_f32 * spacing);
    let hi = std::array::from_fn(|i| origin[i] + (dims[i] as f32 - 0.5_f32) * spacing);
    if (0..3).any(|i| !lo[i].is_finite() || !hi[i].is_finite() || lo[i] > hi[i]) {
        return Err(numeric(at, "mesh-grid encoded safe box is not finite"));
    }
    Ok((lo, hi))
}

fn mesh(primitive: &PrimIR, local: [f64; 3], at: usize) -> Result<f64, GpuTapeError> {
    let grid = &primitive.grid;
    let (lo, hi) = sampler_limits(grid.dims, grid.origin, grid.spacing, at)?;
    let safe: [f64; 3] = std::array::from_fn(|i| {
        // Bound the individual encoded multiply/add terms as well as their
        // sum, so cancellation or backend FMA contraction cannot escape it.
        rounded_bound(
            f64::from(grid.origin[i]).abs()
                + (f64::from(grid.dims[i]) + 0.5) * f64::from(grid.spacing),
        )
        .max(f64::from(lo[i]).abs())
        .max(f64::from(hi[i]).abs())
    });
    let relative =
        std::array::from_fn(|i| rounded_bound(safe[i] + f64::from(grid.origin[i]).abs()));
    let vox = relative.map(|x| rounded_bound(x / f64::from(grid.spacing) + 0.5));
    point_bound(vox, at)?;
    if vox.into_iter().any(|x| x > f64::from(i32::MAX) - 1.0) {
        return Err(numeric(at, "mesh-grid voxel conversion exceeds i32"));
    }
    // Every fr is clamped to [0,1]. Three levels of mix each retain a
    // convex combination of finite halves, plus their own arithmetic error.
    let mut border = f64::from(eas3l_schema::grid_f16::MAX);
    for _ in 0..3 {
        border = bound(border, at, "mesh-grid interpolation")?;
    }
    let outside = norm(
        std::array::from_fn(|i| rounded_bound(local[i] + safe[i])),
        at,
    )?;
    // The actual sampler uses sqrt(border^2 + outside^2), not max or sum.
    let squares = bound(
        border * border + outside * outside,
        at,
        "mesh-grid continuation squares",
    )?;
    scaled(primitive, border.max(squares.sqrt()), at)
}

fn rows<'a>(
    chain: &'a ChainIR,
    primitive: &PrimIR,
    at: usize,
) -> Result<&'a [CurveSample], GpuTapeError> {
    let start = primitive.curve_vert_start as usize;
    let end = start
        .checked_add(primitive.curve_vert_count as usize)
        .ok_or_else(|| invalid(Some(at), "curve row range overflows"))?;
    let rows = chain
        .curve_verts
        .get(start..end)
        .ok_or_else(|| invalid(Some(at), "curve row range exceeds the encoded buffer"))?;
    if rows.iter().flat_map(|r| r.data).any(|x| !x.is_finite()) {
        return Err(invalid(Some(at), "curve rows must be finite"));
    }
    Ok(rows)
}

fn screw(
    primitive: &PrimIR,
    local: [f64; 3],
    rows: &[CurveSample],
    at: usize,
) -> Result<f64, GpuTapeError> {
    if rows.is_empty() {
        return scaled(primitive, 1e10, at);
    }
    if rows.len() != 2 {
        return Err(invalid(Some(at), "Screw needs exactly two encoded rows"));
    }
    let a = rows[0].data.map(f64::from);
    let b = rows[1].data.map(f64::from);
    if !(0.0..=2.0).contains(&b[3]) || b[3].fract() != 0.0 {
        return Err(invalid(
            Some(at),
            "Screw profile is not an encoded profile identifier",
        ));
    }
    let radial_length = norm([local[0], local[1], 0.0], at)?;
    // atan2/tau is bounded by 1/2. floor(phase+1/2) is finite; for a
    // finite f32 phase its subtraction has |q| <=1 (including rounding).
    bound(local[2] * a[2].abs() + a[3].abs() + 1.0, at, "Screw phase")?;
    let radial = bound(
        (radial_length + a[0].abs()).max((radial_length + a[0].abs() + a[1].abs()) * b[2].abs()),
        at,
        "Screw radial field",
    )?;
    let axial = bound(local[2] + b[0].abs(), at, "Screw axial field")?;
    let end = bound(radial_length + local[2] + b[1].abs(), at, "Screw end plane")?;
    let half = primitive.half_extents.map(|x| f64::from(x).abs());
    let box_value = norm(std::array::from_fn(|i| local[i] + half[i]), at)?;
    scaled(primitive, radial.max(axial).max(end).max(box_value), at)
}

fn count(value: f32, maximum: usize, at: usize, label: &str) -> Result<usize, GpuTapeError> {
    if value < 0.0 || value.fract() != 0.0 || f64::from(value) > maximum as f64 {
        return Err(invalid(
            Some(at),
            format!("{label} is not an in-range integer"),
        ));
    }
    Ok(value as usize)
}

fn extended(profile: f32) -> bool {
    (4.5..13.5).contains(&profile) || (31.5..63.5).contains(&profile)
}

fn faces_2d(local: [f64; 2], rows: &[CurveSample], at: usize) -> Result<Option<f64>, GpuTapeError> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut cursor = 0usize;
    let mut result: f64 = 0.0;
    while cursor < rows.len() {
        let header = rows[cursor].data;
        let n = count(
            header[0],
            eas3l_schema::limits::MAX_CURVE_VERTS,
            at,
            "contour vertex count",
        )?;
        if n < 3 || cursor + 1 + 3 * n > rows.len() {
            return Err(invalid(
                Some(at),
                "rounded contour has incomplete vertex rows",
            ));
        }
        let header_relative = [
            local[0] + f64::from(header[1]).abs(),
            local[1] + f64::from(header[2]).abs(),
            0.0,
        ];
        bound(
            norm(header_relative, at)? + f64::from(header[3]).abs(),
            at,
            "contour bounding circle",
        )?;
        for i in 0..n {
            let base = cursor + 1 + 3 * i;
            let tangent = rows[base].data.map(f64::from);
            let circle = rows[base + 1].data.map(f64::from);
            let corner = rows[base + 2].data.map(f64::from);
            let next = rows[cursor + 1 + 3 * ((i + 1) % n)].data.map(f64::from);
            if circle[2] < 0.0 || (corner[3] > 0.5 && circle[3] != -1.0 && circle[3] != 1.0) {
                return Err(invalid(Some(at), "rounded contour radius/sign is invalid"));
            }
            let edge = [
                next[0].abs() + tangent[2].abs(),
                next[1].abs() + tangent[3].abs(),
            ];
            let q = [local[0] + tangent[2].abs(), local[1] + tangent[3].abs()];
            let edge_norm = norm([edge[0], edge[1], 0.0], at)?;
            let projection = bound(
                q[0] * edge[0] + q[1] * edge[1],
                at,
                "contour face projection",
            )?;
            bound(
                projection / 1e-18,
                at,
                "contour guarded projection quotient",
            )?;
            let distance = norm([q[0] + edge[0], q[1] + edge[1], 0.0], at)?;
            // d/sqrt(dot(d,d)) is a unit face normal up to rounding;2
            // bounds each component and its confident signed dot product.
            let face = bound(
                2.0 * (q[0] + edge[0] + q[1] + edge[1]),
                at,
                "contour signed face",
            )?;
            result = result.max(distance).max(face);
            bound(2.0 * edge_norm * (q[0] + q[1]), at, "contour parity cross")?;

            let dv = [local[0] + circle[0].abs(), local[1] + circle[1].abs()];
            let length = norm([dv[0], dv[1], 0.0], at)?;
            if corner[3] > 2.5 && circle[2] > 1e-9 {
                let radius = circle[2];
                let na = [
                    rounded_bound((tangent[0] - circle[0]).abs() / radius),
                    rounded_bound((tangent[1] - circle[1]).abs() / radius),
                ];
                let nb = [
                    rounded_bound((tangent[2] - circle[0]).abs() / radius),
                    rounded_bound((tangent[3] - circle[1]).abs() / radius),
                ];
                if na.into_iter().chain(nb).any(|x| x > 2.0) {
                    return Err(unsupported(
                        at,
                        "contour blend normals do not have an encoded unit-normal bound",
                    ));
                }
                let cross = bound(na[0] * nb[1] + na[1] * nb[0], at, "contour normal cross")?;
                let c1 = bound(na[0] * dv[1] + na[1] * dv[0], at, "contour wedge cross")?;
                let c2 = bound(nb[0] * dv[1] + nb[1] * dv[0], at, "contour wedge cross")?;
                bound(cross * c1.max(c2), at, "contour wedge predicate")?;
                let ea = bound(
                    (local[0] + tangent[0].abs()) * na[0] + (local[1] + tangent[1].abs()) * na[1],
                    at,
                    "contour first plane",
                )?;
                let eb = bound(q[0] * nb[0] + q[1] * nb[1], at, "contour second plane")?;
                let profile = (corner[3] - 1.0) as f32;
                let combined = super::operations::combine(
                    ea,
                    eb,
                    corner[0] as f32,
                    if extended(profile) { profile } else { 0.0 },
                    corner[1] as f32,
                    at,
                )?;
                let delta = bound(combined + ea.max(eb), at, "contour blend delta")?;
                if corner[0] > 1e-12 {
                    bound(ea.max(eb) / corner[0], at, "contour depth attenuation")?;
                    bound(
                        c1.max(c2) / (0.15 * corner[0]),
                        at,
                        "contour wedge attenuation",
                    )?;
                }
                result = result.max(bound(ea.max(eb) + delta, at, "contour blended field")?);
            } else if corner[3] > 0.5 {
                if corner[2].abs() > 1.0 || corner[0].abs() > 2.0 || corner[1].abs() > 2.0 {
                    return Err(invalid(
                        Some(at),
                        "contour arc wedge is not an encoded unit wedge",
                    ));
                }
                bound(
                    2.0 * (corner[0].abs() + corner[1].abs()),
                    at,
                    "contour arc wedge dot",
                )?;
                result = result.max(bound(length + circle[2], at, "contour arc field")?);
            }
        }
        cursor += 1 + 3 * n;
    }
    Ok(Some(result))
}

fn extrude(
    d2d: f64,
    z: f64,
    height: f64,
    rounding: f32,
    profile: f32,
    smoothing: f32,
    at: usize,
) -> Result<f64, GpuTapeError> {
    if rounding >= 0.0001 && extended(profile) {
        return super::operations::combine(d2d, z + height, rounding, profile, smoothing, at);
    }
    let r = f64::from(rounding).abs();
    let x = bound(d2d + r, at, "extrusion radial component")?;
    let y = bound(z + height + r, at, "extrusion axial component")?;
    let power = if profile > 3.5 {
        8
    } else if profile > 2.5 {
        3
    } else if profile > 1.5 {
        4
    } else {
        2
    };
    bound(
        x.powi(power) + y.powi(power),
        at,
        "extrusion profile powers",
    )?;
    let smooth = f64::from(smoothing).max(0.0);
    if (0.5..=1.5).contains(&profile) && smoothing >= 0.001 && smooth < r * 0.5 {
        bound(
            (x + y + smooth) / smooth,
            at,
            "extrusion smoothed chamfer quotient",
        )?;
    }
    // Lp <= L1, interior <=max(x,y); the chamfer is a plane-max
    // followed by at most two smax stages, each adding at most S/4.
    bound(x.max(y) + x + y + r + smooth, at, "extrusion field")
}

fn faces(
    primitive: &PrimIR,
    local: [f64; 3],
    rows: &[CurveSample],
    at: usize,
) -> Result<f64, GpuTapeError> {
    let turned = primitive.prim_type == PRIM_CURVE_REVOLVE;
    let taper = f64::from(primitive.taper);
    let height = f64::from(primitive.half_extents[2]);
    // taperSlice's clamped height and minimum0.001 are shader policy.
    // Its operands are evaluated even in a select's untapered arm.
    bound(
        (local[2] + height) / (2.0 * height).max(1e-6),
        at,
        "face taper height quotient",
    )?;
    bound(taper.abs(), at, "face taper coefficient")?;
    let tapered = !turned && taper != 0.0;
    let p = if turned {
        [norm([local[0], local[1], 0.0], at)?, local[2]]
    } else if taper > 0.0 {
        [
            bound(local[0] / 0.001, at, "tapered face x")?,
            bound(local[1] / 0.001, at, "tapered face y")?,
        ]
    } else {
        [local[0], local[1]]
    };
    let Some(d2d) = faces_2d(p, rows, at)? else {
        return scaled(primitive, 1e10, at);
    };
    if turned {
        if primitive.shape_param < 1e-3 {
            return scaled(primitive, 1e10, at);
        }
        // Exact shader full-turn threshold 6.2831, deliberately below TAU.
        if primitive.shape_param >= eas3l_schema::primitives::REVOLVE_FULL_TURN {
            return scaled(primitive, d2d, at);
        }
        let planes = bound(local[0] + local[1], at, "Revolve cut planes")?;
        if primitive.rounding <= 0.0 {
            return scaled(primitive, d2d.max(planes), at);
        }
        // Each branch's unnormalised bisector has a component of magnitude
        // >=1; its squared norm therefore has a conservative lower bound1/2.
        // Every component is <=2. Notch fade and effective radius shrink.
        let rounding = f64::from(primitive.rounding);
        let held = rounding.max(f64::from(primitive.chamfer_smooth).max(0.0));
        let xy = bound(2.0 * planes + 2.0 * held, at, "Revolve bisector position")?;
        let squares = bound(2.0 * xy * xy, at, "Revolve bisector squared norm")?;
        let wedge = bound(
            planes.max((2.0 * squares).sqrt() + 2.0 * held),
            at,
            "Revolve rounded wedge",
        )?;
        bound(d2d + wedge, at, "Revolve roundMax difference")?;
        bound(
            2.0 * rounding * rounding,
            at,
            "Revolve roundMax squared radius",
        )?;
        return scaled(
            primitive,
            bound(
                d2d.max(wedge) + 2.0 * rounding,
                at,
                "Revolve rounded result",
            )?,
            at,
        );
    }
    let d2d = if tapered {
        let half = primitive.half_extents.map(f64::from);
        let m = bound(
            taper.abs() * norm([half[0], half[1], 0.0], at)? / (2.0 * height).max(1e-6),
            at,
            "face taper slope",
        )?
        .max(-taper);
        bound(
            1.0 + 0.5 * m * m + m * (1.0 + 0.25 * m * m).sqrt(),
            at,
            "face taper Lipschitz denominator",
        )?;
        // tz<=1, draft lift<=2h; taperLipschitz is finite in[0,1].
        bound(
            d2d + (-taper).max(0.0) * 2.0 * height,
            at,
            "tapered face field",
        )?
    } else {
        d2d
    };
    scaled(
        primitive,
        extrude(
            d2d,
            local[2],
            f64::from(primitive.half_extents[2]),
            primitive.rounding,
            primitive.profile,
            primitive.chamfer_smooth,
            at,
        )?,
        at,
    )
}

fn dot(a: [f64; 3], b: [f64; 3], at: usize, label: &str) -> Result<f64, GpuTapeError> {
    bound((0..3).map(|i| a[i] * b[i]).sum(), at, label)
}

struct CubicProof {
    offset: [f64; 3],
    first: [f64; 3],
    second: [f64; 3],
    speed_lower: f64,
    speed_upper: f64,
    denominator: f64,
}

fn cubic(
    q: [f64; 3],
    e: [f64; 3],
    c1: [f64; 3],
    c2: [f64; 3],
    at: usize,
) -> Result<CubicProof, GpuTapeError> {
    let c3 = std::array::from_fn::<_, 3, _>(|i| {
        rounded_bound(
            (e[i] - c1[i] - c2[i]).abs()
                + 4.0 * f64::from(f32::EPSILON) * (e[i].abs() + c1[i].abs() + c2[i].abs()),
        )
    });
    let offset = std::array::from_fn(|i| rounded_bound(q[i] + c1[i].abs() + c2[i].abs() + c3[i]));
    let first =
        std::array::from_fn(|i| rounded_bound(c1[i].abs() + 2.0 * c2[i].abs() + 3.0 * c3[i]));
    let second = std::array::from_fn(|i| rounded_bound(2.0 * c2[i].abs() + 6.0 * c3[i]));
    point_bound(offset, at)?;
    point_bound(first, at)?;
    point_bound(second, at)?;
    let chord_norm = norm(e.map(f64::abs), at)?;
    if chord_norm == 0.0 {
        return Err(unsupported(
            at,
            "cubic path has no nonzero chord velocity certificate",
        ));
    }
    let direction = e.map(|x| x / chord_norm);
    // The derivative's three Bernstein controls are c1, c1+c2 and
    // c1+2c2+3c3. Their projections on the chord bound every t in[0,1].
    let mut lower = f64::INFINITY;
    let mut upper: f64 = 0.0;
    for k in 0..3 {
        let velocity: [f64; 3] = std::array::from_fn(|i| match k {
            0 => c1[i],
            1 => c1[i] + c2[i],
            _ => c1[i] + 2.0 * c2[i] + 3.0 * (e[i] - c1[i] - c2[i]),
        });
        lower = lower.min((0..3).map(|i| velocity[i] * direction[i]).sum());
        upper = upper.max(norm(velocity.map(f64::abs), at)?);
    }
    // Covers the two encoded c3 subtracts, derivative Horner stages and
    // projection rounding; the admission margin never supplies a speed floor.
    let error = 128.0 * f64::from(f32::EPSILON) * norm(first, at)?;
    lower -= error;
    let speed_upper = bound(upper + error, at, "cubic speed upper bound")?;
    let speed_lower = lower * (1.0 - 32.0 * f64::from(f32::EPSILON));
    let denominator = 0.0001 * speed_lower * speed_lower * (1.0 - 64.0 * f64::from(f32::EPSILON));
    if speed_lower <= 0.0 || denominator < f64::from(f32::MIN_POSITIVE) {
        return Err(unsupported(
            at,
            "cubic Newton guard has no normal positive encoded denominator proof",
        ));
    }
    let numerator = dot(offset, first, at, "cubic Newton numerator")?;
    dot(first, first, at, "cubic speed squared")?;
    let curvature = dot(offset, second, at, "cubic curvature product")?;
    bound(
        dot(first, first, at, "cubic speed squared")? + curvature,
        at,
        "cubic Newton denominator",
    )?;
    bound(
        1.0 + numerator / denominator,
        at,
        "cubic unclamped Newton step",
    )?;
    Ok(CubicProof {
        offset,
        first,
        second,
        speed_lower,
        speed_upper,
        denominator,
    })
}

struct PathLayout {
    pieces: usize,
    group_base: usize,
    piece_base: usize,
}

fn layout(
    rows: &[CurveSample],
    head: usize,
    extra: usize,
    piece_rows: usize,
    local: [f64; 3],
    at: usize,
) -> Result<PathLayout, GpuTapeError> {
    if rows.len() < head {
        return Err(invalid(Some(at), "path payload is missing its header"));
    }
    let header = rows[0].data;
    let pieces = count(header[0], rows.len(), at, "path piece count")?;
    let groups = count(header[1], rows.len(), at, "path group count")?;
    let group_size = count(header[2], 32, at, "path group size")?;
    if pieces == 0 || groups == 0 || group_size == 0 || groups != pieces.div_ceil(group_size) {
        return Err(invalid(
            Some(at),
            "path grouping does not cover every encoded piece",
        ));
    }
    let group_base = head + extra;
    let piece_base = group_base + 2 * groups;
    if piece_base + piece_rows * pieces != rows.len() {
        return Err(invalid(
            Some(at),
            "path row count does not match the complete encoded payload",
        ));
    }
    for group in 0..groups {
        let lo = rows[group_base + 2 * group].data;
        let hi = rows[group_base + 2 * group + 1].data;
        if (0..3).any(|i| lo[i] > hi[i]) {
            return Err(invalid(Some(at), "path group box is reversed"));
        }
        norm(
            std::array::from_fn(|i| local[i] + f64::from(lo[i]).abs().max(f64::from(hi[i]).abs())),
            at,
        )?;
    }
    Ok(PathLayout {
        pieces,
        group_base,
        piece_base,
    })
}

fn radius_at(coefficients: [f64; 4], t: f64) -> [f64; 2] {
    let [a, b, c, d] = coefficients;
    let value = a + t * (b + t * (c + t * d));
    let absolute = a.abs() + t * (b.abs() + t * (c.abs() + t * d.abs()));
    // Coefficients are encoded f32; t's division and the three Horner
    // stages cost fewer than32 ulps. Use64eps on their weighted envelope.
    let error = 64.0 * f64::from(f32::EPSILON) * absolute + 16.0 * f64::from(f32::MIN_POSITIVE);
    [(value - error).max(0.0), (value + error).max(0.0)]
}

fn blend_deficit(
    local: [f64; 3],
    data: &[[f64; 4]; 5],
    group: ([f64; 4], [f64; 4]),
    radius_pad: (f64, f64),
    at: usize,
) -> Result<f64, GpuTapeError> {
    let [a0, a1, a2, a3, a4] = *data;
    let (radius, pad) = radius_pad;
    let eps = f64::from(f32::EPSILON);
    let e: [f64; 3] = std::array::from_fn(|i| a1[i]);
    let e2: f64 = e.into_iter().map(|x| x * x).sum();
    let chord = e2.sqrt();
    let q = std::array::from_fn(|i| local[i] + a0[i].abs());
    let qnorm = norm(q, at)?;
    let c3_error: [f64; 3] =
        std::array::from_fn(|i| 4.0 * eps * (a1[i].abs() + a2[i].abs() + a3[i].abs()));
    let c3_error = norm(c3_error, at)?;
    let controls: [[f64; 3]; 2] = [
        std::array::from_fn(|i| a2[i] / 3.0),
        std::array::from_fn(|i| (2.0 * a2[i] + a3[i]) / 3.0),
    ];
    let mut deviation: f64 = 0.0;
    for point in controls {
        let t = ((0..3).map(|i| point[i] * e[i]).sum::<f64>() / e2).clamp(0.0, 1.0);
        deviation = deviation.max(norm(
            std::array::from_fn(|i| (point[i] - t * e[i]).abs()),
            at,
        )?);
    }
    deviation = bound(deviation + c3_error, at, "Tube self-blend chord deviation")?;
    let projection_error = if e2 < 1e-20 {
        chord // The shader's denominator floor can choose any chord point.
    } else {
        chord * (64.0 * eps * (0..3).map(|i| q[i] * e[i].abs()).sum::<f64>() / e2).min(1.0)
    };
    let coefficient_norm = norm(
        std::array::from_fn(|i| a2[i].abs() + a3[i].abs() + (a1[i] - a2[i] - a3[i]).abs()),
        at,
    )?;
    let rad = radius * (a2[3].abs() + a3[3].abs() + a4[0].abs() + a4[1].abs());
    // Covers point subtraction, Horner/norm and capsule/projection rounding.
    // This is a bound on encoded arithmetic, not an author-space bbox pad.
    let round_error = bound(
        256.0 * eps * (qnorm + coefficient_norm + chord + rad + a0[3].abs()),
        at,
        "Tube self-blend comparison rounding",
    )?;
    let own = (a0[3] + deviation + projection_error + round_error - radius * a4[3]).max(0.0);

    let (lo, hi) = group;
    let mut overhang = [0.0; 3];
    for axis in 0..3 {
        let hull = [
            a0[axis],
            a0[axis] + controls[0][axis],
            a0[axis] + controls[1][axis],
            a0[axis] + a1[axis],
        ];
        let low = hull.into_iter().fold(f64::INFINITY, f64::min) - c3_error;
        let high = hull.into_iter().fold(f64::NEG_INFINITY, f64::max) + c3_error;
        overhang[axis] = (lo[axis] - low).max(high - hi[axis]).max(0.0);
    }
    let group_error = 256.0
        * eps
        * norm(
            std::array::from_fn(|i| local[i] + lo[i].abs().max(hi[i].abs())),
            at,
        )?;
    let skipped = (norm(overhang, at)? + round_error + group_error - pad).max(0.0);
    // If this group ran, its capsule upper bound was considered before the
    // exact solve. Otherwise its box-distance skip proves the second bound.
    // Both comparisons give f_node-best >= -(base + radius_node).
    bound(own.max(skipped), at, "Tube self-blend comparison deficit")
}

fn tube_blend(
    primitive: &PrimIR,
    local: [f64; 3],
    rows: &[CurveSample],
    layout: &PathLayout,
    state: (f64, bool),
    at: usize,
) -> Result<f64, GpuTapeError> {
    let (best, guarded) = state;
    let radius = f64::from(primitive.shape_param);
    let strength = rows[layout.group_base].data[3].abs();
    let pad = primitive.shape_param * rows[0].data[3];
    let maximum = strength * pad;
    if !maximum.is_finite() {
        return Err(numeric(at, "Tube self-blend maximum width is not finite"));
    }
    if maximum <= 0.0 {
        return Ok(0.0);
    }
    if !guarded {
        return Err(unsupported(
            at,
            "Tube self-blend proof requires the new-tape zero-y division guard",
        ));
    }
    let eps = f64::from(f32::EPSILON);
    let width = f64::from(maximum);
    // Terms run only after best<far=5*kMax. Negative best does not enlarge
    // exp(-x), so use this one-sided branch bound rather than |best|.
    let best_positive = best.min(rounded_bound(5.0 * width));
    let threshold = 1e-6_f32 * maximum;
    let ramp = 5.0_f32 * maximum - 1.5_f32 * maximum;
    if !threshold.is_normal() || !ramp.is_normal() || threshold <= 0.0 || ramp <= 0.0 {
        return Err(numeric(
            at,
            "Tube self-blend gates have no normal positive denominators",
        ));
    }
    let threshold_lower = f64::from(threshold) * (1.0 - 64.0 * eps);
    let strength = f64::from(strength);
    bound(8.0 * width + best, at, "Tube self-blend reach")?;
    bound(
        (best + 1.5 * width) / (f64::from(ramp) * (1.0 - 64.0 * eps)),
        at,
        "Tube self-blend floor ramp",
    )?;
    let mut sum_abs = 0.0;
    let mut sum_k_abs = 0.0;
    for index in 0..layout.pieces {
        let base = layout.piece_base + 5 * index;
        let a0 = rows[base].data.map(f64::from);
        let a1 = rows[base + 1].data.map(f64::from);
        let a2 = rows[base + 2].data.map(f64::from);
        let a3 = rows[base + 3].data.map(f64::from);
        let a4 = rows[base + 4].data.map(f64::from);
        let marker = count(a4[2] as f32, 65, at, "Tube variation/node marker")?;
        let nodes = marker / 2;
        if nodes == 0 {
            continue;
        }
        let q = std::array::from_fn(|k| rounded_bound(local[k] + a0[k].abs()));
        let e: [f64; 3] = std::array::from_fn(|k| a1[k]);
        let proof = cubic(
            q,
            e,
            std::array::from_fn(|k| a2[k]),
            std::array::from_fn(|k| a3[k]),
            at,
        )?;
        let distance = norm(proof.offset, at)?;
        let r = [a2[3], a3[3], a4[0], a4[1]];
        let coefficient_sum: f64 = r.into_iter().map(f64::abs).sum();
        let mut minimum = f64::INFINITY;
        for node in 0..nodes {
            let sample = radius_at(r, (node as f64 + 0.5) / nodes as f64);
            if strength * radius * sample[1] > threshold_lower {
                minimum = minimum.min(sample[0]);
            }
        }
        if rows[layout.group_base].data[3] > 0.0 && (index == 0 || index + 1 == layout.pieces) {
            let sample = radius_at(r, if index == 0 { 0.0 } else { 1.0 });
            if strength * radius * sample[1] > threshold_lower {
                minimum = minimum.min(sample[0]);
            }
        }
        if !minimum.is_finite() {
            continue; // Every node and optional end is below the native gate.
        }
        let rad = bound(radius * coefficient_sum, at, "Tube self-blend node radius")?;
        let k = bound(strength * rad, at, "Tube self-blend node width")?;
        let limit = bound(
            best + rad + 8.0 * k,
            at,
            "Tube self-blend squared-distance gate",
        )?;
        bound(limit * limit, at, "Tube self-blend squared limit")?;
        let k_lower =
            threshold_lower.max(strength * radius * minimum.max(0.0) * (1.0 - 64.0 * eps));
        let rad_lower = (k_lower / strength) * (1.0 - 64.0 * eps);
        let wide_lower = 0.5 * rad_lower;
        let wide = distance.max(0.5 * rad);
        if wide_lower * wide_lower < f64::from(f32::MIN_POSITIVE) {
            return Err(numeric(at, "Tube self-blend squared width may underflow"));
        }
        let denominator_lower = std::f64::consts::TAU * k_lower * wide_lower * (1.0 - 64.0 * eps);
        if denominator_lower < f64::from(f32::MIN_POSITIVE) {
            return Err(numeric(
                at,
                "Tube self-blend quadrature denominator may underflow",
            ));
        }
        bound(
            std::f64::consts::TAU * k * wide,
            at,
            "Tube self-blend quadrature denominator",
        )?;
        bound(
            (distance + rad + best) / k_lower,
            at,
            "Tube self-blend node argument",
        )?;
        let group_size = rows[0].data[2] as usize;
        let group_index = index / group_size;
        let group_lo = rows[layout.group_base + 2 * group_index]
            .data
            .map(f64::from);
        let group_hi = rows[layout.group_base + 2 * group_index + 1]
            .data
            .map(f64::from);
        let deficit = blend_deficit(
            local,
            &[a0, a1, a2, a3, a4],
            (group_lo, group_hi),
            (radius, f64::from(pad)),
            at,
        )?;
        // k=strength*radius_node couples the numerator's radius term to
        // its denominator. Keep that relation when a radius approaches0.
        let coupled = deficit / k_lower + (1.0 + 64.0 * eps) / strength;
        let exponent = bound(
            ((rad + best_positive) / k_lower).min(coupled),
            at,
            "Tube self-blend exponential argument",
        )?;
        let exponential = bound(exponent.exp() + 1.0, at, "Tube self-blend exponential")?;
        let along = dot(
            proof.offset,
            proof.first,
            at,
            "Tube self-blend tangent projection",
        )?;
        bound(along * along, at, "Tube self-blend tangent square")?;
        bound(wide * wide, at, "Tube self-blend width square")?;
        let vv = dot(
            proof.first,
            proof.first,
            at,
            "Tube self-blend velocity square",
        )?;
        let rdd = 2.0 * r[2].abs() + 6.0 * r[3].abs();
        let h2 = bound(
            3.0 * vv
                + dot(proof.offset, proof.second, at, "Tube self-blend curvature")?
                + radius * rdd * wide,
            at,
            "Tube self-blend second derivative",
        )?;
        // wide>=|d| bounds along^2/wide^2 by2vv. Before taking the
        // next root, certify that cancellation cannot make sharp negative:
        // its exact value is >=vv; this bounds all rounded summands.
        let vv_lower = proof.speed_lower * proof.speed_lower * (1.0 - 64.0 * eps);
        if (0.2 * vv_lower).powi(2) < f64::from(f32::MIN_POSITIVE) {
            return Err(numeric(
                at,
                "Tube self-blend curvature square may underflow",
            ));
        }
        if vv_lower <= 128.0 * eps * (h2 + vv) {
            return Err(numeric(
                at,
                "Tube self-blend curvature root lacks a nonnegative f32 proof",
            ));
        }
        let sharp_square = bound(
            (h2 + vv).powi(2) + (0.2 * vv).powi(2),
            at,
            "Tube self-blend curvature square",
        )?;
        let sharp = bound(
            0.5 * (h2 + vv + sharp_square.sqrt()),
            at,
            "Tube self-blend curvature root",
        )?;
        let ratio = bound(
            sharp / denominator_lower,
            at,
            "Tube self-blend curvature quotient",
        )?;
        let prefactor = bound(ratio.sqrt(), at, "Tube self-blend quadrature prefactor")?;
        let term = bound(
            prefactor * exponential,
            at,
            "Tube self-blend signed contribution",
        )?;
        for _ in 0..nodes {
            // The squared-distance gate can admit x just above8 after
            // rounding. Bound signed contributions; do not assume weights
            // or their accumulated numerator are nonnegative.
            sum_abs = bound(sum_abs + term, at, "Tube self-blend signed sum")?;
            sum_k_abs = bound(
                sum_k_abs + term * k,
                at,
                "Tube self-blend signed weighted sum",
            )?;
        }
        if rows[layout.group_base].data[3] > 0.0 && (index == 0 || index + 1 == layout.pieces) {
            let end_term = exponential;
            sum_abs = bound(sum_abs + end_term, at, "Tube self-blend end sum")?;
            sum_k_abs = bound(
                sum_k_abs + end_term * k,
                at,
                "Tube self-blend end weighted sum",
            )?;
        }
    }
    if sum_abs <= 1.0 {
        return bound(width, at, "Tube self-blend floor drop");
    }
    // The new-tape guard returns floorDrop when y==0. Positive y implies
    // log(sum)>.2 and hence sum>1: the only evaluated sumK/sum quotient
    // therefore has denominator >=1, including signed/cancelling terms.
    let y = bound(sum_abs.ln() + 1.0, at, "Tube self-blend logarithm/ramp")?;
    bound(sum_k_abs * y, at, "Tube self-blend guarded weighted ratio")?;
    bound(width, at, "Tube self-blend capped drop")
}

fn tube(
    primitive: &PrimIR,
    local: [f64; 3],
    rows: &[CurveSample],
    guarded: bool,
    at: usize,
) -> Result<f64, GpuTapeError> {
    if rows.is_empty() {
        return scaled(primitive, 1e10, at);
    }
    let layout = layout(rows, 1, 0, 5, local, at)?;
    let radius = f64::from(primitive.shape_param).abs();
    bound(
        radius * f64::from(rows[0].data[3]).abs(),
        at,
        "Tube global radius",
    )?;
    let mut result: f64 = 0.0;
    for i in 0..layout.pieces {
        let base = layout.piece_base + 5 * i;
        let a0 = rows[base].data.map(f64::from);
        let a1 = rows[base + 1].data.map(f64::from);
        let a2 = rows[base + 2].data.map(f64::from);
        let a3 = rows[base + 3].data.map(f64::from);
        let a4 = rows[base + 4].data.map(f64::from);
        let q = std::array::from_fn(|k| rounded_bound(local[k] + a0[k].abs()));
        let e: [f64; 3] = std::array::from_fn(|k| a1[k]);
        let c1: [f64; 3] = std::array::from_fn(|k| a2[k]);
        let c2: [f64; 3] = std::array::from_fn(|k| a3[k]);
        let abs_e = e.map(f64::abs);
        bound(
            dot(q, abs_e, at, "Tube chord projection")? / 1e-20,
            at,
            "Tube clamped chord quotient",
        )?;
        let proof = cubic(q, e, c1, c2, at)?;
        let r = [a2[3], a3[3], a4[0], a4[1]].map(f64::abs);
        let rel = bound(r.into_iter().sum(), at, "Tube radius polynomial")?;
        let rad = bound(radius * rel, at, "Tube radius value")?;
        let distance = norm(proof.offset, at)?;
        let caps = norm(std::array::from_fn(|k| q[k] + abs_e[k]), at)?;
        bound(
            caps + a0[3].abs() + radius * a1[3].abs(),
            at,
            "Tube capsule lower field",
        )?;
        result = result
            .max(bound(distance + rad, at, "Tube piece field")?)
            .max(bound(
                caps + a0[3].abs() + radius * a4[3].abs(),
                at,
                "Tube capsule upper field",
            )?);
        let mark = count(a4[2] as f32, 65, at, "Tube variation/node marker")?;
        if mark & 1 != 0 {
            let rd = bound(r[1] + 2.0 * r[2] + 3.0 * r[3], at, "Tube radius derivative")?;
            let rdd = bound(2.0 * r[2] + 6.0 * r[3], at, "Tube radius second derivative")?;
            let speed = proof.speed_lower.max(1e-12);
            bound(radius * rd / speed, at, "Tube unclamped cone slope")?;
            // |dot(d,v)|/max(|v|,1e-12)<=2|d| with rounding;
            // sqrt(1-m^2)>.19 for the encoded |m|<=.98.
            let y = bound(2.0 * distance, at, "Tube cone axial projection")?;
            bound(y * y, at, "Tube cone projected square")?;
            bound(
                1.0 + (y + distance / 0.19) / speed,
                at,
                "Tube unclamped cone shift",
            )?;
            let along = dot(proof.offset, proof.first, at, "Tube derivative dot")?;
            bound(along * along, at, "Tube derivative dot square")?;
            let vv = dot(proof.first, proof.first, at, "Tube derivative squared")?;
            // a^2/dist^2<=2vv since dist=max(|d|,1e-12). The
            // dimensional square above is checked before this quotient.
            let h1 = bound(
                along + radius * rd * distance.max(1e-12),
                at,
                "Tube Newton first derivative",
            )?;
            bound(
                3.0 * vv
                    + dot(proof.offset, proof.second, at, "Tube curvature dot")?
                    + radius * rdd * distance.max(1e-12),
                at,
                "Tube Newton second derivative",
            )?;
            bound(
                h1 / proof.denominator,
                at,
                "Tube unclamped radius Newton quotient",
            )?;
        }
    }
    if rows[layout.group_base].data[3] != 0.0 {
        let drop = tube_blend(primitive, local, rows, &layout, (result, guarded), at)?;
        result = bound(result + drop, at, "Tube self-blend result")?;
    }
    scaled(primitive, result, at)
}

fn rail_section(
    uv: [f64; 2],
    twist: f64,
    sides: f64,
    edges: &[CurveSample],
    arcs: usize,
    at: usize,
) -> Result<f64, GpuTapeError> {
    if sides.abs() < 1.0 || sides.abs() > f64::from(i32::MAX) || sides.fract() != 0.0 {
        return Err(invalid(
            Some(at),
            "Rail lobe count is not a nonzero encoded integer",
        ));
    }
    point_bound([uv[0], uv[1], 0.0], at)?;
    let span = std::f64::consts::TAU / sides.abs();
    let sector = bound(
        (std::f64::consts::PI + twist) / span + 1.0,
        at,
        "Rail section sector quotient",
    )?;
    bound(twist + sector * span, at, "Rail section trig angle")?;
    let rotated = bound(uv[0] + uv[1], at, "Rail rotated section point")?;
    point_bound([rotated, rotated, 0.0], at)?;
    let ray = rotated.max(1.0);
    bound(2.0 * rotated * ray, at, "Rail section ray projection")?;
    let lines = edges
        .len()
        .checked_sub(2 * arcs)
        .ok_or_else(|| invalid(Some(at), "Rail arc rows exceed the section"))?;
    if lines + arcs == 0 || lines + arcs > eas3l_schema::limits::MAX_CURVE_VERTS {
        return Err(invalid(
            Some(at),
            format!(
                "Rail section with {} lines and {arcs} arcs exceeds the actual complete shader edge walk",
                lines
            ),
        ));
    }
    let mut result: f64 = 0.0;
    for index in 0..lines + arcs {
        let is_arc = index >= lines;
        let row = if is_arc {
            lines + 2 * (index - lines)
        } else {
            index
        };
        let edge = edges[row].data.map(f64::from);
        let e = [(edge[2] - edge[0]).abs(), (edge[3] - edge[1]).abs()];
        let pa = [rotated + edge[0].abs(), rotated + edge[1].abs()];
        let pb = [rotated + edge[2].abs(), rotated + edge[3].abs()];
        let e2 = e[0] * e[0] + e[1] * e[1];
        bound(e2, at, "Rail edge squared length")?;
        let denominator = (e2 * (1.0 - 32.0 * f64::from(f32::EPSILON))).max(1e-24);
        bound(
            (pa[0] * e[0] + pa[1] * e[1]) / denominator,
            at,
            "Rail unclamped edge projection",
        )?;
        let distance = norm([pa[0] + e[0], pa[1] + e[1], 0.0], at)?;
        result = result.max(distance);
        if is_arc {
            let circle = edges[row + 1].data.map(f64::from);
            if circle[2] < 0.0 {
                return Err(invalid(Some(at), "Rail section arc radius is negative"));
            }
            let v = [rotated + circle[0].abs(), rotated + circle[1].abs()];
            let u = [
                edge[0].abs() + circle[0].abs(),
                edge[1].abs() + circle[1].abs(),
            ];
            let w = [
                edge[2].abs() + circle[0].abs(),
                edge[3].abs() + circle[1].abs(),
            ];
            let circle_distance = norm([v[0], v[1], 0.0], at)? + circle[2];
            bound(
                circle_distance * circle_distance,
                at,
                "Rail arc distance square",
            )?;
            bound(u[0] * w[1] + u[1] * w[0], at, "Rail arc orientation cross")?;
            bound(u[0] * v[1] + u[1] * v[0], at, "Rail first spoke cross")?;
            bound(v[0] * w[1] + v[1] * w[0], at, "Rail second spoke cross")?;
            let lens_a = bound(e[0] * pa[1] + e[1] * pa[0], at, "Rail arc lens cross")?;
            let lens_b = bound(e[0] * u[1] + e[1] * u[0], at, "Rail chord lens cross")?;
            bound(lens_a * lens_b, at, "Rail arc lens predicate")?;
            norm([pb[0], pb[1], 0.0], at)?;
            result = result.max(circle_distance);
        }
        let parity = bound(
            ray * edge.into_iter().map(f64::abs).sum::<f64>(),
            at,
            "Rail section parity cross",
        )?;
        bound(2.0 * parity, at, "Rail section parity denominator")?;
        // Opposite signs imply |sa/(sa-sb)|<=1 and a nonzero denominator;
        // the shader evaluates that quotient only under this predicate.
        bound(
            (edge[0].abs() + e[0] + edge[1].abs() + e[1]) * ray,
            at,
            "Rail section parity intersection",
        )?;
    }
    Ok(result)
}

/// Minimum complete `_railSection` loop bound required by these encoded rows.
/// Admission stores this requirement; a query host must verify the capacity
/// it actually composes. This never changes the ordinary160 shader source.
pub fn required_rail_capacity(chain: &ChainIR) -> Result<u32, GpuTapeError> {
    let mut required = 0usize;
    for primitive in &chain.prims {
        if primitive.prim_type != PRIM_CURVE_RAIL {
            continue;
        }
        required = required.max(160);
        let data = rows(chain, primitive, 0)?;
        if data.is_empty() {
            continue;
        }
        if data.len() < 2 {
            return Err(invalid(None, "Rail capacity requires a complete header"));
        }
        let edges = count(data[1].data[0], data.len(), 0, "Rail section row count")?;
        let groups = count(data[0].data[1], data.len(), 0, "Rail group count")?;
        let group_base = 2 + edges;
        if groups == 0 || group_base + 2 * groups > data.len() {
            return Err(invalid(None, "Rail capacity headers exceed encoded rows"));
        }
        let arcs = count(
            data[group_base + 1].data[3],
            edges / 2,
            0,
            "Rail section arc count",
        )?;
        let edge_walk = edges - arcs;
        if edge_walk == 0 || edge_walk > eas3l_schema::limits::MAX_CURVE_VERTS {
            return Err(invalid(
                None,
                "Rail complete edge walk exceeds source row capacity",
            ));
        }
        required = required.max(edge_walk);
    }
    Ok(required as u32)
}

fn rail_joint(
    g: f64,
    w: f64,
    uv: [f64; 2],
    lean: [f64; 2],
    reach: f64,
    at: usize,
) -> Result<f64, GpuTapeError> {
    let s2 = bound(
        lean[0] * lean[0] + lean[1] * lean[1],
        at,
        "Rail joint lean squared",
    )?;
    let plane = bound(uv[0] * lean[0] + uv[1] * lean[1], at, "Rail joint plane")?;
    // c=sqrt(max(1-s2,0))<=1; a sharp miter divides only for s2>.75.
    let miter = bound(w * s2.sqrt() + plane / 0.86 + reach, at, "Rail joint miter")?;
    Ok(g.max(w + plane).max(miter))
}

fn rail(
    primitive: &PrimIR,
    local: [f64; 3],
    rows: &[CurveSample],
    at: usize,
) -> Result<f64, GpuTapeError> {
    if rows.is_empty() {
        return scaled(primitive, 1e10, at);
    }
    if rows.len() < 2 {
        return Err(invalid(Some(at), "Rail payload has no section header"));
    }
    let section = rows[1].data.map(f64::from);
    let edge_count = count(rows[1].data[0], rows.len(), at, "Rail section row count")?;
    let layout = layout(rows, 2, edge_count, 8, local, at)?;
    let arcs = count(
        rows[layout.group_base + 1].data[3],
        edge_count / 2,
        at,
        "Rail section arc count",
    )?;
    let edges = &rows[2..2 + edge_count];
    let inv_lip = section[2];
    if !(0.0..=1.0).contains(&inv_lip) {
        return Err(invalid(
            Some(at),
            "Rail encoded inverse Lipschitz factor is outside[0,1]",
        ));
    }
    let radius = f64::from(primitive.shape_param);
    let scale_min = radius * 1e-6 * (1.0 - 32.0 * f64::from(f32::EPSILON));
    if scale_min < f64::from(f32::MIN_POSITIVE) {
        return Err(numeric(
            at,
            "Rail section scale has no normal positive lower bound",
        ));
    }
    let pad_all = bound(
        radius * f64::from(rows[0].data[3]).abs(),
        at,
        "Rail global radius",
    )?;
    let slack = bound(pad_all * section[3].max(0.0), at, "Rail section slack")?;
    let fat = 1.0 + 0.25 * (1.0 - inv_lip);
    bound(pad_all * fat, at, "Rail group radius")?;
    let mut result: f64 = 0.0;
    for i in 0..layout.pieces {
        let base = layout.piece_base + 8 * i;
        let a0 = rows[base].data.map(f64::from);
        let a1 = rows[base + 1].data.map(f64::from);
        let a2 = rows[base + 2].data.map(f64::from);
        let a3 = rows[base + 3].data.map(f64::from);
        let a4 = rows[base + 4].data.map(f64::from);
        let a5 = rows[base + 5].data.map(f64::from);
        let normal = rows[base + 6].data.map(f64::from);
        let lean = rows[base + 7].data.map(f64::from);
        count(a5[2] as f32, 3, at, "Rail end-cap flags")?;
        let q = std::array::from_fn(|k| rounded_bound(local[k] + a0[k].abs()));
        let e: [f64; 3] = std::array::from_fn(|k| a1[k]);
        let abs_e = e.map(f64::abs);
        bound(
            dot(q, abs_e, at, "Rail chord projection")? / 1e-20,
            at,
            "Rail unclamped chord quotient",
        )?;
        let proof = cubic(
            q,
            e,
            std::array::from_fn(|k| a2[k]),
            std::array::from_fn(|k| a3[k]),
            at,
        )?;
        let d = norm(proof.offset, at)?;
        let d1 = norm(std::array::from_fn(|k| q[k] + abs_e[k]), at)?;
        let chord_distance = norm(q, at)?.max(d1);
        let piece_bound = bound(radius * a1[3].abs(), at, "Rail piece radius")?;
        if piece_bound <= 0.0 || piece_bound * 0.3 < f64::from(f32::MIN_POSITIVE) {
            return Err(numeric(
                at,
                "Rail piece radius has no normal positive foot denominator",
            ));
        }
        bound(
            4.0 * piece_bound * piece_bound,
            at,
            "Rail near-piece squared gate",
        )?;
        let tube = bound(piece_bound * fat, at, "Rail bounding tube")?;
        let held = bound(chord_distance + tube, at, "Rail held tube field")?;
        result = result.max(bound(
            chord_distance + a0[3].abs() + slack,
            at,
            "Rail capsule upper field",
        )?);

        // The stored frame is unit/perpendicular to its initial tangent.
        // Parallel transport preserves that norm in exact arithmetic. Bound
        // actual encoded normalization/carry error using a denominator from
        // the common chord cone, rather than pretending every frame has one.
        let n0 = norm([normal[0].abs(), normal[1].abs(), normal[2].abs()], at)?;
        let initial = [a2[0], a2[1], a2[2]];
        // Validate encoded coefficients before range inflation. The common
        // upper-bound helper deliberately includes its own rounding slack;
        // that upper bound is not an observed non-unit authored frame.
        let n0_encoded = normal[..3].iter().map(|x| x * x).sum::<f64>().sqrt();
        let initial_speed = initial.into_iter().map(|x| x * x).sum::<f64>().sqrt();
        let perpendicular =
            ((0..3).map(|k| normal[k] * initial[k]).sum::<f64>() / initial_speed).abs();
        let eps = f64::from(f32::EPSILON);
        if !initial_speed.is_finite()
            || initial_speed == 0.0
            || n0_encoded > 1.0 + 64.0 * eps
            || perpendicular > 128.0 * eps
            || proof.speed_lower < 1e-12
        {
            return Err(unsupported(
                at,
                "Rail frame has no encoded unit/perpendicular transport certificate",
            ));
        }
        let cone = proof.speed_lower / proof.speed_upper;
        let carry_denominator = (2.0 * cone * cone).max(1e-6) * (1.0 - 64.0 * eps);
        let carried = bound(
            (n0 * n0 + 2.0 * n0 * (perpendicular + 64.0 * eps) / carry_denominator).sqrt()
                + 128.0 * eps * n0 / (carry_denominator * carry_denominator),
            at,
            "Rail transported normal",
        )?;
        let binormal = bound(
            (1.0 + 64.0 * eps) * carried,
            at,
            "Rail transported binormal",
        )?;
        let uv = [
            bound(d * carried, at, "Rail normal coordinate")?,
            bound(d * binormal, at, "Rail binormal coordinate")?,
        ];
        let on = bound(
            piece_bound / proof.speed_lower.max(1e-12),
            at,
            "Rail continued-foot parameter",
        )?;
        let radii = [a2[3], a3[3], a4[0], a4[1]].map(f64::abs);
        let rd = radii[1] + 2.0 * radii[2] + 3.0 * radii[3];
        let scale = bound(
            radius * (radii.into_iter().sum::<f64>() + on * rd).max(1e-6),
            at,
            "Rail continued section scale",
        )?;
        let r0 = a2[3];
        let r1 = a3[3];
        let r2 = a4[0];
        let r3 = a4[1];
        let minimum_radius = [
            r0,
            r0 + r1 / 3.0,
            r0 + (2.0 * r1 + r2) / 3.0,
            r0 + r1 + r2 + r3,
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min);
        let relative_lower =
            (minimum_radius - on * rd - 128.0 * eps * radii.into_iter().sum::<f64>()).max(1e-6);
        let mut scale_lower = (radius * relative_lower * (1.0 - 64.0 * eps)).max(scale_min);
        // A Line keeps its height (`a5.w`, half its width): its section is
        // read at the tube radius, the width slid by up to `keep * (1 + the
        // largest scale)` section radii.
        let keep = a5[3].abs();
        let mut slide = 0.0;
        let mut scale = scale;
        if a5[3] > 0.0 {
            scale_lower = scale_lower.min(radius * (1.0 - 64.0 * eps)).max(scale_min);
            scale = scale.max(bound(radius, at, "Rail kept-height radius")?);
            slide = bound(
                keep * (1.0 + radii.into_iter().sum::<f64>() + on * rd),
                at,
                "Rail kept-height width slide",
            )?;
        }
        let twists = [a4[2], a4[3], a5[0], a5[1]].map(f64::abs);
        let twist = bound(
            twists.into_iter().sum::<f64>() + on * (twists[1] + 2.0 * twists[2] + 3.0 * twists[3]),
            at,
            "Rail continued twist",
        )?;
        let unit_section = rail_section(
            [uv[0] / scale_lower, uv[1] / scale_lower + slide],
            twist,
            section[1],
            edges,
            arcs,
            at,
        )?;
        let mut g = bound(scale * unit_section, at, "Rail scaled section field")?;

        // End lids use normalized tangents; projections and off-line
        // remainders are bounded separately before their length operations.
        let w = bound(
            chord_distance * (1.0 + 64.0 * eps),
            at,
            "Rail end-plane coordinate",
        )?;
        let controls = norm(abs_e, at)?
            .max(norm(
                std::array::from_fn(|k| (a3[k].abs() + 2.0 * a2[k].abs()) / 3.0),
                at,
            )?)
            .max(norm(
                std::array::from_fn(|k| a2[k].abs() / 3.0 + abs_e[k]),
                at,
            )?);
        let stray = bound(
            3.0 * chord_distance + tube + 3.0 * controls,
            at,
            "Rail end-lid offset",
        )?;
        let lid = norm([w, stray, 0.0], at)?;
        // The unused -3e38 lid sentinel is only multiplied by invLip<=1 or
        // shifted by <=MAX/1024, retaining finite f32 headroom.
        if a5[2] != 0.0 {
            g = extrude(
                g,
                w + 4.0 * piece_bound,
                2.0 * piece_bound,
                primitive.rounding,
                primitive.profile,
                primitive.chamfer_smooth,
                at,
            )?;
        }
        let joint_uv = [
            bound(chord_distance * carried, at, "Rail joint normal coordinate")?,
            bound(
                chord_distance * binormal,
                at,
                "Rail joint binormal coordinate",
            )?,
        ];
        let reach = bound(
            2.0 * radius
                * radii
                    .into_iter()
                    .sum::<f64>()
                    .max(if a5[3] > 0.0 { 1.0 } else { 1e-6 }),
            at,
            "Rail miter reach",
        )?;
        g = rail_joint(g, w, joint_uv, [lean[0].abs(), lean[1].abs()], reach, at)?;
        g = rail_joint(g, w, joint_uv, [lean[2].abs(), lean[3].abs()], reach, at)?;
        if section[3] > 0.0 {
            let over = bound(g + held, at, "Rail off-path excess")?;
            let room = bound(
                4.0 * piece_bound + 0.3 * piece_bound,
                at,
                "Rail off-path ceiling",
            )?;
            bound(
                4.0 * piece_bound * piece_bound,
                at,
                "Rail off-path ceiling square",
            )?;
            let band = bound(0.25 * (over + room), at, "Rail off-path smooth band")?;
            bound(band * band, at, "Rail off-path smooth square")?;
            // gap<band is the division guard;0<=soft<=band/4.
            g = bound(held + over + room + band, at, "Rail off-path field")?;
        }
        result = result.max(g).max(held).max(lid);
    }
    scaled(primitive, result, at)
}

pub(super) fn magnitude(
    chain: &ChainIR,
    primitive: &PrimIR,
    local_absolute: [f64; 3],
    at: usize,
) -> Result<f64, GpuTapeError> {
    point_bound(local_absolute, at)?;
    match primitive.prim_type {
        PRIM_MESH => mesh(primitive, local_absolute, at),
        PRIM_SCREW => screw(primitive, local_absolute, rows(chain, primitive, at)?, at),
        PRIM_CURVE | PRIM_NGON | PRIM_TEXT | PRIM_CURVE_REVOLVE => {
            faces(primitive, local_absolute, rows(chain, primitive, at)?, at)
        }
        PRIM_CURVE_TUBE => tube(
            primitive,
            local_absolute,
            rows(chain, primitive, at)?,
            chain.instructions.iter().any(|i| {
                matches!(
                    i.op_type as u32,
                    eas3l_schema::opcodes::OP_FRAME_ENTER
                        | eas3l_schema::opcodes::OP_FRAME_EXIT
                        | eas3l_schema::opcodes::OP_SMOOTH_UNION_N
                )
            }),
            at,
        ),
        PRIM_CURVE_RAIL => rail(primitive, local_absolute, rows(chain, primitive, at)?, at),
        _ => Err(unsupported(
            at,
            format!(
                "primitive {} payload formula has no completed range proof",
                primitive.prim_type
            ),
        )),
    }
}

#[cfg(test)]
#[path = "payload_tests.rs"]
mod tests;
