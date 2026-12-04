//! ESDL21 payload codec, independent of language and device packing.
use eas3l_model::ir::*;
use eas3l_model::layout::PrimMirrorEntry;
use eas3l_model::schema::formats::ESDL_FORMAT_VERSION;
use eas3l_model::RawModifier;

#[path = "profile.rs"]
mod profile;

fn curve_kind_to_u32(k: CurveKind) -> u32 {
    match k {
        CurveKind::Faces => 0,
        CurveKind::Tube => 1,
        CurveKind::Revolve => 2,
        CurveKind::Ngon => 3,
        CurveKind::Text => 4,
        CurveKind::Rail => 5,
        CurveKind::Screw => 6,
    }
}
fn curve_kind_from_u32(v: u32) -> Result<CurveKind, DecodeError> {
    Ok(match v {
        0 => CurveKind::Faces,
        1 => CurveKind::Tube,
        2 => CurveKind::Revolve,
        3 => CurveKind::Ngon,
        4 => CurveKind::Text,
        5 => CurveKind::Rail,
        6 => CurveKind::Screw,
        // 7 was the analytic contour kind. No writer ever shipped it; it stays
        // reserved, and a reader refuses it like any unknown kind.
        _ => return Err(DecodeError::OutOfBounds),
    })
}

/// Transport envelope for the canonical model edit transaction.
pub type SceneDeltaEnvelope = SceneEdits;

// ---------------------------------------------------------------------------
// ESDL wire envelope. Little-endian only.
// ---------------------------------------------------------------------------

/// ASCII ESDL, little-endian.
pub const ESDL_MAGIC: u32 = 0x4C44_5345;
const HEADER_BYTES: usize = 24; // magic..total_blob_bytes (pad at 24)
const HEADER_PAD: usize = 8; // prim_patch_count + world_transform_patch_count → 32
const PRIM_PATCH_HEADER_BYTES: usize = 32;
const WORLD_TRANSFORM_PATCH_HEADER_BYTES: usize = 32;
const UPSERT_HEADER_BYTES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    TooShort,
    BadMagic(u32),
    BadVersion(u32),
    LengthMismatch,
    OutOfBounds,
    Truncated,
    InvalidUtf8,
    InvalidProfileTag(&'static str, u32),
    PrimitivePatchesUnsupported,
    WorldTransformPatchesUnsupported,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::TooShort => write!(f, "SceneDelta blob too short for header"),
            DecodeError::BadMagic(m) => write!(f, "SceneDelta bad magic 0x{m:08X} (expected ESDL)"),
            DecodeError::BadVersion(v) => write!(
                f,
                "SceneDelta format_version {v} is unsupported (expected ESDL21)"
            ),
            DecodeError::LengthMismatch => {
                write!(f, "SceneDelta total_blob_bytes != buffer length")
            }
            DecodeError::OutOfBounds => write!(f, "SceneDelta section offset out of bounds"),
            DecodeError::Truncated => write!(f, "SceneDelta payload truncated"),
            DecodeError::InvalidUtf8 => write!(f, "SceneDelta profile string is not UTF8"),
            DecodeError::InvalidProfileTag(name, value) => {
                write!(f, "SceneDelta invalid profile {name} tag {value}")
            }
            DecodeError::PrimitivePatchesUnsupported => write!(
                f,
                "SceneDelta contains primitive patches but this consumer requires a full chain"
            ),
            DecodeError::WorldTransformPatchesUnsupported => write!(
                f,
                "SceneDelta contains world-transform patches but this consumer requires a full chain"
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

// --- little-endian scalar writers/readers ----------------------------------

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn at(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }
    fn need(&self, n: usize) -> Result<(), DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::OutOfBounds)?;
        if end > self.buf.len() {
            Err(DecodeError::Truncated)
        } else {
            Ok(())
        }
    }
    fn u32(&mut self) -> Result<u32, DecodeError> {
        self.need(4)?;
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64, DecodeError> {
        self.need(8)?;
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn i32(&mut self) -> Result<i32, DecodeError> {
        Ok(self.u32()? as i32)
    }
    fn f32(&mut self) -> Result<f32, DecodeError> {
        self.need(4)?;
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f64(&mut self) -> Result<f64, DecodeError> {
        self.need(8)?;
        let v = f64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn align(&mut self, a: usize) {
        while !self.pos.is_multiple_of(a) {
            self.pos += 1;
        }
    }
    /// Capacity hint for a Vec sized by a WIRE count field.
    ///
    /// The module contract is that a malformed blob returns `DecodeError` and
    /// never panics, but `Vec::with_capacity(count)` straight off the wire
    /// breaks it before a single payload byte is validated: a corrupt or
    /// truncated blob carrying `count = 0xFFFF_FFFF` asks the allocator for
    /// gigabytes and an allocation failure ABORTS the process — no unwinding,
    /// nothing for `py_types::decode_scene_delta` to map to a `PyValueError`.
    /// No record is smaller than one `u32`, so the bytes still in the buffer
    /// bound how many can possibly follow. The decode loop is unchanged and
    /// still returns `Truncated` for a count the payload does not back.
    fn cap(&self, count: usize) -> usize {
        count.min(self.buf.len().saturating_sub(self.pos) / 4)
    }
}

// --- record encoders --------------------------------------------------------

/// Encode the per-chain Mix-Shader overlay: a `u32` present-flag, then (when
/// present) the `MixField` payload. Written at the END of a chain's data-section
/// record (after the splines) so the decode position is fully described by the
/// upsert counts + this flag — no upsert-table change. Mirrored by
/// `scene_delta._encode_mix`.
pub fn encode_mix(buf: &mut Vec<u8>, mix: &Option<MixField>) {
    match mix {
        Some(m) => {
            put_u32(buf, 1);
            for v in m.color {
                put_f32(buf, v);
            }
            put_f32(buf, m.smoothness);
            put_u32(buf, m.field_type);
            put_f32(buf, m.rounding);
            put_f32(buf, m.min_scale);
            put_f32(buf, m.shape_param);
            for v in m.half_extents {
                put_f32(buf, v);
            }
            for v in m.inv_matrix {
                put_f32(buf, v);
            }
        }
        None => put_u32(buf, 0),
    }
}

fn decode_mix(r: &mut Reader) -> Result<Option<MixField>, DecodeError> {
    if r.u32()? == 0 {
        return Ok(None);
    }
    let mut color = [0.0f32; 3];
    for v in &mut color {
        *v = r.f32()?;
    }
    let smoothness = r.f32()?;
    let field_type = r.u32()?;
    let rounding = r.f32()?;
    let min_scale = r.f32()?;
    let shape_param = r.f32()?;
    let mut half_extents = [0.0f32; 3];
    for v in &mut half_extents {
        *v = r.f32()?;
    }
    let mut inv_matrix = [0.0f32; 16];
    for v in &mut inv_matrix {
        *v = r.f32()?;
    }
    Ok(Some(MixField {
        color,
        smoothness,
        field_type,
        rounding,
        min_scale,
        shape_param,
        half_extents,
        inv_matrix,
    }))
}

pub fn encode_raw_prim(buf: &mut Vec<u8>, p: &RawPrim) {
    put_u32(buf, p.obj.0);
    put_u32(buf, p.prim_type);
    for v in p.world_matrix {
        put_f64(buf, v);
    }
    for v in p.bbox_center {
        put_f64(buf, v);
    }
    put_f32(buf, p.rounding);
    put_f32(buf, p.profile);
    put_f32(buf, p.chamfer_smooth);
    put_f32(buf, p.shape_param);
    put_f32(buf, p.bevel);
    put_f32(buf, p.bevel_profile);
    put_f32(buf, p.bevel_chamfer_smooth);
    for v in p.half_extents {
        put_f32(buf, v);
    }
    put_f32(buf, p.min_scale_unused);
    put_u32(buf, p.curve_cyclic as u32);
    put_u32(buf, p.curve_vert_start);
    put_u32(buf, p.curve_vert_count);
    put_f32(buf, p.taper);
    for v in p.material_color {
        put_f32(buf, v);
    }
    put_f32(buf, p.material_blend);
    put_f32(buf, p.material_mix);
    // curve_plane_matrix: 1 u32 present-flag + 16 f64 (zeros if absent).
    match p.curve_plane_matrix {
        Some(m) => {
            put_u32(buf, 1);
            for v in m {
                put_f64(buf, v);
            }
        }
        None => {
            put_u32(buf, 0);
            for _ in 0..16 {
                put_f64(buf, 0.0);
            }
        }
    }
    // v9: trailing mesh-SDF grid reference (all-zero for non-MESH prims).
    put_u64(buf, p.grid.hash);
    for v in p.grid.dims {
        put_u32(buf, v);
    }
    for v in p.grid.origin {
        put_f32(buf, v);
    }
    put_f32(buf, p.grid.spacing);
}

fn decode_raw_prim(r: &mut Reader) -> Result<RawPrim, DecodeError> {
    let obj = ObjectId(r.u32()?);
    let prim_type = r.u32()?;
    let mut world_matrix = [0.0f64; 16];
    for v in &mut world_matrix {
        *v = r.f64()?;
    }
    let mut bbox_center = [0.0f64; 3];
    for v in &mut bbox_center {
        *v = r.f64()?;
    }
    let rounding = r.f32()?;
    let profile = r.f32()?;
    let chamfer_smooth = r.f32()?;
    let shape_param = r.f32()?;
    let bevel = r.f32()?;
    let bevel_profile = r.f32()?;
    let bevel_chamfer_smooth = r.f32()?;
    let mut half_extents = [0.0f32; 3];
    for v in &mut half_extents {
        *v = r.f32()?;
    }
    let min_scale_unused = r.f32()?;
    let curve_cyclic = r.u32()? != 0;
    let curve_vert_start = r.u32()?;
    let curve_vert_count = r.u32()?;
    let taper = r.f32()?;
    let mut material_color = [0.0f32; 3];
    for v in &mut material_color {
        *v = r.f32()?;
    }
    let material_blend = r.f32()?;
    let material_mix = r.f32()?;
    let has_plane = r.u32()? != 0;
    let mut plane = [0.0f64; 16];
    for v in &mut plane {
        *v = r.f64()?;
    }
    let curve_plane_matrix = if has_plane { Some(plane) } else { None };
    let grid_hash = r.u64()?;
    let mut grid_dims = [0u32; 3];
    for v in &mut grid_dims {
        *v = r.u32()?;
    }
    let mut grid_origin = [0.0f32; 3];
    for v in &mut grid_origin {
        *v = r.f32()?;
    }
    let grid_spacing = r.f32()?;
    Ok(RawPrim {
        obj,
        world_matrix,
        bbox_center,
        prim_type,
        rounding,
        profile,
        chamfer_smooth,
        shape_param,
        bevel,
        bevel_profile,
        bevel_chamfer_smooth,
        half_extents,
        min_scale_unused,
        curve_cyclic,
        curve_vert_start,
        curve_vert_count,
        taper,
        material_color,
        material_blend,
        material_mix,
        curve_plane_matrix,
        grid: MeshGridRef {
            hash: grid_hash,
            dims: grid_dims,
            origin: grid_origin,
            spacing: grid_spacing,
        },
    })
}

pub fn encode_raw_modifier(buf: &mut Vec<u8>, m: &RawModifier) {
    put_i32(buf, m.modifier_type);
    put_i32(buf, m.source_idx);
    put_i32(buf, m.target_idx);
    put_i32(buf, m.operation);
    put_f32(buf, m.blend);
    put_f32(buf, m.blend_profile);
    put_f32(buf, m.blend_smooth);
    put_f32(buf, m.emboss_radius);
    put_f32(buf, m.emboss_inner_radius);
    put_f32(buf, m.emboss_inner_profile);
    put_f32(buf, m.emboss_inner_smooth);
    put_f32(buf, m.material_blend);
    // slot_entry: present-flag + the PrimMirrorEntry floats/ints.
    match m.slot_entry {
        Some(e) => {
            put_u32(buf, 1);
            for v in e.origin {
                put_f32(buf, v);
            }
            for v in e.axis_x {
                put_f32(buf, v);
            }
            for v in e.axis_y {
                put_f32(buf, v);
            }
            for v in e.axis_z {
                put_f32(buf, v);
            }
            put_i32(buf, e.flags);
            put_i32(buf, e.flip_flags);
            put_f32(buf, e.blend_radius);
            put_i32(buf, e._pad5);
        }
        None => {
            put_u32(buf, 0);
            for _ in 0..20 {
                put_f32(buf, 0.0);
            } // 16 axis floats + flags/flip/blend/pad (4)
        }
    }
    // fence_entries: count-prefixed polyline-bisect planes (same 20-field
    // layout as slot_entry, no present-flag). Empty for every other modifier.
    put_u32(buf, m.fence_entries.len() as u32);
    for e in &m.fence_entries {
        for v in e.origin {
            put_f32(buf, v);
        }
        for v in e.axis_x {
            put_f32(buf, v);
        }
        for v in e.axis_y {
            put_f32(buf, v);
        }
        for v in e.axis_z {
            put_f32(buf, v);
        }
        put_i32(buf, e.flags);
        put_i32(buf, e.flip_flags);
        put_f32(buf, e.blend_radius);
        put_i32(buf, e._pad5);
    }
}

fn decode_raw_modifier(r: &mut Reader) -> Result<RawModifier, DecodeError> {
    let modifier_type = r.i32()?;
    let source_idx = r.i32()?;
    let target_idx = r.i32()?;
    let operation = r.i32()?;
    let blend = r.f32()?;
    let blend_profile = r.f32()?;
    let blend_smooth = r.f32()?;
    let emboss_radius = r.f32()?;
    let emboss_inner_radius = r.f32()?;
    let emboss_inner_profile = r.f32()?;
    let emboss_inner_smooth = r.f32()?;
    let material_blend = r.f32()?;
    let has_slot = r.u32()? != 0;
    let read4 = |r: &mut Reader| -> Result<[f32; 4], DecodeError> {
        Ok([r.f32()?, r.f32()?, r.f32()?, r.f32()?])
    };
    let slot_entry = if has_slot {
        let origin = read4(r)?;
        let axis_x = read4(r)?;
        let axis_y = read4(r)?;
        let axis_z = read4(r)?;
        let flags = r.i32()?;
        let flip_flags = r.i32()?;
        let blend_radius = r.f32()?;
        let _pad5 = r.i32()?;
        Some(PrimMirrorEntry {
            origin,
            axis_x,
            axis_y,
            axis_z,
            flags,
            flip_flags,
            blend_radius,
            _pad5,
        })
    } else {
        for _ in 0..20 {
            let _ = r.f32()?;
        }
        None
    };
    let fence_count = r.u32()? as usize;
    let mut fence_entries = Vec::with_capacity(r.cap(fence_count).min(64));
    for _ in 0..fence_count {
        let origin = read4(r)?;
        let axis_x = read4(r)?;
        let axis_y = read4(r)?;
        let axis_z = read4(r)?;
        let flags = r.i32()?;
        let flip_flags = r.i32()?;
        let blend_radius = r.f32()?;
        let _pad5 = r.i32()?;
        fence_entries.push(PrimMirrorEntry {
            origin,
            axis_x,
            axis_y,
            axis_z,
            flags,
            flip_flags,
            blend_radius,
            _pad5,
        });
    }
    Ok(RawModifier {
        modifier_type,
        source_idx,
        target_idx,
        operation,
        blend,
        blend_profile,
        blend_smooth,
        emboss_radius,
        emboss_inner_radius,
        emboss_inner_profile,
        emboss_inner_smooth,
        material_blend,
        slot_entry,
        fence_entries,
    })
}

fn scope_kind_to_u32(k: ScopeKind) -> u32 {
    match k {
        ScopeKind::Mirror => 0,
        ScopeKind::Array => 1,
        ScopeKind::CircleArray => 2,
        ScopeKind::Twist => 3,
        ScopeKind::Bend => 4,
        ScopeKind::Bisect => 5,
        ScopeKind::Revolve => 6,
        ScopeKind::Elongate => 7,
        ScopeKind::PathSweep => 8,
        ScopeKind::Lattice => 9,
        ScopeKind::PathSweepHome => 10,
        ScopeKind::Infill => 11,
        ScopeKind::Taper => 12,
    }
}
fn scope_kind_from_u32(v: u32) -> Result<ScopeKind, DecodeError> {
    Ok(match v {
        0 => ScopeKind::Mirror,
        1 => ScopeKind::Array,
        2 => ScopeKind::CircleArray,
        3 => ScopeKind::Twist,
        4 => ScopeKind::Bend,
        5 => ScopeKind::Bisect,
        6 => ScopeKind::Revolve,
        7 => ScopeKind::Elongate,
        8 => ScopeKind::PathSweep,
        9 => ScopeKind::Lattice,
        10 => ScopeKind::PathSweepHome,
        11 => ScopeKind::Infill,
        12 => ScopeKind::Taper,
        _ => return Err(DecodeError::OutOfBounds),
    })
}

pub fn encode_scope(buf: &mut Vec<u8>, s: &ScopeEntry) {
    put_u32(buf, scope_kind_to_u32(s.kind));
    for v in s.origin {
        put_f64(buf, v);
    }
    for v in s.axis_x {
        put_f64(buf, v);
    }
    for v in s.axis_y {
        put_f64(buf, v);
    }
    for v in s.axis_z {
        put_f64(buf, v);
    }
    put_i32(buf, s.flags);
    put_i32(buf, s.flip_flags);
    put_f32(buf, s.blend_radius);
    put_f32(buf, s.array_smooth);
    // `pad5` stays off this pinned record — see `ScopeEntry::pad5`.
}

fn decode_scope(r: &mut Reader) -> Result<ScopeEntry, DecodeError> {
    let kind = scope_kind_from_u32(r.u32()?)?;
    let read3 =
        |r: &mut Reader| -> Result<[f64; 3], DecodeError> { Ok([r.f64()?, r.f64()?, r.f64()?]) };
    let origin = read3(r)?;
    let axis_x = read3(r)?;
    let axis_y = read3(r)?;
    let axis_z = read3(r)?;
    let flags = r.i32()?;
    let flip_flags = r.i32()?;
    let blend_radius = r.f32()?;
    let array_smooth = r.f32()?;
    Ok(ScopeEntry {
        kind,
        origin,
        axis_x,
        axis_y,
        axis_z,
        flags,
        flip_flags,
        blend_radius,
        array_smooth,
        // Off the wire record (see the field) — derived scopes carry it.
        pad5: 0,
    })
}

pub fn encode_spline(buf: &mut Vec<u8>, sp: &RawCurveSpline) {
    encode_spline_payload(buf, sp, None);
}

/// Append a spline while preserving raw u32 rail joint kinds supplied by a host.
///
/// The typed model keeps its compact u8 joint kinds. Transport hosts may carry
/// any wire value before geometry admission, so this variant overrides only a
/// rail's trailing joint list. Other spline kinds use their ordinary encoding.
pub fn encode_spline_with_section_joints(buf: &mut Vec<u8>, sp: &RawCurveSpline, joints: &[u32]) {
    encode_spline_payload(buf, sp, Some(joints));
}

fn encode_joint_kinds(buf: &mut Vec<u8>, joints: impl ExactSizeIterator<Item = u32>) {
    put_u32(buf, joints.len() as u32);
    for kind in joints {
        put_u32(buf, kind);
    }
}

fn encode_spline_payload(buf: &mut Vec<u8>, sp: &RawCurveSpline, joints: Option<&[u32]>) {
    // kind discriminant + is_cyclic, then the kind-specific payload.
    put_u32(buf, curve_kind_to_u32(sp.kind));
    put_u32(buf, sp.is_cyclic as u32);
    match sp.kind {
        CurveKind::Screw => {
            put_u32(buf, sp.poly_verts.len() as u32);
            for pair in &sp.poly_verts {
                put_f64(buf, pair[0]);
                put_f64(buf, pair[1]);
            }
        }
        CurveKind::Faces => {
            put_u32(buf, sp.segments.len() as u32);
            for seg in &sp.segments {
                for pt in seg {
                    put_f64(buf, pt[0]);
                    put_f64(buf, pt[1]);
                }
            }
        }
        CurveKind::Tube => {
            // 3D segments + per-segment endpoint radii (count == segments).
            put_u32(buf, sp.segments_3d.len() as u32);
            for seg in &sp.segments_3d {
                for pt in seg {
                    put_f64(buf, pt[0]);
                    put_f64(buf, pt[1]);
                    put_f64(buf, pt[2]);
                }
            }
            for r in &sp.seg_radii {
                put_f64(buf, r[0]);
                put_f64(buf, r[1]);
            }
        }
        CurveKind::Revolve => {
            // resolution_u + rounding, then the 2D profile segments.
            put_u32(buf, sp.resolution_u);
            put_f32(buf, sp.rounding);
            put_u32(buf, sp.segments.len() as u32);
            for seg in &sp.segments {
                for pt in seg {
                    put_f64(buf, pt[0]);
                    put_f64(buf, pt[1]);
                }
            }
        }
        CurveKind::Ngon => {
            // Direct rounded polygon: n, then n (x, y) verts, then n radii, then
            // a per-vertex corner-profile list (own count; 0 = all-round), then a
            // per-vertex chamfer-smooth list (own count; empty = all 0).
            put_u32(buf, sp.poly_verts.len() as u32);
            for v in &sp.poly_verts {
                put_f64(buf, v[0]);
                put_f64(buf, v[1]);
            }
            for r in &sp.poly_radii {
                put_f64(buf, *r);
            }
            put_u32(buf, sp.poly_profiles.len() as u32);
            for pr in &sp.poly_profiles {
                put_u32(buf, *pr);
            }
            put_u32(buf, sp.poly_smooths.len() as u32);
            for sm in &sp.poly_smooths {
                put_f64(buf, *sm);
            }
        }
        CurveKind::Text => {
            // n_contours, then per contour: is_cyclic + n_seg + the 2D
            // cubic segments (same point layout as the faces kind).
            put_u32(buf, sp.contours.len() as u32);
            for c in &sp.contours {
                put_u32(buf, c.is_cyclic as u32);
                put_u32(buf, c.segments.len() as u32);
                for seg in &c.segments {
                    for pt in seg {
                        put_f64(buf, pt[0]);
                        put_f64(buf, pt[1]);
                    }
                }
            }
        }
        CurveKind::Rail => {
            // The tube's payload — 3D segments, then per-segment endpoint
            // scales — then per-segment endpoint twists (all three counts
            // the segments'), then the section: sides, mirror, inner, and
            // its line with a count of its own.
            put_u32(buf, sp.segments_3d.len() as u32);
            for seg in &sp.segments_3d {
                for pt in seg {
                    put_f64(buf, pt[0]);
                    put_f64(buf, pt[1]);
                    put_f64(buf, pt[2]);
                }
            }
            for r in &sp.seg_radii {
                put_f64(buf, r[0]);
                put_f64(buf, r[1]);
            }
            for w in &sp.seg_twists {
                put_f64(buf, w[0]);
                put_f64(buf, w[1]);
            }
            put_u32(buf, sp.section_sides);
            put_u32(buf, sp.section_mirror as u32);
            put_f64(buf, sp.section_inner);
            put_u32(buf, sp.section_line.len() as u32);
            for p in &sp.section_line {
                put_f64(buf, p[0]);
                put_f64(buf, p[1]);
            }
            if let Some(joints) = joints {
                encode_joint_kinds(buf, joints.iter().copied());
            } else {
                encode_joint_kinds(buf, sp.section_joints.iter().map(|&kind| u32::from(kind)));
            }
            // (ESDL21) whether a point's scale keeps the section's height.
            put_u32(buf, u32::from(sp.section_keep_height));
        }
    }
}

fn read_segs_2d(r: &mut Reader, n_seg: usize) -> Result<Vec<[[f64; 2]; 4]>, DecodeError> {
    let mut segments = Vec::with_capacity(r.cap(n_seg));
    for _ in 0..n_seg {
        let mut seg = [[0.0f64; 2]; 4];
        for pt in &mut seg {
            pt[0] = r.f64()?;
            pt[1] = r.f64()?;
        }
        segments.push(seg);
    }
    Ok(segments)
}

fn decode_spline(r: &mut Reader) -> Result<RawCurveSpline, DecodeError> {
    let kind = curve_kind_from_u32(r.u32()?)?;
    let is_cyclic = r.u32()? != 0;
    match kind {
        CurveKind::Screw => {
            let n = r.u32()? as usize;
            let mut poly_verts = Vec::with_capacity(r.cap(n));
            for _ in 0..n {
                poly_verts.push([r.f64()?, r.f64()?]);
            }
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                poly_verts,
                ..Default::default()
            })
        }
        CurveKind::Faces => {
            let n_seg = r.u32()? as usize;
            let segments = read_segs_2d(r, n_seg)?;
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                segments,
                ..Default::default()
            })
        }
        CurveKind::Tube => {
            let n_seg = r.u32()? as usize;
            let mut segments_3d = Vec::with_capacity(r.cap(n_seg));
            for _ in 0..n_seg {
                let mut seg = [[0.0f64; 3]; 4];
                for pt in &mut seg {
                    pt[0] = r.f64()?;
                    pt[1] = r.f64()?;
                    pt[2] = r.f64()?;
                }
                segments_3d.push(seg);
            }
            let mut seg_radii = Vec::with_capacity(r.cap(n_seg));
            for _ in 0..n_seg {
                seg_radii.push([r.f64()?, r.f64()?]);
            }
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                segments_3d,
                seg_radii,
                ..Default::default()
            })
        }
        CurveKind::Revolve => {
            let resolution_u = r.u32()?;
            let rounding = r.f32()?;
            let n_seg = r.u32()? as usize;
            let segments = read_segs_2d(r, n_seg)?;
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                segments,
                resolution_u,
                rounding,
                ..Default::default()
            })
        }
        CurveKind::Ngon => {
            let n = r.u32()? as usize;
            let mut poly_verts = Vec::with_capacity(r.cap(n));
            for _ in 0..n {
                poly_verts.push([r.f64()?, r.f64()?]);
            }
            let mut poly_radii = Vec::with_capacity(r.cap(n));
            for _ in 0..n {
                poly_radii.push(r.f64()?);
            }
            let np = r.u32()? as usize;
            let mut poly_profiles = Vec::with_capacity(r.cap(np));
            for _ in 0..np {
                poly_profiles.push(r.u32()?);
            }
            let ns = r.u32()? as usize;
            let mut poly_smooths = Vec::with_capacity(r.cap(ns));
            for _ in 0..ns {
                poly_smooths.push(r.f64()?);
            }
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                poly_verts,
                poly_radii,
                poly_profiles,
                poly_smooths,
                ..Default::default()
            })
        }
        CurveKind::Text => {
            let n_c = r.u32()? as usize;
            let mut contours = Vec::with_capacity(r.cap(n_c));
            for _ in 0..n_c {
                let c_cyclic = r.u32()? != 0;
                let n_seg = r.u32()? as usize;
                let segments = read_segs_2d(r, n_seg)?;
                contours.push(RawTextContour {
                    is_cyclic: c_cyclic,
                    segments,
                });
            }
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                contours,
                ..Default::default()
            })
        }
        CurveKind::Rail => {
            let n_seg = r.u32()? as usize;
            let mut segments_3d = Vec::with_capacity(r.cap(n_seg));
            for _ in 0..n_seg {
                let mut seg = [[0.0f64; 3]; 4];
                for pt in &mut seg {
                    pt[0] = r.f64()?;
                    pt[1] = r.f64()?;
                    pt[2] = r.f64()?;
                }
                segments_3d.push(seg);
            }
            let mut seg_radii = Vec::with_capacity(r.cap(n_seg));
            for _ in 0..n_seg {
                seg_radii.push([r.f64()?, r.f64()?]);
            }
            let mut seg_twists = Vec::with_capacity(r.cap(n_seg));
            for _ in 0..n_seg {
                seg_twists.push([r.f64()?, r.f64()?]);
            }
            let section_sides = r.u32()?;
            let section_mirror = r.u32()? != 0;
            let section_inner = r.f64()?;
            let n_line = r.u32()? as usize;
            let mut section_line = Vec::with_capacity(r.cap(n_line));
            for _ in 0..n_line {
                section_line.push([r.f64()?, r.f64()?]);
            }
            let n_joints = r.u32()? as usize;
            let mut section_joints = Vec::with_capacity(r.cap(n_joints));
            for _ in 0..n_joints {
                // (A kind the builder does not know is a corner there.)
                section_joints.push(u8::try_from(r.u32()?).unwrap_or(u8::MAX));
            }
            let section_keep_height = match r.u32()? {
                0 => false,
                1 => true,
                // (Any other value is no flag: refused like an unknown kind.)
                _ => return Err(DecodeError::OutOfBounds),
            };
            Ok(RawCurveSpline {
                kind,
                is_cyclic,
                segments_3d,
                seg_radii,
                seg_twists,
                section_line,
                section_sides,
                section_inner,
                section_mirror,
                section_joints,
                section_keep_height,
                ..Default::default()
            })
        }
    }
}

/// Canonical method-style ESDL21 encoding.
pub trait EsdlEncode {
    #[must_use]
    fn encode_esdl(&self) -> Vec<u8>;
}

impl EsdlEncode for SceneDelta {
    fn encode_esdl(&self) -> Vec<u8> {
        encode_scene_delta(self)
    }
}

/// Canonical ESDL21 encoder for topology-preserving primitive patches.
/// Existing callers keep this two-argument API; it emits no WORLD-transform
/// patches.
#[must_use]
pub fn encode_scene_delta_envelope(delta: &SceneDelta, prim_patches: &[RawPrimPatch]) -> Vec<u8> {
    encode_scene_delta_envelope_with_world_transforms(delta, prim_patches, &[])
}

/// Encode the canonical ESDL21 envelope, including a mixed primitive +
/// rigid world-transform transaction. Tables and payloads are ordered
/// primitive patch, world-transform patch, then full-chain upsert. Each scalar
/// is written explicitly little-endian and payload offsets are 16-byte aligned,
/// independent of host ABI layout.
#[must_use]
pub fn encode_scene_delta_envelope_with_world_transforms(
    delta: &SceneDelta,
    prim_patches: &[RawPrimPatch],
    world_transform_patches: &[RawWorldTransformPatch],
) -> Vec<u8> {
    encode_payload(delta, prim_patches, world_transform_patches)
}

/// Metadata for one primitive patch; the caller appends its encoded primitive.
#[derive(Clone, Copy, Debug)]
pub struct PrimitivePatchHeader {
    pub base: ObjectId,
    pub prim_index: u32,
    pub expected_obj: ObjectId,
    pub expected_prim_count: u32,
    pub flags: u32,
    pub expected_geometry_generation: u64,
}

impl From<&RawPrimPatch> for PrimitivePatchHeader {
    fn from(patch: &RawPrimPatch) -> Self {
        Self {
            base: patch.base,
            prim_index: patch.prim_index,
            expected_obj: patch.expected_obj,
            expected_prim_count: patch.expected_prim_count,
            flags: patch.flags,
            expected_geometry_generation: patch.expected_geometry_generation,
        }
    }
}

/// Metadata for one full-chain upsert; counts describe its appended records.
#[derive(Clone, Copy, Debug)]
pub struct UpsertHeader {
    pub base: ObjectId,
    pub kind: ChainKind,
    pub content_hash: u64,
    pub prim_count: usize,
    pub modifier_count: usize,
    pub scope_count: usize,
    pub curve_spline_count: usize,
}

impl From<&RawChainDelta> for UpsertHeader {
    fn from(chain: &RawChainDelta) -> Self {
        Self {
            base: chain.base,
            kind: chain.kind,
            content_hash: chain.content_hash,
            prim_count: chain.prims.len(),
            modifier_count: chain.modifiers.len(),
            scope_count: chain.scopes.len(),
            curve_spline_count: chain.curve_splines.len(),
        }
    }
}

struct PrimPatchMeta {
    header: PrimitivePatchHeader,
    data_offset: u32,
}

struct WorldTransformPatchMeta {
    main_id: ObjectId,
    flags: u32,
    expected_geometry_generation: u64,
    data_offset: u32,
}

struct UpsertMeta {
    header: UpsertHeader,
    data_offset: u32,
}

/// A streaming ESDL21 envelope with the same tables and alignment as typed encoding.
///
/// Append primitive patches, then world-transform patches, then full upserts to
/// produce the canonical byte order. Payload buffers accept already encoded
/// records, so a host can reuse cached record bytes without parsing them. The
/// caller supplies the counts and complete record encodings: transport does not
/// admit geometry or reinterpret numeric lanes.
#[derive(Default)]
pub struct SceneDeltaWriter {
    data: Vec<u8>,
    patch_metas: Vec<PrimPatchMeta>,
    world_transform_metas: Vec<WorldTransformPatchMeta>,
    upsert_metas: Vec<UpsertMeta>,
}

impl SceneDeltaWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Start an aligned primitive-patch payload and return its append buffer.
    pub fn primitive_patch_payload(&mut self, header: PrimitivePatchHeader) -> &mut Vec<u8> {
        pad_to(&mut self.data, 16);
        self.patch_metas.push(PrimPatchMeta {
            header,
            data_offset: self.data.len() as u32,
        });
        &mut self.data
    }

    /// Append an aligned world-transform payload, retaining every f64 bit.
    pub fn world_transform_patch(&mut self, patch: &RawWorldTransformPatch) {
        pad_to(&mut self.data, 16);
        self.world_transform_metas.push(WorldTransformPatchMeta {
            main_id: patch.main_id,
            flags: patch.flags,
            expected_geometry_generation: patch.expected_geometry_generation,
            data_offset: self.data.len() as u32,
        });
        for value in patch.main_world_matrix {
            put_f64(&mut self.data, value);
        }
    }

    /// Start an aligned upsert payload and return its append buffer.
    ///
    /// Append its chain prefix, primitives, modifiers, scopes, splines, Mix
    /// field and profile-source table in that order.
    pub fn upsert_payload(&mut self, header: UpsertHeader) -> &mut Vec<u8> {
        pad_to(&mut self.data, 16);
        self.upsert_metas.push(UpsertMeta {
            header,
            data_offset: self.data.len() as u32,
        });
        &mut self.data
    }

    /// Assemble the canonical header, removal list, tables and shared payload.
    #[must_use]
    pub fn finish(self, full_resync: bool, removed: &[ObjectId]) -> Vec<u8> {
        let table_bytes = self.patch_metas.len() * PRIM_PATCH_HEADER_BYTES
            + self.world_transform_metas.len() * WORLD_TRANSFORM_PATCH_HEADER_BYTES
            + self.upsert_metas.len() * UPSERT_HEADER_BYTES;
        let header_bytes = (HEADER_BYTES + HEADER_PAD + removed.len() * 4).next_multiple_of(16);
        let mut buf = Vec::with_capacity(header_bytes + table_bytes + self.data.len());
        put_u32(&mut buf, ESDL_MAGIC);
        put_u32(&mut buf, ESDL_FORMAT_VERSION);
        put_u32(&mut buf, if full_resync { 1 } else { 0 });
        put_u32(&mut buf, removed.len() as u32);
        put_u32(&mut buf, self.upsert_metas.len() as u32);
        let total_pos = buf.len();
        put_u32(&mut buf, 0);
        put_u32(&mut buf, self.patch_metas.len() as u32);
        put_u32(&mut buf, self.world_transform_metas.len() as u32);

        for id in removed {
            put_u32(&mut buf, id.0);
        }
        pad_to(&mut buf, 16);

        debug_assert_eq!((buf.len() + table_bytes) % 16, 0);
        for meta in &self.patch_metas {
            let header = &meta.header;
            put_u32(&mut buf, header.base.0);
            put_u32(&mut buf, header.prim_index);
            put_u32(&mut buf, header.expected_obj.0);
            put_u32(&mut buf, header.expected_prim_count);
            put_u32(&mut buf, header.flags);
            put_u32(&mut buf, meta.data_offset);
            put_u64(&mut buf, header.expected_geometry_generation);
        }
        for meta in &self.world_transform_metas {
            put_u32(&mut buf, meta.main_id.0);
            put_u32(&mut buf, meta.flags);
            put_u64(&mut buf, meta.expected_geometry_generation);
            put_u32(&mut buf, meta.data_offset);
            put_u32(&mut buf, 0);
            put_u32(&mut buf, 0);
            put_u32(&mut buf, 0);
        }
        for meta in &self.upsert_metas {
            let header = &meta.header;
            put_u32(&mut buf, header.base.0);
            put_u32(
                &mut buf,
                match header.kind {
                    ChainKind::Chain => 0,
                    ChainKind::Standalone => 1,
                },
            );
            put_u32(&mut buf, (header.content_hash & 0xFFFF_FFFF) as u32);
            put_u32(&mut buf, (header.content_hash >> 32) as u32);
            put_u32(&mut buf, header.prim_count as u32);
            put_u32(&mut buf, header.modifier_count as u32);
            put_u32(&mut buf, header.scope_count as u32);
            put_u32(&mut buf, header.curve_spline_count as u32);
            put_u32(&mut buf, meta.data_offset);
            for _ in 0..7 {
                put_u32(&mut buf, 0);
            }
        }

        buf.extend_from_slice(&self.data);
        let total = buf.len() as u32;
        buf[total_pos..total_pos + 4].copy_from_slice(&total.to_le_bytes());
        buf
    }
}

/// Append a chain's modifier ranges and source object identities.
pub fn encode_chain_prefix(
    buf: &mut Vec<u8>,
    modifier_ranges: &[(usize, usize)],
    object_names: &[ObjectId],
) {
    put_u32(buf, modifier_ranges.len() as u32);
    for &(start, count) in modifier_ranges {
        put_u32(buf, start as u32);
        put_u32(buf, count as u32);
    }
    put_u32(buf, object_names.len() as u32);
    for name in object_names {
        put_u32(buf, name.0);
    }
}

/// Append the complete ESDL21 profile-source table without geometry admission.
pub fn encode_profile_sources(
    buf: &mut Vec<u8>,
    sources: &[eas3l_model::profile::RawProfileSource],
) {
    profile::encode(buf, sources);
}

fn encode_payload(
    delta: &SceneDelta,
    prim_patches: &[RawPrimPatch],
    world_transform_patches: &[RawWorldTransformPatch],
) -> Vec<u8> {
    let mut writer = SceneDeltaWriter {
        patch_metas: Vec::with_capacity(prim_patches.len()),
        world_transform_metas: Vec::with_capacity(world_transform_patches.len()),
        upsert_metas: Vec::with_capacity(delta.dirty.len()),
        ..Default::default()
    };
    for patch in prim_patches {
        encode_raw_prim(
            writer.primitive_patch_payload(PrimitivePatchHeader::from(patch)),
            &patch.prim,
        );
    }
    for patch in world_transform_patches {
        writer.world_transform_patch(patch);
    }
    for chain in &delta.dirty {
        let data = writer.upsert_payload(UpsertHeader::from(chain));
        encode_chain_prefix(data, &chain.modifier_ranges, &chain.object_names);
        for prim in &chain.prims {
            encode_raw_prim(data, prim);
        }
        for modifier in &chain.modifiers {
            encode_raw_modifier(data, modifier);
        }
        for scope in &chain.scopes {
            encode_scope(data, scope);
        }
        for spline in &chain.curve_splines {
            encode_spline(data, spline);
        }
        encode_mix(data, &chain.mix);
        encode_profile_sources(data, &chain.profile_sources);
    }
    writer.finish(delta.full_resync, &delta.removed)
}

/// Decode an ESDL21 envelope, including primitive and
/// world-transform patches. Rejects bad offsets/count arithmetic before
/// constructing payload readers.
pub fn decode_scene_delta_envelope(bytes: &[u8]) -> Result<SceneDeltaEnvelope, DecodeError> {
    if bytes.len() < HEADER_BYTES + HEADER_PAD {
        return Err(DecodeError::TooShort);
    }
    let mut r = Reader::at(bytes, 0);
    let magic = r.u32()?;
    if magic != ESDL_MAGIC {
        return Err(DecodeError::BadMagic(magic));
    }
    let version = r.u32()?;
    if version != ESDL_FORMAT_VERSION {
        return Err(DecodeError::BadVersion(version));
    }
    let kind = r.u32()?;
    let removed_count = r.u32()? as usize;
    let upsert_count = r.u32()? as usize;
    let total = r.u32()? as usize;
    if total != bytes.len() {
        return Err(DecodeError::LengthMismatch);
    }
    let prim_patch_count = r.u32()? as usize;
    let world_transform_patch_count = r.u32()? as usize;

    let removed_bytes = removed_count
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(DecodeError::OutOfBounds)?;
    r.need(removed_bytes)?;
    let mut removed = Vec::with_capacity(r.cap(removed_count));
    for _ in 0..removed_count {
        removed.push(ObjectId(r.u32()?));
    }
    r.align(16);

    let patch_table_start = r.pos;
    let patch_table_bytes = prim_patch_count
        .checked_mul(PRIM_PATCH_HEADER_BYTES)
        .ok_or(DecodeError::OutOfBounds)?;
    let world_transform_table_start = patch_table_start
        .checked_add(patch_table_bytes)
        .ok_or(DecodeError::OutOfBounds)?;
    let world_transform_table_bytes = world_transform_patch_count
        .checked_mul(WORLD_TRANSFORM_PATCH_HEADER_BYTES)
        .ok_or(DecodeError::OutOfBounds)?;
    let upsert_table_start = world_transform_table_start
        .checked_add(world_transform_table_bytes)
        .ok_or(DecodeError::OutOfBounds)?;
    let upsert_table_bytes = upsert_count
        .checked_mul(UPSERT_HEADER_BYTES)
        .ok_or(DecodeError::OutOfBounds)?;
    let data_region_start = upsert_table_start
        .checked_add(upsert_table_bytes)
        .ok_or(DecodeError::OutOfBounds)?;
    if data_region_start > bytes.len() {
        return Err(DecodeError::OutOfBounds);
    }

    // Every record's data is bounded by the next payload, independent of
    // table order. A forged trailing profile count cannot consume a neighbor.
    let mut payload_starts = Vec::new();
    if upsert_count != 0 {
        for (table, count, stride, offset_word) in [
            (
                patch_table_start,
                prim_patch_count,
                PRIM_PATCH_HEADER_BYTES,
                5,
            ),
            (
                world_transform_table_start,
                world_transform_patch_count,
                WORLD_TRANSFORM_PATCH_HEADER_BYTES,
                4,
            ),
            (upsert_table_start, upsert_count, UPSERT_HEADER_BYTES, 8),
        ] {
            for index in 0..count {
                let offset_pos = table + index * stride + offset_word * 4;
                let mut header = Reader::at(bytes, offset_pos);
                let start = data_region_start
                    .checked_add(header.u32()? as usize)
                    .ok_or(DecodeError::OutOfBounds)?;
                if start > bytes.len() {
                    return Err(DecodeError::OutOfBounds);
                }
                payload_starts.push(start);
            }
        }
        payload_starts.sort_unstable();
        payload_starts.dedup();
    }

    let mut prim_patches = Vec::with_capacity(r.cap(prim_patch_count));
    for p in 0..prim_patch_count {
        let header_start = patch_table_start
            .checked_add(
                p.checked_mul(PRIM_PATCH_HEADER_BYTES)
                    .ok_or(DecodeError::OutOfBounds)?,
            )
            .ok_or(DecodeError::OutOfBounds)?;
        let mut hr = Reader::at(bytes, header_start);
        let base = ObjectId(hr.u32()?);
        let prim_index = hr.u32()?;
        let expected_obj = ObjectId(hr.u32()?);
        let expected_prim_count = hr.u32()?;
        let flags = hr.u32()?;
        let data_offset = hr.u32()? as usize;
        let expected_geometry_generation = hr.u64()?;
        let payload_start = data_region_start
            .checked_add(data_offset)
            .ok_or(DecodeError::OutOfBounds)?;
        if payload_start > bytes.len() {
            return Err(DecodeError::OutOfBounds);
        }
        let mut pr = Reader::at(bytes, payload_start);
        let prim = decode_raw_prim(&mut pr)?;
        prim_patches.push(RawPrimPatch {
            base,
            prim_index,
            expected_obj,
            expected_prim_count,
            flags,
            expected_geometry_generation,
            prim,
        });
    }

    let mut world_transform_patches = Vec::with_capacity(r.cap(world_transform_patch_count));
    for p in 0..world_transform_patch_count {
        let header_start = world_transform_table_start
            .checked_add(
                p.checked_mul(WORLD_TRANSFORM_PATCH_HEADER_BYTES)
                    .ok_or(DecodeError::OutOfBounds)?,
            )
            .ok_or(DecodeError::OutOfBounds)?;
        let mut hr = Reader::at(bytes, header_start);
        let main_id = ObjectId(hr.u32()?);
        let flags = hr.u32()?;
        let expected_geometry_generation = hr.u64()?;
        let data_offset = hr.u32()? as usize;
        let _pad0 = hr.u32()?;
        let _pad1 = hr.u32()?;
        let _pad2 = hr.u32()?;
        let payload_start = data_region_start
            .checked_add(data_offset)
            .ok_or(DecodeError::OutOfBounds)?;
        if payload_start > bytes.len() {
            return Err(DecodeError::OutOfBounds);
        }
        let mut pr = Reader::at(bytes, payload_start);
        let mut main_world_matrix = [0.0; 16];
        for value in &mut main_world_matrix {
            *value = pr.f64()?;
        }
        world_transform_patches.push(RawWorldTransformPatch {
            main_id,
            flags,
            expected_geometry_generation,
            main_world_matrix,
        });
    }

    let mut dirty = Vec::with_capacity(r.cap(upsert_count));
    for u in 0..upsert_count {
        let header_start = upsert_table_start
            .checked_add(
                u.checked_mul(UPSERT_HEADER_BYTES)
                    .ok_or(DecodeError::OutOfBounds)?,
            )
            .ok_or(DecodeError::OutOfBounds)?;
        let mut hr = Reader::at(bytes, header_start);
        let obj_id = hr.u32()?;
        let kind_u = hr.u32()?;
        let ch_lo = hr.u32()? as u64;
        let ch_hi = hr.u32()? as u64;
        let prim_count = hr.u32()? as usize;
        let modifier_count = hr.u32()? as usize;
        let scope_count = hr.u32()? as usize;
        let curve_spline_count = hr.u32()? as usize;
        let data_offset = hr.u32()? as usize;
        let payload_start = data_region_start
            .checked_add(data_offset)
            .ok_or(DecodeError::OutOfBounds)?;
        if payload_start > bytes.len() {
            return Err(DecodeError::OutOfBounds);
        }
        let next = payload_starts.partition_point(|&start| start <= payload_start);
        let payload_end = payload_starts.get(next).copied().unwrap_or(bytes.len());
        let mut pr = Reader::at(&bytes[..payload_end], payload_start);
        // ranges.
        let n_ranges = pr.u32()? as usize;
        let mut modifier_ranges = Vec::with_capacity(pr.cap(n_ranges));
        for _ in 0..n_ranges {
            let s = pr.u32()? as usize;
            let c = pr.u32()? as usize;
            modifier_ranges.push((s, c));
        }
        let n_names = pr.u32()? as usize;
        let mut object_names = Vec::with_capacity(pr.cap(n_names));
        for _ in 0..n_names {
            object_names.push(ObjectId(pr.u32()?));
        }
        let mut prims = Vec::with_capacity(pr.cap(prim_count));
        for _ in 0..prim_count {
            prims.push(decode_raw_prim(&mut pr)?);
        }
        let mut modifiers = Vec::with_capacity(pr.cap(modifier_count));
        for _ in 0..modifier_count {
            modifiers.push(decode_raw_modifier(&mut pr)?);
        }
        let mut scopes = Vec::with_capacity(pr.cap(scope_count));
        for _ in 0..scope_count {
            scopes.push(decode_scope(&mut pr)?);
        }
        let mut curve_splines = Vec::with_capacity(pr.cap(curve_spline_count));
        for _ in 0..curve_spline_count {
            curve_splines.push(decode_spline(&mut pr)?);
        }
        let mix = decode_mix(&mut pr)?;
        let profile_sources = profile::decode(&mut pr)?;
        dirty.push(RawChainDelta {
            profile_sources,
            base: ObjectId(obj_id),
            kind: if kind_u == 1 {
                ChainKind::Standalone
            } else {
                ChainKind::Chain
            },
            content_hash: ch_lo | (ch_hi << 32),
            prims,
            modifiers,
            modifier_ranges,
            scopes,
            curve_splines,
            object_names,
            mix,
        });
    }

    Ok(SceneDeltaEnvelope {
        delta: SceneDelta {
            dirty,
            removed,
            full_resync: kind == 1,
        },
        prim_patches,
        world_transform_patches,
    })
}

/// Decode a full-chain-only ESDL blob. Evaluator/mesher consumers cannot apply
/// a resident primitive or world-transform patch in isolation, so they fail
/// loud instead of silently evaluating the stale or incomplete scene.
pub fn decode_scene_delta(bytes: &[u8]) -> Result<SceneDelta, DecodeError> {
    let envelope = decode_scene_delta_envelope(bytes)?;
    if !envelope.prim_patches.is_empty() {
        return Err(DecodeError::PrimitivePatchesUnsupported);
    }
    if !envelope.world_transform_patches.is_empty() {
        return Err(DecodeError::WorldTransformPatchesUnsupported);
    }
    Ok(envelope.delta)
}

/// Encode a model delta into canonical little-endian ESDL21.
#[must_use]
pub fn encode_scene_delta(delta: &SceneDelta) -> Vec<u8> {
    encode_scene_delta_envelope(delta, &[])
}
