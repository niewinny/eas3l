//! Compiled scope geometry. Frame provenance never becomes a raw ESDL tag.

/// A compiler scope, including the forward frame of one field occurrence.
/// Legacy variants mirror the source model so existing compiled call sites
/// retain their names; only compiled tapes can contain `FieldFrame`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScopeKind {
    Mirror,
    Array,
    CircleArray,
    Twist,
    Taper,
    Bend,
    Bisect,
    Revolve,
    Elongate,
    PathSweep,
    Lattice,
    PathSweepHome,
    Infill,
    /// One forward rigid copy pose, with source-modifier and copy identity.
    FieldFrame {
        modifier_index: usize,
        copy_index: usize,
    },
}

/// Canonical scope-table view parallel to the encoded scope-slot stream.
/// Its legacy field/lane meanings are identical to `eas3l_model::ScopeEntry`.
/// For a FieldFrame, origin is translation and axes are forward R columns.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeEntry {
    pub kind: ScopeKind,
    pub origin: [f64; 3],
    pub axis_x: [f64; 3],
    pub axis_y: [f64; 3],
    pub axis_z: [f64; 3],
    pub flags: i32,
    pub flip_flags: i32,
    pub blend_radius: f32,
    pub array_smooth: f32,
    pub pad5: i32,
}

impl From<eas3l_model::ScopeKind> for ScopeKind {
    fn from(kind: eas3l_model::ScopeKind) -> Self {
        use eas3l_model::ScopeKind as Raw;
        match kind {
            Raw::Mirror => Self::Mirror,
            Raw::Array => Self::Array,
            Raw::CircleArray => Self::CircleArray,
            Raw::Twist => Self::Twist,
            Raw::Taper => Self::Taper,
            Raw::Bend => Self::Bend,
            Raw::Bisect => Self::Bisect,
            Raw::Revolve => Self::Revolve,
            Raw::Elongate => Self::Elongate,
            Raw::PathSweep => Self::PathSweep,
            Raw::Lattice => Self::Lattice,
            Raw::PathSweepHome => Self::PathSweepHome,
            Raw::Infill => Self::Infill,
        }
    }
}

impl From<&eas3l_model::ScopeEntry> for ScopeEntry {
    fn from(raw: &eas3l_model::ScopeEntry) -> Self {
        Self {
            kind: raw.kind.into(),
            origin: raw.origin,
            axis_x: raw.axis_x,
            axis_y: raw.axis_y,
            axis_z: raw.axis_z,
            flags: raw.flags,
            flip_flags: raw.flip_flags,
            blend_radius: raw.blend_radius,
            array_smooth: raw.array_smooth,
            pad5: raw.pad5,
        }
    }
}

impl From<eas3l_model::ScopeEntry> for ScopeEntry {
    fn from(raw: eas3l_model::ScopeEntry) -> Self {
        Self::from(&raw)
    }
}
