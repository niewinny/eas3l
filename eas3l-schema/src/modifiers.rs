//! Modifier slot kind.
//!
//! Wire format stored in `ModifierEntry.modifier_type` and the
//! `"modifier_type"` field of the Python modifier dict. Distinct from
//! [`crate::BooleanOp`] (which is the *operation kind* selected inside
//! a Boolean modifier).

#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ModifierType {
    Boolean = 0,
    Mirror = 1,
    Solidify = 2,
    Array = 3,
    /// Surface displacement (called "Displace" in Python UI).
    Emboss = 4,
    Twist = 5,
    Bend = 6,
    /// Planar cut: intersect the accumulated field with a half-space
    /// whose frame comes from an external object (origin + local Z).
    Bisect = 7,
    /// Revolve (lathe): domain deform sweeping the cross-section's
    /// profile half-plane 360° around a local axis. Same slot-entry
    /// vehicle as Twist/Bend (`flags` = axis, `blend_radius` = radial
    /// offset); compiles to `OP_REVOLVE`.
    Revolve = 8,
    /// Extrude (RETIRED from Python — kept compilable for wire
    /// stability; a straight two-point SWEEP covers it): domain deform
    /// that cuts the shape at an anchor plane and inserts a straight
    /// section along a local axis. Same slot-entry vehicle as
    /// Twist/Bend/Revolve (`flags` = axis, `blend_radius` = length,
    /// `flip_flags` = one-sided/symmetric mode); compiles to
    /// `OP_ELONGATE`.
    Extrude = 9,
    /// CAD path sweep: the owner shape is carried along the item's own
    /// point path (gizmo-edited, per-corner fillet arcs sampled at
    /// extraction). The home frame rides `slot_entry` (`flip_flags` bit 2
    /// marks the path form, bit 0 = cyclic) and the path nodes ride
    /// `fence_entries` (>= 2, each with bit 2 set); compiles to a scope
    /// with `OP_CURVE_SWEEP`. Two RETIRED forms stay compilable for wire
    /// stability (Python no longer emits them): the surface-to-surface
    /// Loft (chain target + exactly ONE fence entry -> `OP_LOFT` fold)
    /// and the legacy target-driven stretch (no fence -> one
    /// `OP_ELONGATE` scope).
    Sweep = 10,
    /// Lattice (FFD cage) domain deform driven by a Blender Lattice
    /// object. The cage frame rides `slot_entry` (`flags` = packed
    /// resolution u|v<<8|w<<16, `flip_flags` = packed per-axis
    /// interpolation types, `blend_radius` = falloff band width) and the
    /// deformed control points ride `fence_entries` (4 cage-local points
    /// per entry in the vec4 xyz lanes); compiles to a scope with
    /// `OP_LATTICE`. Rest positions are analytic from the resolution.
    Lattice = 11,
    /// Periodic TPMS infill clipped to the accumulated solid. Its inverse
    /// pattern frame rides `slot_entry`; wall / shell / offset ride the
    /// three blend scalars. Evaluates the source field exactly once.
    Infill = 12,
    /// Linear radial taper over the resolved source-axis interval.
    Taper = 13,
    /// Finite repetition of a complete accumulated field prefix. Distinct
    /// from `Array`'s legacy point-domain fold. This source descriptor does
    /// not imply compiler or evaluator support on its own.
    FieldArray = 14,
}

impl ModifierType {
    pub const COUNT: usize = 15;

    pub const ALL: [ModifierType; Self::COUNT] = [
        Self::Boolean,
        Self::Mirror,
        Self::Solidify,
        Self::Array,
        Self::Emboss,
        Self::Twist,
        Self::Bend,
        Self::Bisect,
        Self::Revolve,
        Self::Extrude,
        Self::Sweep,
        Self::Lattice,
        Self::Infill,
        Self::Taper,
        Self::FieldArray,
    ];

    /// Stable Python-side enum string. Note: the Python UI label for
    /// `Emboss` is "Displace" — UI strings drift from wire format
    /// elsewhere in Blender addons and this is a known mismatch.
    #[must_use]
    pub fn py_name(self) -> &'static str {
        match self {
            Self::Boolean => "BOOLEAN",
            Self::Mirror => "MIRROR",
            Self::Solidify => "SOLIDIFY",
            Self::Array => "ARRAY",
            Self::Emboss => "EMBOSS",
            Self::Twist => "TWIST",
            Self::Bend => "BEND",
            Self::Bisect => "BISECT",
            Self::Revolve => "REVOLVE",
            Self::Extrude => "EXTRUDE",
            Self::Sweep => "SWEEP",
            Self::Lattice => "LATTICE",
            Self::Infill => "INFILL",
            Self::Taper => "TAPER",
            Self::FieldArray => "FIELD_ARRAY",
        }
    }

    /// Shared shader-side identifier (e.g. `MOD_BOOLEAN`).
    #[must_use]
    fn shader_name(self) -> &'static str {
        match self {
            Self::Boolean => "MOD_BOOLEAN",
            Self::Mirror => "MOD_MIRROR",
            Self::Solidify => "MOD_SOLIDIFY",
            Self::Array => "MOD_ARRAY",
            Self::Emboss => "MOD_EMBOSS",
            Self::Twist => "MOD_TWIST",
            Self::Bend => "MOD_BEND",
            Self::Bisect => "MOD_BISECT",
            Self::Revolve => "MOD_REVOLVE",
            Self::Extrude => "MOD_EXTRUDE",
            Self::Sweep => "MOD_SWEEP",
            Self::Lattice => "MOD_LATTICE",
            Self::Infill => "MOD_INFILL",
            Self::Taper => "MOD_TAPER",
            Self::FieldArray => "MOD_FIELD_ARRAY",
        }
    }

    /// WGSL form: `const MOD_BOOLEAN: u32 = 0u;`.
    #[must_use]
    pub fn wgsl_define(self) -> String {
        format!("const {}: u32 = {}u;", self.shader_name(), self as u32)
    }
}

impl TryFrom<u32> for ModifierType {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            v if v == Self::Boolean as u32 => Ok(Self::Boolean),
            v if v == Self::Mirror as u32 => Ok(Self::Mirror),
            v if v == Self::Solidify as u32 => Ok(Self::Solidify),
            v if v == Self::Array as u32 => Ok(Self::Array),
            v if v == Self::Emboss as u32 => Ok(Self::Emboss),
            v if v == Self::Twist as u32 => Ok(Self::Twist),
            v if v == Self::Bend as u32 => Ok(Self::Bend),
            v if v == Self::Bisect as u32 => Ok(Self::Bisect),
            v if v == Self::Revolve as u32 => Ok(Self::Revolve),
            v if v == Self::Extrude as u32 => Ok(Self::Extrude),
            v if v == Self::Sweep as u32 => Ok(Self::Sweep),
            v if v == Self::Lattice as u32 => Ok(Self::Lattice),
            v if v == Self::Infill as u32 => Ok(Self::Infill),
            v if v == Self::Taper as u32 => Ok(Self::Taper),
            v if v == Self::FieldArray as u32 => Ok(Self::FieldArray),
            _ => Err(()),
        }
    }
}

pub const MOD_BOOLEAN: u32 = ModifierType::Boolean as u32;
pub const MOD_MIRROR: u32 = ModifierType::Mirror as u32;
pub const MOD_SOLIDIFY: u32 = ModifierType::Solidify as u32;
pub const MOD_ARRAY: u32 = ModifierType::Array as u32;
pub const MOD_EMBOSS: u32 = ModifierType::Emboss as u32;
pub const MOD_TWIST: u32 = ModifierType::Twist as u32;
pub const MOD_BEND: u32 = ModifierType::Bend as u32;
pub const MOD_BISECT: u32 = ModifierType::Bisect as u32;
pub const MOD_REVOLVE: u32 = ModifierType::Revolve as u32;
pub const MOD_EXTRUDE: u32 = ModifierType::Extrude as u32;
pub const MOD_SWEEP: u32 = ModifierType::Sweep as u32;
pub const MOD_LATTICE: u32 = ModifierType::Lattice as u32;
pub const MOD_INFILL: u32 = ModifierType::Infill as u32;
pub const MOD_TAPER: u32 = ModifierType::Taper as u32;
pub const MOD_FIELD_ARRAY: u32 = ModifierType::FieldArray as u32;
