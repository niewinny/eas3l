//! Pure field snippets. Consumers select mutually exclusive tagged arms before
//! shader validation, just as they select resource bindings and entry points.

use crate::QueryHost;

/// Independent compiled-tape requirements. These do not enable the legacy
/// nearest-neighbor Array fold or any extra field walk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FieldAxes {
    pub frames: bool,
    pub union_n: bool,
    pub framed_lattice: bool,
    /// Flat analytic Phi/solid instructions; never a nested evaluator.
    pub profiles: bool,
}

impl FieldAxes {
    pub const NONE: Self = Self {
        frames: false,
        union_n: false,
        framed_lattice: false,
        profiles: false,
    };
    pub const ALL: Self = Self {
        frames: true,
        union_n: true,
        framed_lattice: true,
        profiles: true,
    };

    /// Lattice bookkeeping exists only for an active frame/N-way tape.
    /// A standalone metadata bit must not retain unused scratch or refer to
    /// a field flag whose declaration was composed out.
    pub const fn normalized(self) -> Self {
        Self {
            framed_lattice: self.framed_lattice && (self.frames || self.union_n),
            ..self
        }
    }

    pub const fn field_tape(self) -> bool {
        self.frames || self.union_n || self.profiles
    }

    pub fn from_instructions(tape: &[eas3l_schema::tape::InstructionEntry]) -> Self {
        use eas3l_schema::opcodes::*;
        let mut out = Self::NONE;
        let mut lattice = false;
        for instruction in tape {
            match instruction.op_type as u32 {
                OP_FRAME_ENTER | OP_FRAME_EXIT => out.frames = true,
                OP_SMOOTH_UNION_N => out.union_n = true,
                OP_LATTICE => lattice = true,
                OP_PROFILE_LEAF | OP_PROFILE_COMBINE | OP_PROFILE_LIFT => out.profiles = true,
                _ => {}
            }
        }
        out.framed_lattice = (out.frames || out.union_n) && lattice;
        out
    }
}

/// Cut every unused arm and scratch declaration before shader validation.
/// Existing owner/gradient cuts independently remove their nested frame code.
pub fn strip_field_regions(source: &str, axes: FieldAxes) -> String {
    let axes = axes.normalized();
    let mut source = source.to_owned();
    if !axes.frames {
        source = strip_regions(&source, "field-frame");
    } else {
        source = strip_regions(&source, "lean-field-frame");
    }
    if !axes.union_n {
        source = strip_regions(&source, "field-union-n");
    }
    if !axes.framed_lattice {
        source = strip_regions(&source, "field-lattice");
    }
    if !axes.profiles {
        source = strip_regions(&source, "profile-program");
    }
    if !axes.field_tape() {
        source = strip_regions(&source, "field-tape");
    } else {
        source = strip_regions(&source, "lean-field-tape");
    }
    source
}

pub const WGSL_PRIMITIVES_HEAD: &str = concat!(
    include_str!("wgsl/primitives/analytic.wgsl"),
    include_str!("wgsl/primitives/tapered_box.wgsl"),
    include_str!("wgsl/primitives/screw.wgsl"),
    include_str!("wgsl/primitives/curves.wgsl"),
);
pub const WGSL_CURVE_FACES_SINGLE: &str = include_str!("wgsl/primitives/curve_faces_single.wgsl");
pub const WGSL_CURVE_FACES_MULTI: &str = include_str!("wgsl/primitives/curve_faces_multi.wgsl");
pub const WGSL_PRIMITIVES_TAIL: &str = concat!(
    include_str!("wgsl/primitives/curves_tail.wgsl"),
    include_str!("wgsl/primitives/eval.wgsl"),
);
pub const WGSL_BOOLEANS: &str = concat!(
    include_str!("wgsl/booleans/ops.wgsl"),
    include_str!("wgsl/booleans/warps.wgsl"),
    include_str!("wgsl/booleans/ffd.wgsl"),
);
pub const WGSL_MIRROR: &str = include_str!("wgsl/mirror.wgsl");
pub const WGSL_MATERIAL_BLEND: &str = include_str!("wgsl/material_blend.wgsl");
pub const WGSL_ACCESSORS: &str = include_str!("wgsl/texture_helpers/accessors.wgsl");
pub const WGSL_VM_TEMPLATE: &str = include_str!("wgsl/texture_helpers/vm.wgsl");
pub const WGSL_FIELD_TAPE: &str = include_str!("wgsl/texture_helpers/field_tape.wgsl");
pub const WGSL_PROFILE: &str = include_str!("wgsl/profile.wgsl");
/// A sketch on its plane, drawn by a host's draw call: [`sketch_display`] is the whole module.
pub const WGSL_SKETCH_DISPLAY: &str = include_str!("wgsl/sketch_display.wgsl");
pub const WGSL_MESH_GRID_TEMPLATE: &str = include_str!("wgsl/mesh_grid_sampler.wgsl");

/// Instantiate the field VM without adding a helper function or query call.
pub fn texture_helpers(host: QueryHost<'_>) -> String {
    assert!(!host.owner_crease_tolerance_expression.trim().is_empty());
    let mut result = String::from(WGSL_ACCESSORS);
    result.push_str(WGSL_FIELD_TAPE);
    let profile = strip_regions(WGSL_PROFILE, "sketch-vertex-cache");
    result.push_str(&strip_regions(&profile, "sketch-display"));
    result.push_str(&WGSL_VM_TEMPLATE.replace(
        "{{EASEL_OWNER_CREASE_TOLERANCE}}",
        host.owner_crease_tolerance_expression,
    ));
    result
}

/// The complete sketch display module: its entry point, its rows and the profile field, whose
/// nearest-span lines only this composition keeps. A solid's lift is the VM's alone.
pub fn sketch_display() -> String {
    let profile = strip_regions(WGSL_PROFILE, "profile-loop-cull");
    let profile = strip_regions(&profile, "profile-lift");
    format!("{WGSL_SKETCH_DISPLAY}\n{profile}")
}

/// Instantiate grid sampling with consumer-selected WGSL resource declarations.
/// Declarations must define `meshGridData` and `meshGridMeta` with the layouts
/// described in the template. `MESH_GRID_MAX_SLOTS` is a host capacity constant.
pub fn mesh_grid_sampler(resource_declarations: &str) -> String {
    WGSL_MESH_GRID_TEMPLATE.replace("{{EASEL_MESH_GRID_BINDINGS}}", resource_declarations)
}

/// Remove tagged source regions before shader compilation.
pub fn strip_regions(src: &str, tag: &str) -> String {
    let begin_marker = format!("// [{tag}:begin]");
    let end_marker = format!("// [{tag}:end]");
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(begin) = rest.find(&begin_marker) {
        let line_start = rest[..begin].rfind('\n').map_or(0, |i| i + 1);
        let kept = &rest[..line_start];
        assert!(
            !kept.contains(&end_marker),
            "{tag} region closed but never opened"
        );
        let body_start = begin + begin_marker.len();
        let end = rest[body_start..]
            .find(&end_marker)
            .map(|i| body_start + i)
            .unwrap_or_else(|| panic!("{tag} region opened but never closed"));
        assert!(
            !rest[body_start..end].contains(&begin_marker),
            "{tag} regions must not nest"
        );
        let after_end = end + end_marker.len();
        let line_end = rest[after_end..]
            .find('\n')
            .map_or(rest.len(), |i| after_end + i + 1);
        out.push_str(kept);
        rest = &rest[line_end..];
    }
    assert!(
        !rest.contains(&end_marker),
        "{tag} region closed but never opened"
    );
    out.push_str(rest);
    out
}

/// The kernels keep their blend-floor and full-turn literals, so composed WGSL
/// stays byte for byte; this pins every such site to `eas3l_schema`'s
/// constants, and the total count of the `0.0001` spelling per module so a new
/// site is a conscious decision (the rest are other quantities: rounding,
/// bevel and cap sizes, lengths, a shell thickness).
#[cfg(test)]
mod shared_threshold_tests {
    use super::*;
    use eas3l_schema::booleans::HARD_BLEND_FLOOR;
    use eas3l_schema::primitives::REVOLVE_FULL_TURN;

    fn count(text: &str, pattern: &str) -> usize {
        text.matches(pattern).count()
    }

    #[test]
    fn every_blend_floor_and_full_turn_site_prints_the_schema_constant() {
        let floor = format!("{HARD_BLEND_FLOOR}");
        assert_eq!(floor, "0.0001", "the WGSL literal spelling");
        // (module, [(left side and operator, sites)], every `0.0001` in it).
        // The other `0.0001`s are other quantities (cap, bevel and rounding size
        // floors, length and thickness guards). A moved total means a site to
        // classify by hand.
        let table: [(&str, &str, &[(&str, usize)], usize); 6] = [
            ("booleans", WGSL_BOOLEANS, &[("k <", 20), ("s <", 2)], 22),
            ("mirror", WGSL_MIRROR, &[("k <", 1), ("smoothK >", 1)], 2),
            (
                "primitives head",
                WGSL_PRIMITIVES_HEAD,
                &[("k <", 4), ("s <", 2)],
                25,
            ),
            ("primitives tail", WGSL_PRIMITIVES_TAIL, &[("k <", 1)], 10),
            ("accessors", WGSL_ACCESSORS, &[("k <", 1)], 1),
            (
                "vm",
                WGSL_VM_TEMPLATE,
                &[
                    ("arrayNeighborSmooth >", 2),
                    ("cr <", 1),
                    ("ins.aux1 >=", 1),
                    ("ins.blend <", 2),
                    ("k >", 3),
                    ("kRaw >", 1),
                    ("w <", 1),
                ],
                12,
            ),
        ];
        for (name, text, sites, total) in table {
            for (lhs, n) in sites {
                let pattern = format!("{lhs} {floor}");
                assert_eq!(count(text, &pattern), *n, "{name}: `{pattern}`");
            }
            assert_eq!(count(text, &floor), total, "{name}: every `{floor}`");
        }
        let turn = format!("(angle >= {REVOLVE_FULL_TURN})");
        assert_eq!(turn, "(angle >= 6.2831)", "the WGSL literal spelling");
        assert_eq!(
            count(WGSL_PRIMITIVES_TAIL, &turn),
            2,
            "sdCurveRevolve(Grad)"
        );
    }
}
