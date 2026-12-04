//! Lossless selected-program export into portable, untrusted model records.

use crate::compiler::CompiledProfile;
use crate::{Result, SketchError};
use eas3l_model::profile::{
    ProfileBoolean, ProfileBoundaryLoop, ProfileBoundarySpan, ProfileInstruction, ProfileOp,
    ProfileOrigin, ProfileProgramV1, ProfileSpanGeometry,
};
use eas3l_sdf::field2::{Boolean2, Op2, Program2, Span2};

fn slot(value: usize) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| SketchError::new("CAPACITY", "profile program slot exceeds u32 capacity"))
}

fn boolean(value: Boolean2) -> ProfileBoolean {
    match value {
        Boolean2::Union => ProfileBoolean::Union,
        Boolean2::Intersection => ProfileBoolean::Intersection,
        Boolean2::Difference => ProfileBoolean::Difference,
        Boolean2::SmoothUnion => ProfileBoolean::SmoothUnion,
        Boolean2::SmoothIntersection => ProfileBoolean::SmoothIntersection,
        Boolean2::SmoothDifference => ProfileBoolean::SmoothDifference,
    }
}

/// Copy the actual validated numeric tape, without reinterpretation or fitting.
///
/// Units are a label, not a conversion. The importing common compiler performs
/// all payload validation; exported metadata never supplies trusted guarantees.
pub fn export_program(
    program: &Program2,
    units: impl Into<String>,
    origin: Option<ProfileOrigin>,
) -> Result<ProfileProgramV1> {
    let instructions = program
        .instructions()
        .iter()
        .map(|instruction| {
            let op = match &instruction.op {
                Op2::Circle { center, radius } => ProfileOp::Circle {
                    center: *center,
                    radius: *radius,
                },
                Op2::Box {
                    center,
                    half_extents,
                } => ProfileOp::Box {
                    center: *center,
                    half_extents: *half_extents,
                },
                Op2::HalfPlane { origin, normal } => ProfileOp::HalfPlane {
                    origin: *origin,
                    normal: *normal,
                },
                Op2::Boundary(region) => ProfileOp::Boundary {
                    loops: region
                        .loops
                        .iter()
                        .map(|loop_| ProfileBoundaryLoop {
                            spans: loop_
                                .spans
                                .iter()
                                .map(|span| ProfileBoundarySpan {
                                    source_id: span.source_id.clone(),
                                    role: span.role.clone(),
                                    geometry: match span.geometry {
                                        Span2::Line(line) => ProfileSpanGeometry::Line {
                                            start: line.start,
                                            end: line.end,
                                        },
                                        Span2::Arc(arc) => ProfileSpanGeometry::Arc {
                                            start: arc.start,
                                            end: arc.end,
                                            center: arc.center,
                                            clockwise: arc.clockwise,
                                        },
                                    },
                                    parameter_start: span.parameter_start,
                                    parameter_end: span.parameter_end,
                                })
                                .collect(),
                        })
                        .collect(),
                    operation_id: region.operation_id.clone(),
                },
                Op2::Combine { kind, a, b, width } => ProfileOp::Combine {
                    boolean: boolean(*kind),
                    a: slot(*a)?,
                    b: slot(*b)?,
                    width: *width,
                },
            };
            Ok(ProfileInstruction {
                id: instruction.id.clone(),
                source_ids: instruction.source_ids.clone(),
                op,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut exported = ProfileProgramV1::new(
        units,
        instructions,
        slot(program.output_slot())?,
        program.output_id(),
    );
    exported.origin = origin;
    Ok(exported)
}

impl CompiledProfile {
    /// Export the selected field, including its explicit clipping when present.
    pub fn export_program(&self) -> Result<ProfileProgramV1> {
        export_program(
            &self.program,
            self.model.document.units.clone(),
            Some(ProfileOrigin {
                document_id: self.model.id().into(),
                revision: self.model.revision(),
                authoring_output_id: self.output_id.clone(),
            }),
        )
    }
}

#[cfg(test)]
#[path = "program_export_tests.rs"]
mod tests;
