//! ESDL21's complete profile table. Tags are explicit wire identities, never
//! Rust enum ordinals. Geometry remains untrusted until compiler admission.

use super::{put_f64, put_u32, put_u64, DecodeError, Reader};
use eas3l_model::profile::{
    ProfileAxisClosure, ProfileBoolean, ProfileBoundaryLoop, ProfileBoundarySpan,
    ProfileInstruction, ProfileLift, ProfileOp, ProfileOrigin, ProfileProgramV1,
    ProfileSpanGeometry, RawProfileSource,
};

fn put_len(buf: &mut Vec<u8>, len: usize) {
    put_u32(
        buf,
        u32::try_from(len).expect("profile wire length exceeds u32"),
    );
}

fn put_string(buf: &mut Vec<u8>, value: &str) {
    put_len(buf, value.len());
    buf.extend_from_slice(value.as_bytes());
}

fn put_point(buf: &mut Vec<u8>, point: [f64; 2]) {
    for value in point {
        put_f64(buf, value);
    }
}

pub(super) fn encode(buf: &mut Vec<u8>, sources: &[RawProfileSource]) {
    put_len(buf, sources.len());
    for source in sources {
        put_u32(buf, source.prim_index);
        put_f64(buf, source.units_to_model);
        match source.lift {
            ProfileLift::Extrusion {
                depth,
                offset,
                cap_rounding,
                cap_profile,
                cap_smooth,
            } => {
                put_u32(buf, 0);
                put_f64(buf, depth);
                put_f64(buf, offset);
                put_f64(buf, cap_rounding);
                // ESDL 21: the rims' edge profile and its Smooth.
                put_u32(buf, cap_profile);
                put_f64(buf, cap_smooth);
            }
            ProfileLift::Revolution { axis_u, closure } => {
                put_u32(buf, 1);
                put_f64(buf, axis_u);
                put_u32(
                    buf,
                    match closure {
                        ProfileAxisClosure::Field => 0,
                        ProfileAxisClosure::Material => 1,
                    },
                );
            }
        }
        let program = &source.program;
        put_string(buf, &program.format);
        put_u32(buf, program.version);
        put_string(buf, &program.units);
        put_len(buf, program.instructions.len());
        for instruction in &program.instructions {
            put_string(buf, &instruction.id);
            put_len(buf, instruction.source_ids.len());
            for id in &instruction.source_ids {
                put_string(buf, id);
            }
            match &instruction.op {
                ProfileOp::Circle { center, radius } => {
                    put_u32(buf, 0);
                    put_point(buf, *center);
                    put_f64(buf, *radius);
                }
                ProfileOp::Box {
                    center,
                    half_extents,
                } => {
                    put_u32(buf, 1);
                    put_point(buf, *center);
                    put_point(buf, *half_extents);
                }
                ProfileOp::HalfPlane { origin, normal } => {
                    put_u32(buf, 2);
                    put_point(buf, *origin);
                    put_point(buf, *normal);
                }
                ProfileOp::Boundary {
                    loops,
                    operation_id,
                } => {
                    put_u32(buf, 3);
                    put_string(buf, operation_id);
                    put_len(buf, loops.len());
                    for boundary in loops {
                        put_len(buf, boundary.spans.len());
                        for span in &boundary.spans {
                            match &span.source_id {
                                None => put_u32(buf, 0),
                                Some(id) => {
                                    put_u32(buf, 1);
                                    put_string(buf, id);
                                }
                            }
                            put_string(buf, &span.role);
                            match span.geometry {
                                ProfileSpanGeometry::Line { start, end } => {
                                    put_u32(buf, 0);
                                    put_point(buf, start);
                                    put_point(buf, end);
                                }
                                ProfileSpanGeometry::Arc {
                                    start,
                                    end,
                                    center,
                                    clockwise,
                                } => {
                                    put_u32(buf, 1);
                                    put_point(buf, start);
                                    put_point(buf, end);
                                    put_point(buf, center);
                                    put_u32(buf, u32::from(clockwise));
                                }
                            }
                            put_f64(buf, span.parameter_start);
                            put_f64(buf, span.parameter_end);
                        }
                    }
                }
                ProfileOp::Combine {
                    boolean,
                    a,
                    b,
                    width,
                } => {
                    put_u32(buf, 4);
                    put_u32(
                        buf,
                        match boolean {
                            ProfileBoolean::Union => 0,
                            ProfileBoolean::Difference => 1,
                            ProfileBoolean::Intersection => 2,
                            ProfileBoolean::SmoothUnion => 3,
                            ProfileBoolean::SmoothDifference => 4,
                            ProfileBoolean::SmoothIntersection => 5,
                        },
                    );
                    put_u32(buf, *a);
                    put_u32(buf, *b);
                    put_f64(buf, *width);
                }
            }
        }
        put_u32(buf, program.output_slot);
        put_string(buf, &program.output_id);
        match &program.origin {
            None => put_u32(buf, 0),
            Some(origin) => {
                put_u32(buf, 1);
                put_string(buf, &origin.document_id);
                put_u64(buf, origin.revision);
                put_string(buf, &origin.authoring_output_id);
            }
        }
    }
}

impl Reader<'_> {
    /// Back the entire declared minimum payload before reserving its records.
    /// There is no separate semantic cap in the transport layer.
    fn profile_records<T>(&mut self, minimum_bytes: usize) -> Result<(usize, Vec<T>), DecodeError> {
        let count = self.u32()? as usize;
        self.need(
            count
                .checked_mul(minimum_bytes)
                .ok_or(DecodeError::OutOfBounds)?,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| DecodeError::OutOfBounds)?;
        Ok((count, values))
    }

    fn profile_string(&mut self) -> Result<String, DecodeError> {
        let len = self.u32()? as usize;
        self.need(len)?;
        let value = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
            .map_err(|_| DecodeError::InvalidUtf8)?;
        self.pos += len;
        let mut owned = String::new();
        owned
            .try_reserve_exact(len)
            .map_err(|_| DecodeError::OutOfBounds)?;
        owned.push_str(value);
        Ok(owned)
    }

    fn profile_point(&mut self) -> Result<[f64; 2], DecodeError> {
        Ok([self.f64()?, self.f64()?])
    }

    fn profile_bool(&mut self, name: &'static str) -> Result<bool, DecodeError> {
        match self.u32()? {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(DecodeError::InvalidProfileTag(name, value)),
        }
    }
}

pub(super) fn decode(r: &mut Reader<'_>) -> Result<Vec<RawProfileSource>, DecodeError> {
    // Empty strings/instruction lists/origin are structurally representable.
    let (count, mut sources) = r.profile_records(56)?;
    for _ in 0..count {
        let prim_index = r.u32()?;
        let units_to_model = r.f64()?;
        let lift = match r.u32()? {
            0 => ProfileLift::Extrusion {
                depth: r.f64()?,
                offset: r.f64()?,
                cap_rounding: r.f64()?,
                cap_profile: r.u32()?,
                cap_smooth: r.f64()?,
            },
            1 => ProfileLift::Revolution {
                axis_u: r.f64()?,
                closure: match r.u32()? {
                    0 => ProfileAxisClosure::Field,
                    1 => ProfileAxisClosure::Material,
                    value => return Err(DecodeError::InvalidProfileTag("axis closure", value)),
                },
            },
            value => return Err(DecodeError::InvalidProfileTag("lift", value)),
        };
        let format = r.profile_string()?;
        let version = r.u32()?;
        let units = r.profile_string()?;
        let (instruction_count, mut instructions) = r.profile_records(20)?;
        for _ in 0..instruction_count {
            let id = r.profile_string()?;
            let (source_count, mut source_ids) = r.profile_records(4)?;
            for _ in 0..source_count {
                source_ids.push(r.profile_string()?);
            }
            let op = match r.u32()? {
                0 => ProfileOp::Circle {
                    center: r.profile_point()?,
                    radius: r.f64()?,
                },
                1 => ProfileOp::Box {
                    center: r.profile_point()?,
                    half_extents: r.profile_point()?,
                },
                2 => ProfileOp::HalfPlane {
                    origin: r.profile_point()?,
                    normal: r.profile_point()?,
                },
                3 => {
                    let operation_id = r.profile_string()?;
                    let (loop_count, mut loops) = r.profile_records(4)?;
                    for _ in 0..loop_count {
                        let (span_count, mut spans) = r.profile_records(60)?;
                        for _ in 0..span_count {
                            let source_id = if r.profile_bool("span source presence")? {
                                Some(r.profile_string()?)
                            } else {
                                None
                            };
                            let role = r.profile_string()?;
                            let geometry = match r.u32()? {
                                0 => ProfileSpanGeometry::Line {
                                    start: r.profile_point()?,
                                    end: r.profile_point()?,
                                },
                                1 => ProfileSpanGeometry::Arc {
                                    start: r.profile_point()?,
                                    end: r.profile_point()?,
                                    center: r.profile_point()?,
                                    clockwise: r.profile_bool("arc clockwise")?,
                                },
                                value => {
                                    return Err(DecodeError::InvalidProfileTag(
                                        "span geometry",
                                        value,
                                    ))
                                }
                            };
                            spans.push(ProfileBoundarySpan {
                                source_id,
                                role,
                                geometry,
                                parameter_start: r.f64()?,
                                parameter_end: r.f64()?,
                            });
                        }
                        loops.push(ProfileBoundaryLoop { spans });
                    }
                    ProfileOp::Boundary {
                        loops,
                        operation_id,
                    }
                }
                4 => {
                    let boolean = match r.u32()? {
                        0 => ProfileBoolean::Union,
                        1 => ProfileBoolean::Difference,
                        2 => ProfileBoolean::Intersection,
                        3 => ProfileBoolean::SmoothUnion,
                        4 => ProfileBoolean::SmoothDifference,
                        5 => ProfileBoolean::SmoothIntersection,
                        value => return Err(DecodeError::InvalidProfileTag("Boolean", value)),
                    };
                    ProfileOp::Combine {
                        boolean,
                        a: r.u32()?,
                        b: r.u32()?,
                        width: r.f64()?,
                    }
                }
                value => return Err(DecodeError::InvalidProfileTag("operation", value)),
            };
            instructions.push(ProfileInstruction { id, source_ids, op });
        }
        let output_slot = r.u32()?;
        let output_id = r.profile_string()?;
        let origin = if r.profile_bool("origin presence")? {
            Some(ProfileOrigin {
                document_id: r.profile_string()?,
                revision: r.u64()?,
                authoring_output_id: r.profile_string()?,
            })
        } else {
            None
        };
        sources.push(RawProfileSource {
            prim_index,
            units_to_model,
            lift,
            program: ProfileProgramV1 {
                format,
                version,
                units,
                instructions,
                output_slot,
                output_id,
                origin,
            },
        });
    }
    Ok(sources)
}
