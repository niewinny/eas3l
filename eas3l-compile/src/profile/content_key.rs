//! Stable cache identity, independent of Rust's platform-sized `Hash` stream.
//! Every original source field is framed explicitly; f64 signed zero and all
//! provenance survive. Two domain-separated FNV-1a streams make a fixed 16-byte
//! key without retaining another source serialization. It is not a certificate
//! of source equality or a cryptographic digest.
use eas3l_model::profile::{ProfileBoolean, ProfileOp, ProfileProgramV1, ProfileSpanGeometry};

use super::{ProfileAxisClosure, ProfilePlanLift};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ProfileContentKey([u8; 16]);

impl ProfileContentKey {
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

struct Key([u64; 2]);

impl Key {
    fn new(domain: &[u8]) -> Self {
        let mut key = Self([0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4]);
        key.bytes(domain);
        key
    }
    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            for state in &mut self.0 {
                *state = (*state ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    fn tag(&mut self, tag: u8) {
        self.bytes(&[tag]);
    }
    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
    fn count(&mut self, value: usize) {
        self.u64(value as u64);
    }
    fn text(&mut self, value: &str) {
        self.count(value.len());
        self.bytes(value.as_bytes());
    }
    fn number(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    fn vector<const N: usize>(&mut self, values: [f64; N]) {
        for value in values {
            self.number(value);
        }
    }
    fn finish(self) -> ProfileContentKey {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&self.0[0].to_le_bytes());
        bytes[8..].copy_from_slice(&self.0[1].to_le_bytes());
        ProfileContentKey(bytes)
    }
}

pub(super) fn program(program: &ProfileProgramV1) -> ProfileContentKey {
    let mut key = Key::new(b"easel.profile.program-key.v1");
    key.text(&program.format);
    key.u32(program.version);
    key.text(&program.units);
    key.count(program.instructions.len());
    for instruction in &program.instructions {
        key.text(&instruction.id);
        key.count(instruction.source_ids.len());
        for source in &instruction.source_ids {
            key.text(source);
        }
        match &instruction.op {
            ProfileOp::Circle { center, radius } => {
                key.tag(0);
                key.vector(*center);
                key.number(*radius);
            }
            ProfileOp::Box {
                center,
                half_extents,
            } => {
                key.tag(1);
                key.vector(*center);
                key.vector(*half_extents);
            }
            ProfileOp::HalfPlane { origin, normal } => {
                key.tag(2);
                key.vector(*origin);
                key.vector(*normal);
            }
            ProfileOp::Boundary {
                loops,
                operation_id,
            } => {
                key.tag(3);
                key.text(operation_id);
                key.count(loops.len());
                for boundary in loops {
                    key.count(boundary.spans.len());
                    for span in &boundary.spans {
                        match &span.source_id {
                            Some(source) => {
                                key.tag(1);
                                key.text(source);
                            }
                            None => key.tag(0),
                        }
                        key.text(&span.role);
                        match span.geometry {
                            ProfileSpanGeometry::Line { start, end } => {
                                key.tag(0);
                                key.vector(start);
                                key.vector(end);
                            }
                            ProfileSpanGeometry::Arc {
                                start,
                                end,
                                center,
                                clockwise,
                            } => {
                                key.tag(1);
                                key.vector(start);
                                key.vector(end);
                                key.vector(center);
                                key.tag(u8::from(clockwise));
                            }
                        }
                        key.number(span.parameter_start);
                        key.number(span.parameter_end);
                    }
                }
            }
            ProfileOp::Combine {
                boolean,
                a,
                b,
                width,
            } => {
                key.tag(4);
                key.tag(match boolean {
                    ProfileBoolean::Union => 0,
                    ProfileBoolean::Difference => 1,
                    ProfileBoolean::Intersection => 2,
                    ProfileBoolean::SmoothUnion => 3,
                    ProfileBoolean::SmoothDifference => 4,
                    ProfileBoolean::SmoothIntersection => 5,
                });
                key.u32(*a);
                key.u32(*b);
                key.number(*width);
            }
        }
    }
    key.u32(program.output_slot);
    key.text(&program.output_id);
    match &program.origin {
        Some(origin) => {
            key.tag(1);
            key.text(&origin.document_id);
            key.u64(origin.revision);
            key.text(&origin.authoring_output_id);
        }
        None => key.tag(0),
    }
    key.finish()
}

pub(super) fn lift(program: ProfileContentKey, lift: ProfilePlanLift) -> ProfileContentKey {
    match lift {
        ProfilePlanLift::Extrusion(lift) => {
            let mut key = Key::new(b"easel.profile.lift-key.v1");
            key.bytes(program.as_bytes());
            key.vector([
                lift.units_to_model,
                lift.depth,
                lift.offset,
                lift.cap_rounding,
            ]);
            // (A shaped rim only: a Round one keeps the key it always had.)
            if lift.cap_profile != 0 || lift.cap_smooth.to_bits() != 0 {
                key.tag(1);
                key.u32(lift.cap_profile);
                key.number(lift.cap_smooth);
            }
            key.finish()
        }
        ProfilePlanLift::Revolution(lift) => {
            let mut key = Key::new(b"easel.profile.lift-key.revolution.v1");
            key.bytes(program.as_bytes());
            key.vector([lift.units_to_model, lift.axis_u]);
            key.tag(match lift.closure {
                ProfileAxisClosure::Field => 0,
                ProfileAxisClosure::Material => 1,
            });
            key.finish()
        }
    }
}
