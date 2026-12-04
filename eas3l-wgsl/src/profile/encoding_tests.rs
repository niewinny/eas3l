use super::*;
use eas3l_compile::{
    build_chain,
    ir::{ChainKind, MeshGridRef, ObjectId, RawChainDelta, RawPrim},
};
use eas3l_model::layout::CurveSample;
use eas3l_model::profile::*;

fn node(id: &str, op: ProfileOp) -> ProfileInstruction {
    ProfileInstruction {
        id: id.into(),
        source_ids: vec![format!("source-{id}")],
        op,
    }
}
fn raw(instructions: Vec<ProfileInstruction>) -> RawChainDelta {
    let output = instructions.len() - 1;
    let output_id = instructions[output].id.clone();
    RawChainDelta {
        base: ObjectId(1),
        kind: ChainKind::Standalone,
        content_hash: 0,
        prims: vec![RawPrim {
            obj: ObjectId(1),
            prim_type: PRIM_PROFILE,
            world_matrix: [
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            bbox_center: [0.; 3],
            half_extents: [1.; 3],
            rounding: 0.,
            profile: 0.,
            chamfer_smooth: 0.,
            shape_param: 0.,
            bevel: 0.,
            bevel_profile: 0.,
            bevel_chamfer_smooth: 0.,
            min_scale_unused: 0.,
            curve_cyclic: false,
            curve_vert_start: 0,
            curve_vert_count: 0,
            taper: 0.,
            material_color: [0.2, 0.4, 0.6],
            material_blend: 0.,
            material_mix: 0.,
            curve_plane_matrix: None,
            grid: MeshGridRef::default(),
        }],
        modifiers: vec![],
        modifier_ranges: vec![],
        scopes: vec![],
        curve_splines: vec![],
        profile_sources: vec![RawProfileSource {
            prim_index: 0,
            program: ProfileProgramV1::new("model", instructions, output as u32, output_id),
            units_to_model: 1.,
            lift: ProfileLift::Extrusion {
                depth: 2.,
                offset: -1.,
                cap_rounding: 0.,
                cap_profile: 0,
                cap_smooth: 0.0,
            },
        }],
        object_names: vec![ObjectId(1)],
        mix: None,
    }
}
fn chain(instructions: Vec<ProfileInstruction>) -> Arc<ChainIR> {
    Arc::new(build_chain(&raw(instructions)))
}
fn circle(radius: f64) -> ProfileInstruction {
    node(
        "circle",
        ProfileOp::Circle {
            center: [0.; 2],
            radius,
        },
    )
}
fn receipt(instructions: Vec<ProfileInstruction>) -> Arc<ProfileRowsReceipt> {
    prepare_profile_rows(chain(instructions)).unwrap().unwrap()
}
fn line_loop(points: &[[f64; 2]]) -> ProfileBoundaryLoop {
    ProfileBoundaryLoop {
        spans: points
            .iter()
            .enumerate()
            .map(|(i, &start)| ProfileBoundarySpan {
                source_id: Some(format!("edge-{i}")),
                role: "line".into(),
                geometry: ProfileSpanGeometry::Line {
                    start,
                    end: points[(i + 1) % points.len()],
                },
                parameter_start: 2.,
                parameter_end: 3.,
            })
            .collect(),
    }
}
fn circle_loop(center: [f64; 2], radius: f64, cw: bool) -> ProfileBoundaryLoop {
    let points = [
        [center[0] + radius, center[1]],
        [center[0], center[1] + radius],
        [center[0] - radius, center[1]],
        [center[0], center[1] - radius],
    ];
    let order = if cw { [0, 3, 2, 1] } else { [0, 1, 2, 3] };
    ProfileBoundaryLoop {
        spans: (0..4)
            .map(|i| ProfileBoundarySpan {
                source_id: Some(format!("arc-{i}")),
                role: "authored arc".into(),
                geometry: ProfileSpanGeometry::Arc {
                    start: points[order[i]],
                    end: points[order[(i + 1) % 4]],
                    center,
                    clockwise: cw,
                },
                parameter_start: i as f64,
                parameter_end: i as f64 + 1.,
            })
            .collect(),
    }
}
fn boundary(loops: Vec<ProfileBoundaryLoop>) -> ProfileInstruction {
    node(
        "boundary",
        ProfileOp::Boundary {
            loops,
            operation_id: "original-operation".into(),
        },
    )
}
fn uv(r: &ProfileRowsReceipt, p: [f64; 2]) -> [f64; 2] {
    let c = r.chain.profile_plans[0].as_ref().unwrap().center();
    [p[0] - c[0], p[1] - c[1]]
}

/// Independent ideal-row reader used only in tests. It is not a production
/// fallback and never reconstructs a f64 Arc2 from narrowed data.
struct Reader<'a> {
    rows: &'a [[f32; 4]],
    base: usize,
    vertices: usize,
    spans: usize,
    loops: usize,
    nloops: usize,
    nvertices: usize,
    nspans: usize,
}
impl<'a> Reader<'a> {
    fn new(receipt: &'a ProfileRowsReceipt) -> Self {
        let base = receipt.owner_range(0).unwrap().start as usize;
        let dir = base + receipt.rows[base][2] as usize;
        assert_eq!(receipt.rows[dir][0], 3.0);
        let header = base + receipt.rows[dir][1] as usize;
        Self {
            rows: &receipt.rows,
            base,
            vertices: base + receipt.rows[header + 1][1] as usize,
            spans: base + receipt.rows[header][3] as usize,
            loops: base + receipt.rows[header][2] as usize,
            nloops: receipt.rows[header][0] as usize,
            nvertices: receipt.rows[header + 1][0] as usize,
            nspans: receipt.rows[header][1] as usize,
        }
    }
    /// (vertices, lines, arcs), as the rows hold them.
    fn counts(&self) -> (usize, usize, usize) {
        let spans = &self.rows[self.spans..self.spans + self.nspans];
        let lines = spans.iter().filter(|span| span[0] == 0.0).count();
        (self.nvertices, lines, self.nspans - lines)
    }
    /// The lines no author drew: implicit joins and encoding connectors.
    fn seams(&self) -> usize {
        self.rows[self.spans..self.spans + self.nspans]
            .iter()
            .filter(|span| span[3] == 1.0)
            .count()
    }
    fn vertex(&self, index: usize) -> [f64; 2] {
        let v = self.rows[self.vertices + index];
        if v[0] == 0.0 {
            return [f64::from(v[1]), f64::from(v[2])];
        }
        assert_eq!(v[0], 1.0);
        let data = self.base + v[1] as usize;
        let c = self.rows[data];
        let dirs = self.rows[data + 1];
        let d = if v[2] == 0.0 {
            [f64::from(dirs[0]), f64::from(dirs[1])]
        } else {
            [f64::from(dirs[2]), f64::from(dirs[3])]
        };
        let norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
        [
            f64::from(c[0]) + f64::from(c[2]) * d[0] / norm,
            f64::from(c[1]) + f64::from(c[2]) * d[1] / norm,
        ]
    }
    fn endpoints(&self, index: usize) -> (usize, usize) {
        let s = self.rows[self.spans + index];
        let data = self.base + s[1] as usize;
        let r = self.rows[data + if s[0] == 0.0 { 0 } else { 2 }];
        (r[0] as usize, r[1] as usize)
    }
    fn distance_and_winding(&self, p: [f64; 2]) -> f64 {
        let mut distance = f64::INFINITY;
        let mut winding = 0;
        for li in 0..self.nloops {
            let loop_ = self.rows[self.loops + li];
            let first = loop_[0] as usize;
            let count = loop_[1] as usize;
            for i in first..first + count {
                let dir = self.rows[self.spans + i];
                let data = self.base + dir[1] as usize;
                let (a, b) = self.endpoints(i);
                let a = self.vertex(a);
                let b = self.vertex(b);
                let rising = a[1] <= p[1] && p[1] < b[1];
                let falling = b[1] <= p[1] && p[1] < a[1];
                let d = if dir[0] == 0.0 {
                    let v = [b[0] - a[0], b[1] - a[1]];
                    let len2 = v[0] * v[0] + v[1] * v[1];
                    let t = if len2 == 0.0 {
                        0.0
                    } else {
                        (((p[0] - a[0]) * v[0] + (p[1] - a[1]) * v[1]) / len2).clamp(0., 1.)
                    };
                    if rising || falling {
                        let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                        if x > p[0] {
                            winding += if rising { 1 } else { -1 };
                        }
                    }
                    (p[0] - a[0] - t * v[0]).hypot(p[1] - a[1] - t * v[1])
                } else {
                    let c = self.rows[data];
                    let meta = self.rows[data + 2];
                    let dx = p[0] - f64::from(c[0]);
                    let dy = p[1] - f64::from(c[1]);
                    let r = f64::from(c[2]);
                    if rising || falling {
                        let h = p[1] - f64::from(c[1]);
                        let x = f64::from(c[0])
                            + f64::from(meta[2]) * ((r - h) * (r + h)).max(0.).sqrt();
                        if x > p[0] {
                            winding += if rising { 1 } else { -1 };
                        }
                    }
                    let dirs = self.rows[data + 1];
                    let begin = f64::from(dirs[1]).atan2(f64::from(dirs[0]));
                    let end = f64::from(dirs[3]).atan2(f64::from(dirs[2]));
                    let sign = f64::from(c[3]);
                    let sweep = ((end - begin) * sign).rem_euclid(std::f64::consts::TAU);
                    let angle = ((dy.atan2(dx) - begin) * sign).rem_euclid(std::f64::consts::TAU);
                    if dx == 0. && dy == 0. {
                        r
                    } else if angle <= sweep {
                        (dx.hypot(dy) - r).abs()
                    } else {
                        (p[0] - a[0])
                            .hypot(p[1] - a[1])
                            .min((p[0] - b[0]).hypot(p[1] - b[1]))
                    }
                };
                distance = distance.min(d);
            }
        }
        if winding != 0 || distance == 0.0 {
            -distance
        } else {
            distance
        }
    }
    fn assert_closed(&self) {
        for li in 0..self.nloops {
            let l = self.rows[self.loops + li];
            let first = l[0] as usize;
            let count = l[1] as usize;
            for i in 0..count {
                assert_eq!(
                    self.endpoints(first + i).1,
                    self.endpoints(first + (i + 1) % count).0
                );
            }
        }
    }
}

#[test]
fn analytic_tables_keep_semantic_plan_and_explicit_range_hooks() {
    let r = receipt(vec![circle(1.0)]);
    assert_eq!(r.combined_row_count(), 4);
    assert_eq!(r.rows[0], [1., 1., 2., 4.]);
    assert_eq!(r.rows[2], [0., 3., 1., 0.]);
    assert_eq!(r.rows[3], [0., 0., 1., 0.]);
    assert_eq!(r.chain.prims[0].curve_vert_count, 0);
    let p = r.profile_prim_param(0).unwrap();
    assert_eq!(p.curve_vert_start, 0);
    assert_eq!(p.curve_vert_count, 4);
    assert!(r.owner_range(1).is_none());
    assert!(r.profile_prim_param(1).is_none());
    assert_eq!(r.combined_bytes().len(), 64);
    let _ = receipt(vec![node(
        "box",
        ProfileOp::Box {
            center: [0.1, 0.2],
            half_extents: [0.3, 0.4],
        },
    )]);
}

#[test]
fn combined_stream_encoding_preserves_curve_prefix_and_two_profile_owner_ranges() {
    use eas3l_compile::{compile::RawModifier, CurveKind, RawCurveSpline};
    use std::collections::HashMap;

    let mut source = raw(vec![circle(1.0)]);
    source.kind = ChainKind::Chain;
    let mut ngon = source.prims[0].clone();
    ngon.obj = ObjectId(2);
    ngon.prim_type = eas3l_schema::primitives::PRIM_NGON;
    source.prims.push(ngon);
    source.curve_splines.push(RawCurveSpline {
        kind: CurveKind::Ngon,
        is_cyclic: true,
        poly_verts: vec![[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]],
        poly_radii: vec![0.; 4],
        ..Default::default()
    });
    let mut second = source.prims[0].clone();
    second.obj = ObjectId(3);
    second.world_matrix[12] = 4.;
    source.prims.push(second);
    let mut attachment = source.profile_sources[0].clone();
    attachment.prim_index = 2;
    source.profile_sources.push(attachment);
    source.modifiers = (1..=2)
        .map(|target_idx| RawModifier {
            source_idx: 0,
            target_idx,
            modifier_type: 0,
            operation: 0,
            ..Default::default()
        })
        .collect();
    let chain = Arc::new(build_chain(&source));
    assert!(chain.profile_error.is_none());
    assert!(!chain.truncated);
    let receipt = prepare_profile_rows(chain.clone()).unwrap().unwrap();
    assert!(Arc::ptr_eq(receipt.chain_arc(), &chain));
    let slots = HashMap::new();
    let ordinary = encode::chain_flat_bytes(&chain, &slots);
    let combined = encode::chain_flat_bytes_with_profiles(&receipt, &slots);
    assert_eq!(chain.curve_verts.len(), 13);
    assert_eq!(combined.pv_count, receipt.combined_row_count());
    assert_eq!(combined.curve_verts, receipt.combined_bytes());
    assert_eq!(
        &combined.curve_verts[..ordinary.curve_verts.len()],
        &ordinary.curve_verts
    );
    assert_eq!(combined.prim_matrices, ordinary.prim_matrices);
    assert_eq!(combined.modifiers, ordinary.modifiers);
    assert_eq!(combined.instructions, ordinary.instructions);
    assert_eq!(combined.mirrors, ordinary.mirrors);
    let first = receipt.owner_range(0).unwrap();
    let second = receipt.owner_range(2).unwrap();
    assert!(first.start >= ordinary.pv_count && second.start >= ordinary.pv_count);
    assert!(first.end <= second.start || second.end <= first.start);
    assert_eq!(
        receipt.combined_row_count(),
        ordinary.pv_count + (first.end - first.start) + (second.end - second.start)
    );
    for (owner, primitive) in chain.prims.iter().enumerate() {
        let mut expected = encode::prim_param(primitive, &slots);
        if let Some(range) = receipt.owner_range(owner) {
            assert_eq!(primitive.curve_vert_start, 0);
            assert_eq!(primitive.curve_vert_count, 0);
            expected.curve_vert_start = range.start as i32;
            expected.curve_vert_count = (range.end - range.start) as i32;
        }
        let stride = std::mem::size_of::<abi::PrimParamEntry>();
        assert_eq!(
            &combined.prim_params[owner * stride..(owner + 1) * stride],
            bytemuck::bytes_of(&expected)
        );
    }
    for (count, bytes, stride) in [
        (
            combined.pm_count,
            &combined.prim_matrices,
            std::mem::size_of::<abi::PrimMatrixEntry>(),
        ),
        (
            combined.pp_count,
            &combined.prim_params,
            std::mem::size_of::<abi::PrimParamEntry>(),
        ),
        (
            combined.md_count,
            &combined.modifiers,
            std::mem::size_of::<abi::ModifierEntry>(),
        ),
        (
            combined.ix_count,
            &combined.instructions,
            std::mem::size_of::<abi::InstructionEntry>(),
        ),
        (
            combined.mr_count,
            &combined.mirrors,
            std::mem::size_of::<abi::PrimMirrorEntry>(),
        ),
        (
            combined.pv_count,
            &combined.curve_verts,
            std::mem::size_of::<abi::CurveVert>(),
        ),
    ] {
        assert_eq!(bytes.len(), count as usize * stride);
    }
}

#[test]
fn combined_stream_encoding_retains_the_source_before_an_external_arc_copy_changes() {
    let receipt = receipt(vec![circle(1.0)]);
    let mut later = receipt.chain_arc().clone();
    let slots = std::collections::HashMap::new();
    let original = encode::chain_flat_bytes_with_profiles(&receipt, &slots);
    Arc::make_mut(&mut later).prims[0].inv_matrix[12] = 99.;
    Arc::make_mut(&mut later).prims[0].half_extents = [7.; 3];
    let unchanged = encode::chain_flat_bytes_with_profiles(&receipt, &slots);
    assert!(!Arc::ptr_eq(&later, receipt.chain_arc()));
    assert_eq!(original.prim_matrices, unchanged.prim_matrices);
    assert_eq!(original.prim_params, unchanged.prim_params);
    assert_eq!(original.curve_verts, unchanged.curve_verts);
    assert_ne!(
        original.prim_matrices,
        encode::chain_flat_bytes(&later, &slots).prim_matrices
    );
}

#[test]
fn exact_line_loops_are_closed_and_have_real_row_accounting() {
    let r = receipt(vec![boundary(vec![line_loop(&[
        [-2., -1.],
        [2., -1.],
        [2., 1.],
        [-2., 1.],
    ])])]);
    assert_eq!(r.combined_row_count(), 18);
    let reader = Reader::new(&r);
    assert_eq!(reader.counts(), (4, 4, 0));
    reader.assert_closed();
    assert_eq!(
        [0, 1, 2, 3].map(|i| reader.vertex(i)),
        [[-2., -1.], [2., -1.], [2., 1.], [-2., 1.]]
    );
    assert_eq!(reader.distance_and_winding([0., 0.]), -1.0);
    assert_eq!(reader.distance_and_winding([5., 5.]), 5.0);
}

#[test]
fn analytic_arc_holes_islands_and_nonzero_winding_keep_shared_vertices() {
    let r = receipt(vec![boundary(vec![
        circle_loop([0.; 2], 3., false),
        circle_loop([0.; 2], 1., true),
        circle_loop([7., 0.], 0.5, false),
    ])]);
    let reader = Reader::new(&r);
    reader.assert_closed();
    assert_eq!(reader.distance_and_winding(uv(&r, [0., 0.])), 1.0);
    assert_eq!(reader.distance_and_winding(uv(&r, [2., 0.])), -1.0);
    assert_eq!(reader.distance_and_winding(uv(&r, [7., 0.])), -0.5);
    assert_eq!(reader.counts().1, 0);
    assert_eq!(reader.counts().2, 12);
    let nested = receipt(vec![boundary(vec![
        circle_loop([0.; 2], 3., false),
        circle_loop([0.; 2], 1., false),
    ])]);
    assert_eq!(Reader::new(&nested).distance_and_winding([0., 0.]), -1.0);
}

#[test]
fn nonexact_arc_rows_decode_close_to_the_source_and_connect_to_its_anchors() {
    let r = receipt(vec![boundary(vec![circle_loop(
        [0.123456789, -0.234567891],
        1.23456789,
        false,
    )])]);
    let reader = Reader::new(&r);
    reader.assert_closed();
    // Each of the four arcs reaches its f32 anchors through two connectors.
    assert_eq!(reader.counts().1, 8);
    assert_eq!(reader.counts().2, 4);
    assert_eq!(reader.seams(), 8);
    let plan = r.chain.profile_plans[0].as_ref().unwrap();
    let source = plan.payload().leaf(0).unwrap();
    // Half an f32 step at this size, near enough.
    let bound = 5.4e-8;
    for x in -6..=6 {
        for y in -6..=6 {
            let point = [x as f64 * 0.37, y as f64 * 0.29];
            assert!(
                (source.evaluate(point).unwrap() - reader.distance_and_winding(point)).abs()
                    <= bound,
                "{point:?}"
            );
        }
    }
}

#[test]
fn tolerated_seams_are_actual_counted_records() {
    let gap = 5e-10;
    let mut loop_ = line_loop(&[[0., 0.], [4., 0.], [4., 2.], [0., 2.]]);
    let ProfileSpanGeometry::Line { start, .. } = &mut loop_.spans[1].geometry else {
        unreachable!()
    };
    start[1] = gap;
    let r = receipt(vec![boundary(vec![loop_])]);
    let reader = Reader::new(&r);
    reader.assert_closed();
    assert_eq!(reader.counts(), (4, 4, 0));
    assert_eq!(reader.seams(), 0); // A quantized zero seam has no row.
}

#[test]
fn complete_rows_fit_exactly_and_one_more_row_refuses_without_mutation() {
    let base = chain(vec![boundary(vec![line_loop(&[
        [-2., -1.],
        [2., -1.],
        [2., 1.],
        [-2., 1.],
    ])])]);
    let mut exact = (*base).clone();
    exact.curve_verts = vec![CurveSample { data: [0.; 4] }; MAX_CURVE_VERTS - 18];
    let exact = Arc::new(exact);
    let r = prepare_profile_rows(exact.clone()).unwrap().unwrap();
    assert_eq!(r.combined_row_count(), MAX_CURVE_VERTS as u32);
    assert_eq!(r.owner_range(0).unwrap().start, MAX_CURVE_VERTS as u32 - 18);
    let mut too_many = (*exact).clone();
    too_many.curve_verts.push(CurveSample { data: [0.; 4] });
    assert!(prepare_profile_rows(Arc::new(too_many)).is_err());
    assert!(Arc::ptr_eq(r.chain_arc(), &exact));
    assert_eq!(r.combined_row_count(), MAX_CURVE_VERTS as u32);
}

#[test]
fn closed_loop_boxes_append_after_unchanged_geometry_and_enclose_decoded_arcs() {
    let r = receipt(vec![boundary(vec![
        circle_loop([0.123456789, -0.234567891], 1.23456789, false),
        circle_loop([0.123456789, -0.234567891], 0.3, true),
        line_loop(&[[5., 4.], [7., 4.], [7., 6.], [5., 6.]]),
    ])]);
    let reader = Reader::new(&r);
    reader.assert_closed();
    let header = reader.base + r.rows[reader.base + 2][1] as usize;
    let meta = r.rows[header + 1];
    let boxes = reader.base + meta[3] as usize;
    assert!(meta[2] > 0.0 && meta[2].is_finite());
    assert_eq!(boxes + reader.nloops, r.rows.len());
    for loop_index in 0..reader.nloops {
        let bounds = r.rows[boxes + loop_index];
        let range = r.rows[reader.loops + loop_index];
        for span in range[0] as usize..(range[0] + range[1]) as usize {
            let entry = r.rows[reader.spans + span];
            let (a, b) = reader.endpoints(span);
            for point in [reader.vertex(a), reader.vertex(b)] {
                for axis in 0..2 {
                    assert!(f64::from(bounds[axis]) <= point[axis]);
                    assert!(f64::from(bounds[axis + 2]) >= point[axis]);
                }
            }
            if entry[0] != 0.0 {
                let circle = r.rows[reader.base + entry[1] as usize];
                for axis in 0..2 {
                    assert!(
                        f64::from(bounds[axis]) <= f64::from(circle[axis]) - f64::from(circle[2])
                    );
                    assert!(
                        f64::from(bounds[axis + 2])
                            >= f64::from(circle[axis]) + f64::from(circle[2])
                    );
                }
            }
        }
    }

    let mandatory = r.rows.len() - reader.nloops;
    let mut full = (*r.chain).clone();
    full.curve_verts = vec![CurveSample { data: [0.; 4] }; MAX_CURVE_VERTS - mandatory];
    let fallback = prepare_profile_rows(Arc::new(full)).unwrap().unwrap();
    assert_eq!(fallback.combined_row_count(), MAX_CURVE_VERTS as u32);
    let start = fallback.owner_range(0).unwrap().start as usize;
    let mut expected = r.rows[..mandatory].to_vec();
    expected[0][3] = mandatory as f32;
    expected[2][2] -= reader.nloops as f32;
    expected[header + 1][2] = 0.0;
    expected[header + 1][3] = 0.0;
    let bits = |rows: &[[f32; 4]]| {
        rows.iter()
            .flat_map(|row| row.map(f32::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&fallback.rows[start..]), bits(&expected));
}

#[test]
fn optional_loop_boxes_cannot_consume_a_later_owners_required_rows() {
    let mut source = raw(vec![boundary(vec![
        circle_loop([-3., -4.], 1., false),
        circle_loop([3., 4.], 1., false),
    ])]);
    source.kind = ChainKind::Chain;
    let mut second = source.prims[0].clone();
    second.obj = ObjectId(2);
    second.world_matrix[12] = 4.0;
    source.prims.push(second);
    source.object_names.push(ObjectId(2));
    let mut second = source.profile_sources[0].clone();
    second.prim_index = 1;
    source.profile_sources.push(second);
    source.modifiers.push(eas3l_compile::RawModifier {
        modifier_type: eas3l_schema::modifiers::MOD_BOOLEAN as i32,
        source_idx: 0,
        target_idx: 1,
        operation: eas3l_schema::booleans::BOOL_OP_UNION as i32,
        ..Default::default()
    });
    let chain = Arc::new(build_chain(&source));
    let with_boxes = prepare_profile_rows(chain.clone()).unwrap().unwrap();
    assert!(with_boxes.owner_range(0).is_some());
    assert!(with_boxes.owner_range(1).is_some());
    let mandatory = with_boxes.combined_row_count() as usize - 4;
    let mut full = (*chain).clone();
    full.curve_verts = vec![CurveSample { data: [0.; 4] }; MAX_CURVE_VERTS - mandatory];
    let fallback = prepare_profile_rows(Arc::new(full)).unwrap().unwrap();
    assert_eq!(fallback.combined_row_count(), MAX_CURVE_VERTS as u32);
    for owner in [0, 1] {
        let base = fallback.owner_range(owner).unwrap().start as usize;
        let header = base + fallback.rows[base + 2][1] as usize;
        assert_eq!(fallback.rows[header + 1][2..], [0.0, 0.0]);
    }
}

#[test]
fn no_active_profile_has_no_receipt_or_ordinary_byte_change() {
    let r = raw(vec![boundary(vec![])]);
    let c = Arc::new(build_chain(&r));
    assert!(c.instructions.is_empty());
    let before = encode::chain_flat_bytes(&c, &std::collections::HashMap::new());
    assert!(prepare_profile_rows(c.clone()).unwrap().is_none());
    let after = encode::chain_flat_bytes(&c, &std::collections::HashMap::new());
    assert_eq!(before.curve_verts, after.curve_verts);
    assert_eq!(before.prim_params, after.prim_params);
    assert_eq!(before.pv_count, after.pv_count);
}

#[test]
fn positive_tiny_width_is_not_hardened_and_unrepresentable_width_refuses() {
    let make = |width| {
        vec![
            circle(1.),
            node(
                "other",
                ProfileOp::Circle {
                    center: [1., 0.],
                    radius: 1.,
                },
            ),
            node(
                "smooth",
                ProfileOp::Combine {
                    boolean: ProfileBoolean::SmoothUnion,
                    a: 0,
                    b: 1,
                    width,
                },
            ),
        ]
    };
    let r = receipt(make(1e-8));
    assert!(r.chain.instructions.iter().any(|instruction| {
        instruction.op_type as u32 == OP_PROFILE_COMBINE && instruction.blend > 0.0
    }));
    let c = chain(make(1e-300));
    assert!(c.profile_error.is_none());
    assert!(prepare_profile_rows(c).is_err());
}

#[test]
fn half_plane_row_scales_its_normal_to_a_unit_component() {
    let r = receipt(vec![
        circle(2.0),
        node(
            "plane",
            ProfileOp::HalfPlane {
                origin: [0.1, 0.2],
                normal: [0.6, 0.8],
            },
        ),
        node(
            "clip",
            ProfileOp::Combine {
                boolean: ProfileBoolean::Intersection,
                a: 0,
                b: 1,
                width: 0.0,
            },
        ),
    ]);
    let base = r.owner_range(0).unwrap().start as usize;
    let directory = base + r.rows[base][2] as usize;
    assert_eq!([r.rows[directory][0], r.rows[directory + 1][0]], [0.0, 2.0]);
    let plane = base + r.rows[directory + 1][1] as usize;
    assert_eq!(r.rows[plane], [0.1, 0.2, 0.75, 1.0]);
}

#[test]
fn tolerated_radial_mismatch_near_a_pole_needs_its_conditioning_slack() {
    let end = [1e-5, 1.0];
    let loop_ = ProfileBoundaryLoop {
        spans: vec![
            ProfileBoundarySpan {
                source_id: Some("near-pole".into()),
                role: "arc".into(),
                geometry: ProfileSpanGeometry::Arc {
                    start: [1.0, 0.0],
                    end,
                    center: [0.0; 2],
                    clockwise: false,
                },
                parameter_start: 0.0,
                parameter_end: 1.0,
            },
            ProfileBoundarySpan {
                source_id: None,
                role: "side".into(),
                geometry: ProfileSpanGeometry::Line {
                    start: end,
                    end: [0.0; 2],
                },
                parameter_start: 0.0,
                parameter_end: 1.0,
            },
            ProfileBoundarySpan {
                source_id: None,
                role: "base".into(),
                geometry: ProfileSpanGeometry::Line {
                    start: [0.0; 2],
                    end: [1.0, 0.0],
                },
                parameter_start: 0.0,
                parameter_end: 1.0,
            },
        ],
    };
    let r = receipt(vec![boundary(vec![loop_])]);
    let reader = Reader::new(&r);
    reader.assert_closed();
    let p = uv(&r, [7e-6, 1.0 - 1e-11]);
    let source = r.chain.profile_plans[0]
        .as_ref()
        .unwrap()
        .payload()
        .leaf(0)
        .unwrap()
        .evaluate(p)
        .unwrap();
    let decoded = reader.distance_and_winding(p);
    let difference = (source - decoded).abs();
    assert!(
        difference > 1e-7,
        "fixture must expose the nonlinear pole conditioning"
    );
    // The tolerated radial mismatch moves the circle's root by this, not by
    // the mismatch itself.
    let mismatch = end[0].hypot(end[1]) - 1.0f64;
    let conditioning = (2.0 * mismatch + mismatch * mismatch).sqrt();
    assert!(conditioning > 1e-6);
    assert!(difference <= 3.0 * conditioning);
    eprintln!("PROFILE_POLE_CONDITIONING source={source:e} decoded={decoded:e} difference={difference:e} conditioning={conditioning:e}");
}

#[test]
fn analytic_semicircle_splits_without_chording_or_endpoint_drift() {
    let loop_ = ProfileBoundaryLoop {
        spans: vec![
            ProfileBoundarySpan {
                source_id: Some("half-circle".into()),
                role: "arc".into(),
                geometry: ProfileSpanGeometry::Arc {
                    start: [1., 0.],
                    end: [-1., 0.],
                    center: [0.; 2],
                    clockwise: false,
                },
                parameter_start: 4.,
                parameter_end: 5.,
            },
            ProfileBoundarySpan {
                source_id: Some("diameter".into()),
                role: "line".into(),
                geometry: ProfileSpanGeometry::Line {
                    start: [-1., 0.],
                    end: [1., 0.],
                },
                parameter_start: 6.,
                parameter_end: 7.,
            },
        ],
    };
    let r = receipt(vec![boundary(vec![loop_])]);
    let read = Reader::new(&r);
    assert_eq!(read.counts().1, 1);
    assert_eq!(read.counts().2, 2);
    assert_eq!(read.seams(), 0);
    read.assert_closed();
    // Exact decoded-local half-disc values. The source plan's outward bounds
    // may recenter by an f64 ULP; authored and decoded coordinates are distinct.
    assert_eq!(read.distance_and_winding([0., 0.]), -0.5);
    assert_eq!(read.distance_and_winding([0., -1.]), 0.5);
    for (point, expected) in [([0., 0.5], -0.5), ([0., -0.5], 0.5)] {
        let local = uv(&r, point);
        assert!((read.distance_and_winding(local) - expected).abs() <= 1e-15);
    }
}

#[test]
fn a_span_with_one_f32_point_for_both_ends_is_left_out_of_its_solid() {
    // A line too short for f32 between two that it can hold: the rows are those of the loop
    // without it, not a refusal.
    let whole = [[-2., -1.], [2., -1.], [2., 1.], [1., 1.], [-2., 1.]];
    let expected = receipt(vec![boundary(vec![line_loop(&whole)])]);
    for stub in [1e-10, 1e-13] {
        // In the middle of the loop, as its last span and as its first.
        for (at, point) in [
            (4, [1. + stub, 1.]),
            (5, [-2., -1. + stub]),
            (1, [-2. + stub, -1.]),
        ] {
            let mut points = whole.to_vec();
            points.insert(at, point);
            let found = chain(vec![boundary(vec![line_loop(&points)])]);
            assert!(found.profile_error.is_none(), "{:?}", found.profile_error);
            let found = match prepare_profile_rows(found) {
                Ok(rows) => rows.unwrap(),
                Err(error) => panic!("stub {stub} at {at}: {error}"),
            };
            let read = Reader::new(&found);
            read.assert_closed();
            assert_eq!(read.counts(), (5, 5, 0), "stub {stub} at {at}");
            assert_eq!(read.seams(), 0, "stub {stub} at {at}");
            assert_eq!(found.combined_bytes(), expected.combined_bytes());
        }
    }
    // The same for what is left of an arc: a piece of a unit circle f32 cannot tell from a point.
    // It lies off the loop's middle, where f32 is as coarse as anywhere on it.
    let arc_stub = |sweep: f64| {
        let end = [sweep.cos(), 1. + sweep.sin()];
        ProfileBoundaryLoop {
            spans: vec![
                edge(ProfileSpanGeometry::Line {
                    start: [-1., -1.],
                    end: [1., -1.],
                }),
                edge(ProfileSpanGeometry::Line {
                    start: [1., -1.],
                    end: [1., 1.],
                }),
                edge(ProfileSpanGeometry::Arc {
                    start: [1., 1.],
                    end,
                    center: [0., 1.],
                    clockwise: false,
                }),
                edge(ProfileSpanGeometry::Line {
                    start: end,
                    end: [1., 2.],
                }),
                edge(ProfileSpanGeometry::Line {
                    start: [1., 2.],
                    end: [-1., 2.],
                }),
                edge(ProfileSpanGeometry::Line {
                    start: [-1., 2.],
                    end: [-1., -1.],
                }),
            ],
        }
    };
    let found = chain(vec![boundary(vec![arc_stub(1e-10)])]);
    assert!(found.profile_error.is_none(), "{:?}", found.profile_error);
    let found = prepare_profile_rows(found).unwrap().unwrap();
    let read = Reader::new(&found);
    read.assert_closed();
    assert_eq!(read.counts(), (5, 5, 0));
    assert_eq!(read.seams(), 0);
}

/// Line, counter-clockwise arc, clockwise arc.
#[derive(Clone, Copy, PartialEq)]
enum Piece {
    L,
    Ccw,
    Cw,
}

/// The outline of a real sketch in millimetres: three rectangles and two circles
/// joined, with eleven corner blends. Pieces 16, 20 and 32 are what is left of an edge between two
/// blends that use it up, about a billionth of a millimetre each. Columns: start, end, centre.
#[rustfmt::skip]
const BLENDED_OUTLINE: [(Piece, [f64; 2], [f64; 2], [f64; 2]); 40] = {
    use Piece::{Ccw, Cw, L};
    [
    (Cw, [4357.935530954057, 1009.579442265544], [4299.158253274501, 638.9295112313615], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [4299.158253274501, 638.9295112313615], [3847.8555931278397, -384.5498499711209], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [3847.8555931278397, -384.5498499711209], [2778.9797643356624, -1314.4948548296784], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [2778.9797643356624, -1314.4948548296784], [2239.0000721682536, -1524.0945417222479], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [2239.0000721682536, -1524.0945417222479], [1461.6596303933113, -1629.8867360231425], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [1461.6596303933113, -1629.8867360231425], [144.339496450958, -1314.4948548296775], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [144.339496450958, -1314.4948548296775], [-924.5363323412173, -384.54984997112024], [1461.6596303933113, 1278.8824546573906]),
    (Cw, [-924.5363323412173, -384.54984997112024], [-1297.8109737575303, 358.95844177389506], [1461.6596303933113, 1278.8824546573906]),
    (Ccw, [-1297.8109737575303, 358.95844177389506], [-1686.2635012872483, 638.9295112313612], [-1686.2635012872483, 229.46012155176686]),
    (Ccw, [-1686.2635012869587, 638.9295112313612], [-2095.732890966553, 229.46012155176686], [-1686.2635012869587, 229.46012155176686]),
    (L, [-2095.732890966553, 229.46012155176686], [-2095.732890966553, -384.54984997112115], [0.0, 0.0]),
    (L, [-2095.732890966553, -384.54984997112115], [-2095.732890966553, -689.9275900895943], [0.0, 0.0]),
    (Ccw, [-2095.732890966553, -689.9275900895943], [-256.7354078570713, -2528.925073199076], [-256.7354078570713, -689.9275900895943]),
    (L, [-256.7354078570713, -2528.925073199076], [2239.0000721682536, -2528.925073199076], [0.0, 0.0]),
    (L, [2239.0000721682536, -2528.925073199076], [4667.751079678877, -2528.925073199076], [0.0, 0.0]),
    (Cw, [4667.751079678877, -2528.925073199076], [4927.526113378553, -2788.7001068987524], [4667.751079678877, -2788.7001068987524]),
    (L, [4927.526113378553, -2788.7001068987524], [4927.526113378553, -2788.700106899429], [0.0, 0.0]),
    (Ccw, [4927.526113378553, -2788.700106899429], [5187.301147078229, -3048.4751405991055], [5187.301147078229, -2788.700106899429]),
    (L, [5187.301147078229, -3048.4751405991055], [9449.078802758528, -3048.4751405991055], [0.0, 0.0]),
    (Ccw, [9449.078802758528, -3048.4751405991055], [9673.94261324379, -2823.6113301138435], [9449.078802758528, -2823.6113301138435]),
    (L, [9673.94261324379, -2823.6113301138435], [9673.94261324379, -2823.6113301119312], [0.0, 0.0]),
    (Ccw, [9673.94261324379, -2823.6113301119312], [9427.056598647661, -2599.82849834852], [9449.078802758528, -2823.6113301119312]),
    (Cw, [9427.056598647661, -2599.82849834852], [9277.090032472906, -2607.1897354984367], [9277.090032472906, -1075.9146031057517]),
    (Cw, [9277.090032472906, -2607.1897354984367], [8793.805328718057, -2528.925073199076], [9277.090032472906, -1075.9146031057517]),
    (Cw, [8793.805328718057, -2528.925073199076], [7764.515077447013, -1314.4948548296782], [9277.090032472906, -1075.9146031057517]),
    (Cw, [7764.515077447013, -1314.4948548296782], [7745.814900080221, -1075.9146031057517], [9277.090032472906, -1075.9146031057517]),
    (Cw, [7745.814900080221, -1075.9146031057517], [7910.774435984553, -384.5498499711209], [9277.090032472906, -1075.9146031057517]),
    (Cw, [7910.774435984553, -384.5498499711209], [9277.090032472906, 455.36052928693357], [9277.090032472906, -1075.9146031057517]),
    (Cw, [9277.090032472906, 455.36052928693357], [9673.94261324379, 403.0416370243365], [9277.090032472906, -1075.9146031057517]),
    (Cw, [9673.94261324379, 403.0416370243365], [10643.405628961262, -384.54984997112115], [9277.090032472906, -1075.9146031057517]),
    (Cw, [10643.405628961262, -384.54984997112115], [10794.153184173618, -867.7730050621502], [9277.090032472906, -1075.9146031057517]),
    (Ccw, [10794.153184173618, -867.7730050621502], [11306.35035834266, -1314.4948548296784], [11306.35035834266, -797.4993725996874]),
    (L, [11306.35035834266, -1314.4948548296784], [11306.350358344374, -1314.4948548296784], [0.0, 0.0]),
    (Ccw, [11306.350358344374, -1314.4948548296784], [11823.345840574366, -797.4993725996874], [11306.350358344374, -797.4993725996874]),
    (L, [11823.345840574366, -797.4993725996874], [11823.345840574366, -384.54984997112115], [0.0, 0.0]),
    (L, [11823.345840574366, -384.54984997112115], [11823.345840574366, 298.36773853168165], [0.0, 0.0]),
    (Ccw, [11823.345840574366, 298.36773853168165], [9984.13597934297, 2137.577599763079], [9984.13597934297, 298.36773853168165]),
    (L, [9984.13597934297, 2137.577599763079], [9673.942613243791, 2137.577599763079], [0.0, 0.0]),
    (L, [9673.942613243791, 2137.577599763079], [5595.683491625108, 2137.577599763079], [0.0, 0.0]),
    (Ccw, [5595.683491625108, 2137.577599763079], [4357.935530954057, 1009.579442265544], [5595.683491625108, 894.4905260728417]),
    ]
};

fn blended_outline() -> ProfileBoundaryLoop {
    ProfileBoundaryLoop {
        spans: BLENDED_OUTLINE
            .iter()
            .map(|&(piece, start, end, center)| {
                edge(match piece {
                    Piece::L => ProfileSpanGeometry::Line { start, end },
                    _ => ProfileSpanGeometry::Arc {
                        start,
                        end,
                        center,
                        clockwise: piece == Piece::Cw,
                    },
                })
            })
            .collect(),
    }
}

#[test]
fn two_blends_that_use_up_an_edge_keep_their_solid() {
    // The viewport refused this solid with "authored line collapses in the GPU representation".
    // In millimetres as drawn, and in metres as a scene in millimetres hands it over.
    for units in [1., 0.001] {
        let mut source = raw(vec![boundary(vec![blended_outline()])]);
        source.profile_sources[0].units_to_model = units;
        let found = Arc::new(build_chain(&source));
        assert!(found.profile_error.is_none(), "{:?}", found.profile_error);
        let found = match prepare_profile_rows(found) {
            Ok(rows) => rows.unwrap(),
            Err(error) => panic!("units {units}: {error}"),
        };
        let read = Reader::new(&found);
        read.assert_closed();
        let exact = found.chain.profile_plans[0]
            .as_ref()
            .unwrap()
            .payload()
            .leaf(0)
            .unwrap();
        // f32 holds these coordinates to about a millionth of the outline's size.
        let slack = 16_000. * units * 4e-6;
        let mut inside = 0;
        for ix in 0..=60 {
            for iy in 0..=30 {
                let point = uv(
                    &found,
                    [
                        (-2600. + 14_900. * f64::from(ix) / 60.) * units,
                        (-3500. + 6_100. * f64::from(iy) / 30.) * units,
                    ],
                );
                let expected = exact.evaluate(point).unwrap();
                let decoded = read.distance_and_winding(point);
                assert!(
                    (decoded - expected).abs() <= slack,
                    "units {units} point {point:?}: {decoded} against {expected}"
                );
                inside += usize::from(expected < 0.);
            }
        }
        assert!(inside > 400, "{inside}");
    }
}

#[test]
fn subnormal_lines_and_unresolved_shallow_arcs_refuse() {
    // Two f32 points no farther apart than a device may flush to nothing: still refused.
    let collapsed = chain(vec![boundary(vec![line_loop(&[
        [-2., -1.],
        [2., -1.],
        [2., 1.],
        [1e-40, 1.],
        [0., 1.],
        [-2., 1.],
    ])])]);
    assert!(collapsed.profile_error.is_none());
    let error = prepare_profile_rows(collapsed).unwrap_err();
    assert!(error.message.contains("line collapses"), "{error}");
    let shallow = ProfileBoundaryLoop {
        spans: vec![
            ProfileBoundarySpan {
                source_id: None,
                role: "shallow".into(),
                geometry: ProfileSpanGeometry::Arc {
                    start: [0., 0.],
                    end: [2., 0.],
                    center: [1., 1e8],
                    clockwise: false,
                },
                parameter_start: 0.,
                parameter_end: 1.,
            },
            ProfileBoundarySpan {
                source_id: None,
                role: "closing".into(),
                geometry: ProfileSpanGeometry::Line {
                    start: [2., 0.],
                    end: [0., 0.],
                },
                parameter_start: 0.,
                parameter_end: 1.,
            },
        ],
    };
    let shallow = chain(vec![boundary(vec![shallow])]);
    assert!(
        shallow.profile_error.is_none(),
        "{:?}",
        shallow.profile_error
    );
    assert!(prepare_profile_rows(shallow).is_err());
}

fn edge(geometry: ProfileSpanGeometry) -> ProfileBoundarySpan {
    ProfileBoundarySpan {
        source_id: None,
        role: "edge".into(),
        geometry,
        parameter_start: 0.,
        parameter_end: 1.,
    }
}

/// A unit quarter arc about the origin from `(1, 0)`, closed by straight edges. Its far end lies
/// `dx` to the left of the top point: past it, so the arc holds the top.
fn arc_past_the_top(dx: f64) -> ProfileBoundaryLoop {
    let end = [-dx, (1. - dx * dx).sqrt()];
    ProfileBoundaryLoop {
        spans: vec![
            edge(ProfileSpanGeometry::Line {
                start: [-1., -1.],
                end: [1., -1.],
            }),
            edge(ProfileSpanGeometry::Line {
                start: [1., -1.],
                end: [1., 0.],
            }),
            edge(ProfileSpanGeometry::Arc {
                start: [1., 0.],
                end,
                center: [0., 0.],
                clockwise: false,
            }),
            edge(ProfileSpanGeometry::Line {
                start: end,
                end: [-1., 1.],
            }),
            edge(ProfileSpanGeometry::Line {
                start: [-1., 1.],
                end: [-1., -1.],
            }),
        ],
    }
}

/// The same with the sliver at the arc's start: it begins `dx` before the bottom point.
fn arc_from_before_the_bottom(dx: f64) -> ProfileBoundaryLoop {
    let start = [-dx, -(1. - dx * dx).sqrt()];
    ProfileBoundaryLoop {
        spans: vec![
            edge(ProfileSpanGeometry::Arc {
                start,
                end: [1., 0.],
                center: [0., 0.],
                clockwise: false,
            }),
            edge(ProfileSpanGeometry::Line {
                start: [1., 0.],
                end: [1., 1.],
            }),
            edge(ProfileSpanGeometry::Line {
                start: [1., 1.],
                end: [-1., 1.],
            }),
            edge(ProfileSpanGeometry::Line {
                start: [-1., 1.],
                end: [-1., -1.],
            }),
            edge(ProfileSpanGeometry::Line {
                start: [-1., -1.],
                end: start,
            }),
        ],
    }
}

#[test]
fn an_arc_that_ends_a_hair_past_a_pole_keeps_its_solid() {
    // A rounded corner after a move, a turn or a scale: the arc's end is the top or bottom point
    // to within rounding, on the far side. The piece past the pole has no height f32 can measure;
    // the solid must not be refused for it, and must read as the exact one does.
    let shapes: [fn(f64) -> ProfileBoundaryLoop; 2] =
        [arc_past_the_top, arc_from_before_the_bottom];
    for (which, shape) in shapes.into_iter().enumerate() {
        let exact = receipt(vec![boundary(vec![shape(0.)])]);
        let exact_read = Reader::new(&exact);
        for dx in [1e-6, 1e-9, 1e-12] {
            let near = chain(vec![boundary(vec![shape(dx)])]);
            assert!(near.profile_error.is_none(), "{:?}", near.profile_error);
            let near = match prepare_profile_rows(near) {
                Ok(rows) => rows.unwrap(),
                Err(error) => panic!("shape {which} dx {dx}: {error}"),
            };
            let read = Reader::new(&near);
            read.assert_closed();
            for point in [
                [0., 0.],
                [0.5, 0.5],
                [0.9, 0.9],
                [-0.5, 0.99],
                [0.3, 1.2],
                [-0.2, -0.99],
                [0.3, -1.2],
                [0.01, 0.999],
                [0.01, -0.999],
                [2., 0.],
            ] {
                let expected = exact_read.distance_and_winding(uv(&exact, point));
                let found = read.distance_and_winding(uv(&near, point));
                assert!(
                    (found - expected).abs() <= 2. * dx + 1e-9,
                    "shape {which} dx {dx} point {point:?}: {found} against {expected}"
                );
            }
        }
    }
}

#[test]
fn stale_plan_program_or_raw_range_cannot_mint_a_row_receipt() {
    let original = chain(vec![circle(1.)]);
    let mut changed = (*original).clone();
    changed.prims[0].curve_vert_count = 1;
    assert!(prepare_profile_rows(Arc::new(changed)).is_err());
    let mut changed = (*original).clone();
    changed.instructions.pop();
    assert!(prepare_profile_rows(Arc::new(changed)).is_err());
    let mut changed = (*original).clone();
    changed.instructions[0].pad0 = 1;
    assert!(prepare_profile_rows(Arc::new(changed)).is_err());
    let r = prepare_profile_rows(original.clone()).unwrap().unwrap();
    let bytes = r.combined_bytes();
    let mut editable = original;
    Arc::make_mut(&mut editable).content_hash = 999;
    assert_ne!(r.chain_arc().content_hash, editable.content_hash);
    assert_eq!(r.combined_bytes(), bytes);
}

#[test]
fn same_f32_width_cannot_alias_a_different_semantic_plan_step() {
    let width = 0.5 + 2.0f64.powi(-26);
    let original = chain(vec![
        node(
            "a",
            ProfileOp::Circle {
                center: [0.0; 2],
                radius: 1.0,
            },
        ),
        node(
            "b",
            ProfileOp::Circle {
                center: [0.0; 2],
                radius: 1.0,
            },
        ),
        node(
            "c",
            ProfileOp::Circle {
                center: [0.0; 2],
                radius: 1.0,
            },
        ),
        node(
            "ab",
            ProfileOp::Combine {
                boolean: ProfileBoolean::SmoothUnion,
                a: 0,
                b: 1,
                width: 0.5,
            },
        ),
        node(
            "abc",
            ProfileOp::Combine {
                boolean: ProfileBoolean::SmoothUnion,
                a: 3,
                b: 2,
                width,
            },
        ),
    ]);
    assert_eq!(0.5f32.to_bits(), (width as f32).to_bits());
    prepare_profile_rows(original.clone()).unwrap().unwrap();
    let mut changed = (*original).clone();
    assert_eq!(changed.profile_combine_bindings.len(), 2);
    changed.profile_combine_bindings[0].plan_step = changed.profile_combine_bindings[1].plan_step;
    assert!(prepare_profile_rows(Arc::new(changed)).is_err());
}

#[test]
fn overwriting_a_live_plan_value_cannot_mint_a_row_receipt() {
    let original = chain(vec![
        node(
            "a",
            ProfileOp::Circle {
                center: [-1.0, 0.0],
                radius: 1.0,
            },
        ),
        node(
            "b",
            ProfileOp::Circle {
                center: [1.0, 0.0],
                radius: 1.0,
            },
        ),
        node(
            "c",
            ProfileOp::Combine {
                boolean: ProfileBoolean::Union,
                a: 0,
                b: 1,
                width: 0.0,
            },
        ),
        node(
            "d",
            ProfileOp::Combine {
                boolean: ProfileBoolean::Difference,
                a: 0,
                b: 2,
                width: 0.0,
            },
        ),
    ]);
    prepare_profile_rows(original.clone()).unwrap().unwrap();
    let a = original.instructions[0].dst;
    let combines: Vec<_> = original
        .instructions
        .iter()
        .enumerate()
        .filter_map(|(i, ins)| (ins.op_type as u32 == OP_PROFILE_COMBINE).then_some(i))
        .collect();
    assert_eq!(combines.len(), 2);
    assert_ne!(original.instructions[combines[0]].dst, a);
    assert_eq!(original.instructions[combines[1]].src_a, a);
    let mut changed = (*original).clone();
    changed.instructions[combines[0]].dst = a;
    changed.instructions[combines[1]].src_b = a;

    // At authored p=(1.9,0), A=1.9 and B=-0.1. The source is A\\(A|B),
    // while the corrupted tape computes abs(C) after overwriting live A.
    let a_phi: f64 = (1.9 + 1.0) - 1.0;
    let b_phi: f64 = (1.9 - 1.0) - 1.0;
    let c_phi = a_phi.min(b_phi);
    let expected = a_phi.max(-c_phi);
    let corrupted = c_phi.abs();
    assert!(expected > 1.8 && corrupted < 0.2);
    assert!(prepare_profile_rows(Arc::new(changed)).is_err());
}

/// Ideal decoded-row oracle for later shader comparisons. All stored f32
/// coefficients are interpreted as exact reals using f64 arithmetic here;
/// this deliberately does NOT execute or certify GPU arithmetic/FTZ/mapping.
fn ideal_flat_profile_sample(r: &ProfileRowsReceipt, point: [f64; 3]) -> f64 {
    let primitive = &r.chain.prims[0];
    let inverse = primitive.inv_matrix;
    let local: [f64; 3] = std::array::from_fn(|row| {
        (0..3)
            .map(|col| f64::from(inverse[col * 4 + row]) * point[col])
            .sum::<f64>()
            + f64::from(inverse[12 + row])
    });
    let base = r.owner_range(0).unwrap().start as usize;
    let header = r.rows[base];
    let directory = base + header[2] as usize;
    let mut registers = [0.0f64; 16];
    let mut result = 0;
    for instruction in &r.chain.instructions {
        let value = match instruction.op_type as u32 {
            OP_PROFILE_LEAF => {
                let leaf = r.rows[directory + instruction.pad0 as usize];
                let row = r.rows[base + leaf[1] as usize].map(f64::from);
                let p = [local[0] - row[0], local[1] - row[1]];
                match leaf[0] as u32 {
                    0 => p[0].hypot(p[1]) - row[2],
                    1 => {
                        let q = [p[0].abs() - row[2], p[1].abs() - row[3]];
                        q[0].max(0.0).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0)
                    }
                    2 => (p[0] * row[2] + p[1] * row[3]) / row[2].hypot(row[3]),
                    3 => {
                        assert_eq!(instruction.pad0, 0, "fixture Boundary is the first leaf");
                        Reader::new(r).distance_and_winding([local[0], local[1]])
                    }
                    _ => panic!("invalid fixture leaf"),
                }
            }
            OP_PROFILE_COMBINE => {
                let a = registers[instruction.src_a as usize];
                let b = registers[instruction.src_b as usize];
                let k = f64::from(instruction.blend);
                // Independent real quadratic form; shader uses its h form.
                let smooth_min = |a: f64, b: f64| {
                    if k == 0.0 {
                        return a.min(b);
                    }
                    let overlap = (k - (a - b).abs()).max(0.0);
                    a.min(b) - overlap * overlap / (4.0 * k)
                };
                match instruction.idx {
                    0 => a.min(b),
                    1 => a.max(-b),
                    2 => a.max(b),
                    3 => smooth_min(a, b),
                    4 => -smooth_min(-a, b),
                    5 => -smooth_min(-a, -b),
                    _ => panic!("invalid fixture Boolean"),
                }
            }
            OP_PROFILE_LIFT => {
                let slab = r.rows[base + 1].map(f64::from);
                let parameters =
                    eas3l_sdf::field2::ExtrusionParameters::new(slab[0], slab[1], slab[2]).unwrap();
                parameters.evaluate(registers[instruction.src_a as usize], local[2])
                    * f64::from(primitive.min_scale)
            }
            _ => panic!("fixture must contain one flat profile block"),
        };
        registers[instruction.dst as usize] = value;
        result = instruction.dst as usize;
    }
    registers[result]
}

#[test]
fn encoded_flat_all_six_boolean_oracles_keep_direction_and_lift_units() {
    use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
    for (boolean, width, expected) in [
        (ProfileBoolean::Union, 0.0, -0.75),
        (ProfileBoolean::Difference, 0.0, 0.75),
        (ProfileBoolean::Intersection, 0.0, -0.25),
        (ProfileBoolean::SmoothUnion, 1.0, -0.8125),
        (ProfileBoolean::SmoothDifference, 1.0, 0.75),
        (ProfileBoolean::SmoothIntersection, 1.0, -0.1875),
    ] {
        let source = raw(vec![
            circle(1.0),
            node(
                "box",
                ProfileOp::Box {
                    center: [0.5, 0.0],
                    half_extents: [1.0, 2.0],
                },
            ),
            node(
                "combine",
                ProfileOp::Combine {
                    boolean,
                    a: 0,
                    b: 1,
                    width,
                },
            ),
        ]);
        let receipt = prepare_profile_rows(Arc::new(build_chain(&source)))
            .unwrap()
            .unwrap();
        let point = [0.75, 0.0, 0.0];
        // Native fields are A=-1/4, B=-3/4, slab=-1. These exact dyadic
        // closed forms distinguish subtract direction and all smooth kinds.
        assert_eq!(
            ideal_flat_profile_sample(&receipt, point),
            expected,
            "{boolean:?}"
        );
        let compiled =
            compile_chain(&source, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
        assert_eq!(
            compiled.evaluator.try_evaluate_exact(&[point]).unwrap()[0],
            expected,
            "{boolean:?}"
        );
    }
}

#[test]
fn encoded_tiny_positive_phi_has_no_array_floor_and_lifts_only_once() {
    use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
    let width = 1e-8;
    let source = raw(vec![
        circle(1.0),
        node(
            "same",
            ProfileOp::Circle {
                center: [0.0; 2],
                radius: 1.0,
            },
        ),
        node(
            "smooth",
            ProfileOp::Combine {
                boolean: ProfileBoolean::SmoothUnion,
                a: 0,
                b: 1,
                width,
            },
        ),
    ]);
    let receipt = prepare_profile_rows(Arc::new(build_chain(&source)))
        .unwrap()
        .unwrap();
    let point = [1.0, 0.0, 0.0];
    let decoded = ideal_flat_profile_sample(&receipt, point);
    let semantic = compile_chain(&source, CpuCompileOptions::default(), CpuInputs::default())
        .unwrap()
        .evaluator
        .try_evaluate_exact(&[point])
        .unwrap()[0];
    assert_eq!(semantic, -width / 4.0);
    assert_eq!(decoded, -f64::from(width as f32) / 4.0);
    assert!(decoded < 0.0 && semantic < 0.0);
    assert_eq!(ideal_flat_profile_sample(&receipt, [1.0, 0.0, 2.0]), 1.0);
}

#[test]
fn encoded_smooth_boundary_program_fills_a_hole_without_contour_substitution() {
    use eas3l_compile::cpu::{compile_chain, CpuCompileOptions, CpuInputs};
    let source = raw(vec![
        boundary(vec![
            circle_loop([0.0; 2], 3.0, false),
            circle_loop([0.0; 2], 1.0, true),
        ]),
        node(
            "disk",
            ProfileOp::Circle {
                center: [0.0; 2],
                radius: 0.5,
            },
        ),
        node(
            "smooth",
            ProfileOp::Combine {
                boolean: ProfileBoolean::SmoothUnion,
                a: 0,
                b: 1,
                width: 2.0,
            },
        ),
    ]);
    let receipt = prepare_profile_rows(Arc::new(build_chain(&source)))
        .unwrap()
        .unwrap();
    let p = [0.75, 0.0, 0.0];
    // Annulus Phi and disk Phi are both+1/4. Their smooth width2 union is
    // -1/4: a hard contour union would incorrectly retain the positive gap.
    assert_eq!(ideal_flat_profile_sample(&receipt, p), -0.25);
    let compiled =
        compile_chain(&source, CpuCompileOptions::default(), CpuInputs::default()).unwrap();
    assert_eq!(
        compiled.evaluator.try_evaluate_exact(&[p]).unwrap()[0],
        -0.25
    );
    let reader = Reader::new(&receipt);
    assert_eq!(reader.counts().2, 8);
    reader.assert_closed();
}
