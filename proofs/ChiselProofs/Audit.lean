import ChiselProofs.Scale
import ChiselProofs.SmoothJoin
import ChiselProofs.Projection
import ChiselProofs.Warp
import ChiselProofs.StepFactors
import ChiselProofs.Folds
import ChiselProofs.Sweep
import ChiselProofs.SweepBranches
import ChiselProofs.SweepBox
import ChiselProofs.Profiles
import ChiselProofs.TaperModifier
import ChiselProofs.FrameSafety
import ChiselProofs.Gyroid

/-!
# Audit

Each line prints the axioms a headline theorem rests on. The expected answer
is Lean's three standard ones (`propext`, `Classical.choice`, `Quot.sound`).
`sorryAx` in any list would mean a proof was skipped.
-/

#print axioms Chisel.OneLip.pos_within_lower_step
#print axioms Chisel.pos_within_scaled_step
#print axioms Chisel.OneLip.world_field
#print axioms Chisel.shortest_column_is_not_least_stretch
#print axioms Chisel.unionNValue_le
#print axioms Chisel.unionN_oneLip
#print axioms Chisel.unionNValue_le_input
#print axioms Chisel.unionNValue_ge
#print axioms Chisel.Projection.loop_normalizes
#print axioms Chisel.Projection.projection_weights
#print axioms Chisel.Projection.projection_drop
#print axioms Chisel.Projection.projection_equal_inputs
#print axioms Chisel.Projection.projection_oneLip
#print axioms Chisel.Prune.prune_is_exact
#print axioms Chisel.Prune.node_radius
#print axioms Chisel.isUnionJoin_smoothUnion2
#print axioms Chisel.isSubtractJoin_smoothSubtract2
#print axioms Chisel.smoothUnion2_drop
#print axioms Chisel.shear_le
#print axioms Chisel.shear_attained
#print axioms Chisel.taper_stage_bound
#print axioms Chisel.twist_dist2_le
#print axioms Chisel.twist_shipped_factor_sound
#print axioms Chisel.twist_shipped_step_overshoots
#print axioms Chisel.twist_safe_step
#print axioms Chisel.bend_norm_le
#print axioms Chisel.bend_shipped_step_overshoots
#print axioms Chisel.elongate_shipped_step_overshoots
#print axioms Chisel.loft_shipped_step_overshoots
#print axioms Chisel.twist_content_radius_step
#print axioms Chisel.twist_content_radius_step_inside
#print axioms Chisel.bend_content_radius_step
#print axioms Chisel.bendLimited_content_radius_step
#print axioms Chisel.elongate3_dist2_le
#print axioms Chisel.elongate_content_radius_step
#print axioms Chisel.loftField_lip
#print axioms Chisel.loft_safe_step
#print axioms Chisel.revolve_dist2_le
#print axioms Chisel.elongatePlain_dist2_le
#print axioms Chisel.smoothAbs_lip
#print axioms Chisel.sectionMap_dist_le
#print axioms Chisel.mirrorIn_frame
#print axioms Chisel.miterMap_dist_le
#print axioms Chisel.sweep_shipped_step_overshoots
#print axioms Chisel.sweep_no_fixed_factor
#print axioms Chisel.SweepBranches.half_gap_with_slack
#print axioms Chisel.SweepBranches.half_gap_le
#print axioms Chisel.SweepBranches.step_le
#print axioms Chisel.SweepBranches.outside_step
#print axioms Chisel.SweepBranches.inside_step
#print axioms Chisel.SweepBox.natural_cap_bound
#print axioms Chisel.SweepBox.box_face_oneLip
#print axioms Chisel.SweepBox.wedge_clearance
#print axioms Chisel.miter_tip_reach
#print axioms Chisel.tear_safe_step
#print axioms Chisel.sweep_shipped_factor_sound
#print axioms Chisel.isUnionJoin_kernel
#print axioms Chisel.isSubtractJoin_kernel
#print axioms Chisel.isUnionJoin_cubicUnion
#print axioms Chisel.cubicUnion_drop
#print axioms Chisel.isUnionJoin_tightUnion
#print axioms Chisel.tightUnion_drop
#print axioms Chisel.sharpUnion_eq
#print axioms Chisel.isUnionJoin_sharpUnion
#print axioms Chisel.sharpUnion_drop
#print axioms Chisel.isUnionJoin_chamferUnion
#print axioms Chisel.chamferUnion_drop
#print axioms Chisel.isSubtractJoin_chamferSubtract
#print axioms Chisel.sminPoly_eq
#print axioms Chisel.isUnionJoin_smoothChamferUnion
#print axioms Chisel.smoothChamferUnion_drop
#print axioms Chisel.radial_sub_le
#print axioms Chisel.taperMod_dist2_le
#print axioms Chisel.taper_modifier_step
#print axioms Chisel.gram_form_le
#print axioms Chisel.frame_analysis_le
#print axioms Chisel.frame_safety_step
#print axioms Chisel.intersect_of_union
#print axioms Chisel.kernelIntersect_eq
#print axioms Chisel.chamferIntersect_eq
#print axioms Chisel.Gyroid.gyroid_phase_gradient_sq_le_three
#print axioms Chisel.Gyroid.gyroid_phase_gradient_sq_at_origin
#print axioms Chisel.Gyroid.world_gradient_sq_le
#print axioms Chisel.Gyroid.world_lipschitz
#print axioms Chisel.Gyroid.sharper_scalar_changes_smooth_union
