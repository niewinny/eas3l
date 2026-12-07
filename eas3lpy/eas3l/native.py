"""Lazy, CPU-only public view of the canonical ``eas3l_native`` binding.

The Chisel renderer capability belongs to the application integration. It is
never exposed through this module, even when the installed native wheel was
built with that optional capability.
"""

# PEP 562 exports are resolved only on access, without importing native code.
# ruff: noqa: F822

from importlib import import_module

__all__ = (
    "SDFEvaluator",
    "FieldUnion",
    "MarchingCubes",
    "DualContouring",
    "AdaptiveDualContouring",
    "marching_cubes_from_grid",
    "marching_cubes_chunk",
    "tube_radius_profile",
    "tube_self_blend",
    "rail_reach",
    "rail_section_outline",
    "rail_section_joints",
    "rail_rings",
    "bake_mesh_sdf",
    "mesh_grid_dims",
    "lattice_fold_margin",
    "lattice_drag_clamp",
    "lattice_cage_probe",
    "ArmesherError",
    "SceneAdmissionRejectedError",
    "PrimitivePatchRejectedError",
    "WorldTransformPatchRejectedError",
    "PipelineBuildingError",
    "SCHEMA",
    "sketch",
    "HAS_NATIVE_SKETCH",
    "SKETCH_API_VERSION",
    "modeling_compile",
    "modeling_esdl",
    "HAS_NATIVE_MODELING",
    "MODELING_API_VERSION",
    "MODELING_BUILD_FEATURES",
    "HAS_NATIVE_FIELD_ARRAY",
    "FIELD_ARRAY_API_VERSION",
    "FIELD_ARRAY_BUILD_FEATURES",
)


class NativeBuildMismatch(ImportError):
    """The loaded native kernel lacks a capability this Python API was written for."""


def _backend():
    return import_module("eas3l_native")


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_backend(), name)


def __dir__():
    return sorted((*__all__, "NativeBuildMismatch"))
