"""Portable source instructions and the grid assets a shape may share.

Lengths use the caller's model units and angles use radians. Importing this
module or constructing a source Shape does not load native code. Rust owns
path construction, profiles, bounds, source resolution and field compilation.
A resolved source or built path is the binding's own: ``eas3l_native``'s
``sources_resolve`` and ``sources_build_path`` return them.
"""

from dataclasses import dataclass
from collections.abc import Mapping
from functools import cache
from math import tau

from .modeling import source


def _ensure_backend(module):
    from .native import NativeBuildMismatch

    version = getattr(module, "SOURCES_API_VERSION", None)
    if (
        getattr(module, "HAS_NATIVE_SOURCES", False) is not True
        or type(version) is not int
        or version != 1
        or getattr(module, "SOURCES_BUILD_FEATURES", None) != "EAS3L_NATIVE_SOURCES_V1"
    ):
        raise NativeBuildMismatch(
            "This Eas3l SDK requires the native Rust source construction API. "
            "Install/rebuild the matching eas3l wheel and restart the host."
        )
    return module


@cache
def _backend():
    from .native import _backend as native_backend

    return _ensure_backend(native_backend())


@dataclass(frozen=True, slots=True)
class GridAsset:
    """Owned immutable grid samples and intrinsic source metadata."""

    _native: object

    @classmethod
    def from_samples(cls, samples, *, dims, origin, spacing, grid_hash, surface):
        """Own one copy of a contiguous float32 payload; retain no mutable array."""
        metadata = {
            "dims": dims,
            "origin": origin,
            "spacing": spacing,
            "hash": grid_hash,
            "surface": surface,
        }
        return cls(_backend().NativeGridAsset.from_samples(samples, metadata))

    @classmethod
    def _from_native(cls, native):
        return cls(native)

    @property
    def identity(self):
        return self._native.identity

    @property
    def hash(self):
        return self._native.hash

    def metadata(self):
        return self._native.metadata()

    @property
    def sample_count(self):
        return self._native.sample_count

    def with_surface(self, surface):
        """Derive source bounds while retaining the same owned sample payload."""
        return GridAsset(self._native.with_surface(surface))

    def samples(self):
        """Explicit independent NumPy copy for storage or legacy consumers."""
        return self._native.samples()


@dataclass(frozen=True, slots=True, init=False)
class SourceAssets:
    """Immutable asset IDs pointing to shared native grid handles."""

    _native: object

    def __init__(self, entries=()):
        entries = entries.items() if isinstance(entries, Mapping) else entries
        values = [
            (name, asset._native if isinstance(asset, GridAsset) else asset)
            for name, asset in entries
        ]
        object.__setattr__(self, "_native", _backend().NativeSourceAssets(values))

    @property
    def identity(self):
        return self._native.identity

    @property
    def ids(self):
        return tuple(self._native.ids)

    def grid(self, name):
        return GridAsset(self._native.grid(name))


@dataclass(frozen=True, slots=True)
class SourceBundle:
    """Canonical ESDL21 plus its explicit required shared grid assets."""

    esdl: bytes
    required_assets: tuple

    def payloads(self):
        """Materialize explicit copies for legacy from_esdl(mesh_grids=...) use."""
        return {asset.hash: asset.samples() for asset in self.required_assets}


def compile_description(description, assets):
    """Compile directly with shared owned assets; no ESDL round trip."""
    from .modeling import CompiledShape

    evaluator, minimum, maximum = _backend().sources_compile(description, assets._native)
    return CompiledShape._from_native(evaluator, minimum, maximum)


def export_description(description, assets):
    """Export source records with every required out-of-band asset handle."""
    data, required = _backend().sources_export(description, assets._native)
    return SourceBundle(data, tuple(GridAsset(asset) for asset in required))


def tube(path, radius=0.2, **settings):
    return source(
        {"input": {"kind": "TUBE", "path": path, "radius": radius}, **settings}
    )


def profile_extrusion(
    program,
    depth,
    *,
    units_to_model,
    offset=0.0,
    cap_rounding=0.0,
    cap_profile=0,
    cap_smooth=0.0,
    **settings,
):
    """Describe one complete portable planar field lifted by an explicit scale.

    ``program`` is a ProfileProgramV1 packet, for example from a selected
    CompiledProfile.export_program(). Placement uses ``matrix`` or Shape
    transforms; native resolution validates the program and lift together.
    ``cap_profile`` shapes the rounded rims with a Chisel edge profile number
    (0 Round, 1 Chamfer, 2 Sharp, 3 Soft, 4 Tight, 5..13, Steps 32..63) and
    ``cap_smooth`` its Smooth; both are left out of the packet when zero.
    """
    if "input" in settings:
        raise TypeError("profile_extrusion input is specified by program and lift")
    lift = {
        "kind": "EXTRUSION",
        "depth": depth,
        "offset": offset,
        "cap_rounding": cap_rounding,
    }
    if cap_profile:
        lift["cap_profile"] = cap_profile
    if cap_smooth:
        lift["cap_smooth"] = cap_smooth
    return source(
        {
            **settings,
            "input": {
                "kind": "PROFILE",
                "program": program,
                "units_to_model": units_to_model,
                "lift": lift,
            },
        }
    )


def profile_revolution(
    program, *, units_to_model, axis_u=0.0, closure="MATERIAL", **settings
):
    """Describe one complete turn of a portable planar field about ``u = axis_u``.

    ``closure`` says what a profile edge on the axis means: MATERIAL makes the
    axis interior, FIELD keeps the program's own field and its zero there.
    Nothing behind the axis is read. Native resolution validates both.
    """
    if "input" in settings:
        raise TypeError("profile_revolution input is specified by program and lift")
    return source(
        {
            **settings,
            "input": {
                "kind": "PROFILE",
                "program": program,
                "units_to_model": units_to_model,
                "lift": {"kind": "REVOLUTION", "axis_u": axis_u, "closure": closure},
            },
        }
    )


def lathe(
    path=None,
    *,
    section=None,
    source_kind="POINTS",
    radius=0.2,
    major_radius=0.7,
    angle=tau,
    legacy_hollow=None,
    **settings,
):
    parameters = {
        "kind": "LATHE",
        "source": source_kind,
        "radius": radius,
        "major_radius": major_radius,
        "angle": angle,
        "legacy_hollow": legacy_hollow,
    }
    if path is not None:
        parameters["path"] = path
    if section is not None:
        parameters["section"] = section
    return source({"input": parameters, **settings})


def spring(
    radius=1.0,
    pitch=0.6,
    turns=4.0,
    wire_radius=0.2,
    *,
    centered=True,
    left_handed=False,
    tolerance=0.001,
    max_segments=256,
    **settings,
):
    return source(
        {
            "input": {
                "kind": "SPRING",
                "radius": radius,
                "pitch": pitch,
                "turns": turns,
                "wire_radius": wire_radius,
                "centered": centered,
                "left_handed": left_handed,
                "tolerance": tolerance,
                "max_segments": max_segments,
            },
            **settings,
        }
    )


def screw(
    core_radius=0.8,
    thread_depth=0.2,
    pitch=0.6,
    length=2.4,
    *,
    bevel=0.2,
    thread_profile="TRIANGLE",
    left_handed=False,
    centered=True,
    **settings,
):
    return source(
        {
            "input": {
                "kind": "SCREW",
                "core_radius": core_radius,
                "thread_depth": thread_depth,
                "pitch": pitch,
                "length": length,
                "bevel": bevel,
                "thread_profile": thread_profile,
                "left_handed": left_handed,
                "centered": centered,
            },
            **settings,
        }
    )


__all__ = (
    "GridAsset",
    "SourceAssets",
    "SourceBundle",
    "compile_description",
    "export_description",
    "source",
    "tube",
    "profile_extrusion",
    "lathe",
    "spring",
    "screw",
)
