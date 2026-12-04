"""Portable shape instructions, compiled and evaluated by the Rust kernel.

Lengths use the caller's model units and angles use radians. Description
building is lazy; compiling, querying and meshing require a matching native
wheel. This module contains no field mathematics or modifier payload packing.
Scripts usually come in through :mod:`eas3l.shapes`, which builds on it.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class _FrozenMapping:
    items: tuple


def _freeze(value):
    if isinstance(value, Mapping):
        return _FrozenMapping(
            tuple((key, _freeze(item)) for key, item in value.items())
        )
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze(item) for item in value)
    # A NumPy number becomes the Python number the native boundary reads.
    return value.item() if hasattr(value, "item") else value


def _thaw(value):
    if isinstance(value, _FrozenMapping):
        return {key: _thaw(item) for key, item in value.items}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True, eq=False, slots=True)
class _Node:
    kind: str
    parameters: _FrozenMapping
    children: tuple = ()


def _backend():
    from .native import NativeBuildMismatch, _backend as native_backend

    module = native_backend()
    if (
        getattr(module, "HAS_NATIVE_MODELING", False) is not True
        or getattr(module, "MODELING_API_VERSION", None) != 1
        or getattr(module, "MODELING_BUILD_FEATURES", None)
        != "EAS3L_NATIVE_MODELING_V1"
    ):
        raise NativeBuildMismatch(
            "This Eas3l SDK requires the native Rust modeling API. "
            "Install/rebuild the matching eas3l wheel and restart the host."
        )
    return module


#: An edge profile's stored number, by name. Chisel's table owns these numbers
#: (``engine/profile_shapes.py``); a test holds this one to it.
_PROFILE_NUMBERS = {
    "ROUND": 0, "CHAMFER": 1, "SHARP": 2, "SOFT": 3, "TIGHT": 4,
    "SPHERE_IN": 5, "SPHERE_OUT": 6, "STEP_IN": 7, "STEP_OUT": 8,
    "ROUND_IN": 9, "SHARP_IN": 10, "SOFT_IN": 11, "TIGHT_IN": 12, "CHAMFER_IN": 13,
    "STEP": 32, "STEP_IN_1": 33,
    **{f"STEP_OUT_{steps}": 30 + 2 * steps for steps in range(2, 17)},
    **{f"STEP_IN_{steps}": 31 + 2 * steps for steps in range(2, 17)},
}  # fmt: skip
_PROFILE_ORDER = ("ROUND", "SHARP", "SOFT", "TIGHT", "CHAMFER", "STEP")


def _named_profile(value):
    """An edge or join profile: its number, or its name in ``_PROFILE_NUMBERS``."""
    if not isinstance(value, str):
        return value
    if value not in _PROFILE_NUMBERS:
        raise ValueError(f"unknown profile {value!r}: try {', '.join(_PROFILE_ORDER)}")
    return _PROFILE_NUMBERS[value]


def _axis_flags(value):
    """Enabled axes: named, as ``"XY"``, or already three flags."""
    if not isinstance(value, str):
        return value
    if not set(value) <= set("XYZ"):
        raise ValueError(f"unknown axes {value!r}: name them from X, Y and Z")
    return tuple(axis in value for axis in "XYZ")


def _frame_matrix(frame):
    """A modifier's frame: a rigid placement such as ``Pos(...) * Rot(...)``, or a matrix."""
    matrix = getattr(frame, "matrix", frame)
    if matrix is None:
        raise ValueError("a modifier's frame must be one rigid placement, not copies")
    return matrix


@dataclass(frozen=True, eq=False, slots=True, repr=False)
class Shape:
    """Immutable authoring instructions; use the constructors below to start."""

    _node: _Node

    def __repr__(self):
        # Shared nodes make the fields of a long chain far larger than the shape.
        return f"Shape({self._node.kind})"

    def __add__(self, other):
        return self.union(other) if isinstance(other, Shape) else NotImplemented

    def __sub__(self, other):
        return self.difference(other) if isinstance(other, Shape) else NotImplemented

    def __and__(self, other):
        return self.intersection(other) if isinstance(other, Shape) else NotImplemented

    def description(self):
        """Return independent versioned source records, preserving shared nodes.

        IDs are deterministic within this exported description. Native lowering
        assigns separate occurrence records when a shared source is reused.
        """
        identities = {}
        nodes = []
        pending = [(self._node, False)]
        while pending:
            node, ready = pending.pop()
            identity = id(node)
            if identity in identities:
                continue
            if not ready:
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(node.children))
                continue
            operation = {"kind": node.kind, **_thaw(node.parameters)}
            if node.kind == "BOOLEAN":
                operation["left"], operation["right"] = (
                    identities[id(child)] for child in node.children
                )
            elif node.children:
                operation["child"] = identities[id(node.children[0])]
            name = f"n{len(nodes)}"
            identities[identity] = name
            nodes.append({"id": name, "op": operation})
        return {"version": 1, "output_id": identities[id(self._node)], "nodes": nodes}

    def boolean(self, other, operation="UNION", *, blend=0.0, profile=0.0, smooth=0.0):
        """Combine ordered operands; the native kernel validates join settings."""
        if not isinstance(other, Shape):
            raise TypeError("boolean operand must be an Eas3l Shape")
        return Shape(
            _Node(
                "BOOLEAN",
                _freeze(
                    {
                        "operation": operation,
                        "blend": blend,
                        "profile": _named_profile(profile),
                        "smooth": smooth,
                    }
                ),
                (self._node, other._node),
            )
        )

    def union(self, other, **settings):
        return self.boolean(other, "UNION", **settings)

    def difference(self, other, **settings):
        return self.boolean(other, "DIFFERENCE", **settings)

    def intersection(self, other, **settings):
        return self.boolean(other, "INTERSECTION", **settings)

    def smooth_union(self, other, blend, **settings):
        return self.boolean(other, "SMOOTH_UNION", blend=blend, **settings)

    def smooth_difference(self, other, blend, **settings):
        return self.boolean(other, "SMOOTH_DIFFERENCE", blend=blend, **settings)

    def smooth_intersection(self, other, blend, **settings):
        return self.boolean(other, "SMOOTH_INTERSECTION", blend=blend, **settings)

    def modifier(self, kind, **parameters):
        """Apply a typed native modifier to the accumulated child result."""
        if "frame" in parameters:
            parameters["frame"] = _frame_matrix(parameters["frame"])
        if "profile" in parameters:
            parameters["profile"] = _named_profile(parameters["profile"])
        return Shape(
            _Node(
                "MODIFIER",
                _freeze({"modifier": {"kind": kind, **parameters}}),
                (self._node,),
            )
        )

    def solidify(self, thickness):
        return self.modifier("SOLIDIFY", thickness=thickness)

    def mirror(self, axes="X", *, flipped="", **settings):
        """Mirror across the frame's planes; ``axes`` names them, as ``"X"`` or ``"XY"``."""
        return self.modifier(
            "MIRROR", axes=_axis_flags(axes), flipped=_axis_flags(flipped), **settings
        )

    def array(self, count, offset, *, blend=0.0):
        """Repeat the complete child field, optionally with symmetric N-way blending."""
        return self.modifier("ARRAY", count=count, offset=offset, blend=blend)

    def twist(self, strength, axis="Z", **settings):
        return self.modifier("TWIST", strength=strength, axis=axis, **settings)

    def bend(self, strength, axis="Z", **settings):
        return self.modifier("BEND", strength=strength, axis=axis, **settings)

    def taper(self, amount, axis="Z", **settings):
        return self.modifier("TAPER", amount=amount, axis=axis, **settings)

    def bisect(self, frame=None, **settings):
        """Cut away what lies above the frame's XY plane, by default above Z = 0."""
        if frame is not None:
            settings["frame"] = frame
        return self.modifier("BISECT", **settings)

    def revolve(self, radius, axis="Z", **settings):
        return self.modifier("REVOLVE", radius=radius, axis=axis, **settings)

    def infill(self, cell_size, wall, **settings):
        """Fill with a periodic pattern; ``cell_size`` is one number or one per axis."""
        if isinstance(cell_size, (int, float)):
            cell_size = (cell_size, cell_size, cell_size)
        return self.modifier("INFILL", cell_size=cell_size, wall=wall, **settings)

    def transformed(self, matrix):
        """Apply a column-major rigid transform, including supported scope frames."""
        return Shape(_Node("TRANSFORM", _freeze({"matrix": matrix}), (self._node,)))

    def translated(self, offset):
        """Describe a translation without evaluating or changing source geometry."""
        x, y, z = offset
        return self.transformed(
            (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0)
        )

    def compile(self, *, assets=None):
        """Compile directly in Rust; serialization is a separate optional step."""
        return compile_description(self.description(), assets=assets)

    def evaluate(self, points):
        """The field at ``points``: negative inside, positive outside, zero on the surface.

        One ``(x, y, z)`` gives one float; a list or an N x 3 array gives an array. This
        compiles the shape each time, so hold on to ``compile()`` for many separate queries.
        """
        return self.compile().evaluate(points)

    def export(self, path, *, resolution=64, method="MARCHING_CUBES"):
        """Mesh this shape and write the file: binary STL or OBJ, by the file's suffix."""
        _mesh_writer(path)
        self.compile().mesh(resolution=resolution, method=method).write(path)

    def to_bundle(self, *, assets):
        """Export ESDL21 with explicit required source asset handles."""
        from .sources import export_description

        return export_description(self.description(), assets)

    def to_esdl(self):
        """Lower in Rust and export canonical ESDL21 geometry/edit records."""
        return export_esdl(self.description())


def primitive(kind, *, half_extents=None, size=None, **parameters):
    """Describe a fixed-parameter analytic primitive in explicit model units.

    Natural BOX size, SPHERE radius and CYLINDER radius/height constructors are
    below. Other analytic kinds retain their documented native parameter
    meanings. Unknown kinds or ambiguous dimensions fail at native validation.
    """
    for name in ("profile", "bevel_profile"):
        if name in parameters:
            parameters[name] = _named_profile(parameters[name])
    specification = {"kind": kind, **parameters}
    if half_extents is not None:
        specification["half_extents"] = half_extents
    if size is not None:
        specification["size"] = size
    return Shape(_Node("PRIMITIVE", _freeze({"primitive": specification})))


def source(specification):
    """Describe a portable source built and resolved by the native kernel."""
    return Shape(_Node("SOURCE", _freeze({"source": specification})))


def box(size=(1.0, 1.0, 1.0), **parameters):
    """Box specified by full side lengths; Rust resolves its half-extents."""
    return primitive("BOX", size=size, **parameters)


def sphere(radius=1.0, **parameters):
    return primitive("SPHERE", radius=radius, **parameters)


def cylinder(radius=1.0, height=1.0, **parameters):
    """Centered cylinder; Rust resolves radius and full height."""
    return primitive("CYLINDER", radius=radius, height=height, **parameters)


@dataclass(frozen=True, slots=True)
class Mesh:
    """Native mesh arrays, using the existing flat vertex/face-buffer contract."""

    vertices: object
    face_indices: object
    loop_starts: object
    face_sizes: object

    def write(self, path):
        """Write a file: binary STL or OBJ, by the file's suffix."""
        writer = _mesh_writer(path)
        if len(self.face_sizes) == 0:
            raise ValueError("this shape has no surface to write")
        writer(self, path)


def _mesh_writer(path):
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    writers = {".stl": _write_stl, ".obj": _write_obj}
    if suffix not in writers:
        raise ValueError(f"cannot write {suffix!r} files: use .stl or .obj")
    return writers[suffix]


def _write_stl(mesh, path):
    """Little-endian binary STL: 80 header bytes, a count and 50 bytes per triangle."""
    import numpy as np

    vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    loops = np.asarray(mesh.face_indices)
    # Each face fans out from its first corner, keeping the face's own winding.
    fans = np.asarray(mesh.face_sizes) - 2
    first = np.repeat(np.asarray(mesh.loop_starts), fans)
    step = np.arange(fans.sum()) - np.repeat(np.cumsum(fans) - fans, fans)
    corners = vertices[
        np.stack(
            (loops[first], loops[first + step + 1], loops[first + step + 2]), axis=1
        )
    ]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    records = np.zeros(
        len(corners),
        dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")],
    )
    # A triangle the mesher collapsed to a line keeps the zero normal.
    records["normal"] = np.divide(
        normals, lengths, out=np.zeros_like(normals), where=lengths > 0
    )
    records["corners"] = corners
    with open(path, "wb") as stream:
        stream.write(b"Eas3l binary STL".ljust(80, b"\0"))
        stream.write(len(records).to_bytes(4, "little"))
        stream.write(records.tobytes())


def _write_obj(mesh, path):
    """Wavefront OBJ, keeping the mesher's faces as they are."""
    import numpy as np

    loops = (np.asarray(mesh.face_indices) + 1).tolist()
    with open(path, "w", encoding="ascii", newline="\n") as stream:
        stream.writelines(
            f"v {x:.9g} {y:.9g} {z:.9g}\n"
            for x, y, z in np.asarray(mesh.vertices).reshape(-1, 3).tolist()
        )
        stream.writelines(
            "f " + " ".join(map(str, loops[start : start + size])) + "\n"
            for start, size in zip(
                np.asarray(mesh.loop_starts).tolist(),
                np.asarray(mesh.face_sizes).tolist(),
            )
        )


@dataclass(frozen=True, slots=True)
class CompiledShape:
    """Existing native field evaluator and conservative model-space bounds."""

    evaluator: object
    minimum: tuple | None
    maximum: tuple | None

    @classmethod
    def _from_native(cls, evaluator, minimum, maximum):
        return cls(
            evaluator,
            None if minimum is None else tuple(minimum),
            None if maximum is None else tuple(maximum),
        )

    @property
    def bounds(self):
        return None if self.minimum is None else (self.minimum, self.maximum)

    @property
    def is_known_empty(self):
        return self.minimum is None and self.maximum is None

    def evaluate(self, points):
        """Full-domain field queries through the shared native evaluator.

        One ``(x, y, z)`` gives one float; a list or an N x 3 array gives an array.
        """
        import numpy as np

        array = np.ascontiguousarray(points, dtype=np.float64)
        if array.shape == (3,):
            return float(self.evaluator.evaluate_exact(array[np.newaxis])[0])
        if array.ndim != 2:
            raise ValueError("points must be one (x, y, z) or a list of them")
        return self.evaluator.evaluate_exact(array)

    def mesh(self, *, resolution=64, method="MARCHING_CUBES"):
        import numpy as np

        names = ("MARCHING_CUBES", "DUAL_CONTOURING", "ADAPTIVE_DUAL_CONTOURING")
        if method not in names:
            raise ValueError(f"unknown Eas3l meshing method: {method!r}")
        if self.is_known_empty:
            return Mesh(
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )

        from . import native

        meshers = {
            "MARCHING_CUBES": native.MarchingCubes,
            "DUAL_CONTOURING": native.DualContouring,
            "ADAPTIVE_DUAL_CONTOURING": native.AdaptiveDualContouring,
        }
        result = meshers[method](self.evaluator, resolution).generate_mesh(
            np.asarray(self.minimum, dtype=np.float64),
            np.asarray(self.maximum, dtype=np.float64),
        )
        return Mesh(*result)


def compile_description(description, *, assets=None):
    """Compile versioned source records directly through native Eas3l."""
    if assets is not None:
        from .sources import compile_description as compile_with_assets

        return compile_with_assets(description, assets)
    evaluator, minimum, maximum = _backend().modeling_compile(description)
    return CompiledShape._from_native(evaluator, minimum, maximum)


def export_esdl(description):
    """Export lowered geometry; editable source records remain separate."""
    return _backend().modeling_esdl(description)


__all__ = (
    "Shape",
    "CompiledShape",
    "Mesh",
    "primitive",
    "source",
    "box",
    "sphere",
    "cylinder",
    "compile_description",
    "export_esdl",
)
