"""Reference 3D consumption of a compiled Easel profile, in sketch units.

The native Chisel adapter is qualified against this straight-extrusion oracle.
It does not replace the saved sketch or bake its source geometry into a mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .compiler import CompiledProfile
from .document import _scalar
from .fields import DistanceGuarantee
from .geometry import _vector


@dataclass(frozen=True)
class SolidSample:
    value: float
    guarantee: DistanceGuarantee
    sketch_id: str
    revision: int
    operation_id: str


@dataclass(frozen=True)
class ExtrudedProfile:
    profile: CompiledProfile
    depth: float
    offset: float = 0.0
    cap_rounding: float = 0.0

    def __post_init__(self):
        if not isinstance(self.profile, CompiledProfile):
            raise ValueError("extrusion requires a compiled profile")
        for name in ("depth", "offset", "cap_rounding"):
            object.__setattr__(self, name, _scalar(getattr(self, name)))
        if self.depth <= 0 or not 0 <= self.cap_rounding <= self.depth / 2:
            raise ValueError(
                "positive depth and cap rounding within half depth required"
            )

    @property
    def guarantee(self):
        if self.cap_rounding == 0:
            return self.profile.guarantee
        # Erosion by shifting a general region SDF is not certified exact.
        return DistanceGuarantee.DISTANCE_BOUND

    def evaluate_local(self, point):
        u, v, w = _vector(point, 3, "solid query")
        distance = self.profile.evaluate((u, v)).value
        if math.isinf(distance):
            value = distance
        else:
            radius = self.cap_rounding
            a = distance + radius
            b = abs(w - self.offset - self.depth / 2) - self.depth / 2 + radius
            value = math.hypot(max(a, 0), max(b, 0)) + min(max(a, b), 0) - radius
        return SolidSample(
            value,
            self.guarantee,
            self.profile.model.id,
            self.profile.model.revision,
            self.profile.output_id,
        )

    def evaluate_world(self, point):
        """World point in millimetres, transformed through the saved rigid plane."""
        return self.evaluate_local(self.profile.model.document.plane.to_local(point))

    def evaluate_many(self, points):
        return tuple(self.evaluate_world(point) for point in points)
