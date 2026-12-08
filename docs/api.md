# Eas3l from Python

Install the `eas3l` wheel for your Python version and platform. It includes the modeling API and the
compiled kernel. [Build the standalone wheel](../README.md#build-and-test).

```python
from eas3l import *

plate = Box(80, 60, 10, rounding=1)
plate -= GridLocations(60, 40, 2, 2) * Cylinder(4, 20)

print(plate.evaluate((0, 0, 0)))  # -5.0
plate.export("plate.stl")
```

Eas3l is a signed distance field kernel. A shape is a field: negative inside, positive
outside, zero on the surface. There are no faces or edges to select, so what a CAD script
would fillet afterwards you set here on the shape (`rounding=`) or on the join between two
shapes (`smooth_union`). Compiling, meshing and evaluating run in Rust on the CPU; no Blender
or GPU is involved.

Lengths are plain numbers in your own units. Shapes are immutable values: every operator and
method returns a new shape, and `plate -= hole` rebinds the name. Importing Eas3l and building
shapes loads no native code. The wheel loads when a shape is first compiled, and the kernel
checks the shape then.

A shape can also start as a 2D drawing: [Sketches](#sketches) are in `eas3l.sketch`.

## Shapes

Every shape starts centred on the origin, with its axis on Z.

| Shape | Sizes |
|---|---|
| `Box(x, y, z)` | Full side lengths |
| `Sphere(radius)` | |
| `Cylinder(radius, height)` | Full height |
| `Cone(radius, height, top=0)` | `radius` at the bottom; `top` is the top's share of it, 0 to 1 |
| `Torus(major, minor)` | `major` reaches the middle of the tube, `minor` is the tube's radius |
| `Capsule(radius, height)` | Tip to tip, at least twice the radius |
| `Prism(radius, height, sides=6)` | Regular polygon, corners on `radius`, one flat side facing +X |
| `Trapezoid(x, y, height, top=0.5)` | A box frustum, `x` by `y` at the bottom; `top` as for `Cone` |
| `Oblong(x, y, height, bevel=None)` | A slot; `bevel` rounds its upright edges, by default into round ends |
| `Ellipsoid(x, y, z)` | Full axis lengths |
| `Polygon(points, depth, radii=0)` | `(x, y)` corners extruded along Z; `radii` fillets them |
| `Lathe(points, radii=0)` | A closed outline of `(radius, z)` corners, turned once around Z |
| `Tube(points, radius, smooth=False, closed=False)` | Along `(x, y, z)` points: straight runs, or a curve if `smooth` |
| `Spring(radius, pitch, turns, wire)` | `pitch` rises per turn, `wire` is the wire's radius |
| `Screw(radius, thread, pitch, length, bevel=0)` | `radius` of the core, `thread` the depth outside it |

`radii` is one number for all corners or one per corner.

```python
from eas3l import *

parts = (
    Box(4, 3, 2),
    Sphere(2),
    Cylinder(1, 4),
    Cone(2, 4),
    Cone(2, 4, top=0.5),
    Torus(2, 0.5),
    Capsule(1, 4),
    Prism(2, 1, sides=8),
    Trapezoid(4, 3, 2),
    Oblong(6, 2, 1),
    Ellipsoid(4, 2, 1),
    Polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)], 1, radii=0.1),
    Lathe([(1, 0), (2, 0), (2, 3), (1, 3)]),
    Tube([(0, 0, 0), (5, 0, 0), (5, 5, 0)], 0.5),
    Spring(2, 1, 4, 0.2),
    Screw(1, 0.2, 0.5, 4),
)
```

`rounding=` rounds a shape's edges: all of them on a `Box`, the rims of a `Cylinder` or `Cone`,
the two caps of a `Prism`, `Trapezoid`, `Oblong` or `Polygon`. `bevel=` rounds the upright edges
of a `Prism`, `Trapezoid` or `Oblong`. `profile=` changes the cut of a rounding from `"ROUND"` to
`"CHAMFER"`, `"SHARP"`, `"SOFT"`, `"TIGHT"` or `"STEP"`, and `bevel_profile=` the same for a bevel.

```python
from eas3l import *

soft = Box(4, 3, 2, rounding=0.5)
flat = Box(4, 3, 2, rounding=0.5, profile="CHAMFER")
slab = Prism(3, 1, bevel=0.5, rounding=0.1)
```

## Combining

`-`, `+` and `&` are difference, union and intersection. The `smooth_` methods take the width
of the blend, and the same `profile=` as a rounding.

```python
from eas3l import *

block = Box(4, 4, 2)
hole = Cylinder(0.5, 4)

print((block - hole).evaluate((0, 0, 0)))  # 0.5
print((block + Pos(z=2) * Sphere(1)).evaluate((0, 0, 1.5)))  # -0.5
print((block & Sphere(1.5)).evaluate((0, 0, 0)))  # -1.0

blended = block.smooth_union(Pos(z=1.5) * Sphere(1), 0.5)
carved = block.smooth_difference(hole, 0.25, profile="CHAMFER")
rounded = block.smooth_intersection(Sphere(2.5), 0.25)
```

## Placing

`placement * shape` is the placed shape, and `a * b` places by `b` and then by `a`.

| Placement | Gives |
|---|---|
| `Pos(x=0, y=0, z=0)` | A move |
| `Rot(x=0, y=0, z=0)` | A turn in degrees, about the X axis, then Y, then Z |
| `Locations(*points)` | A copy at each `(x, y)` or `(x, y, z)` point |
| `GridLocations(x_spacing, y_spacing, x_count, y_count)` | A grid of copies on the XY plane, centred on the origin |
| `PolarLocations(radius, count, start=0, rotate=True)` | Copies evenly around a circle on the XY plane, the first `start` degrees from +X; each turns with the circle unless `rotate=False` |

```python
from eas3l import *

peg = Pos(5, 0, 1) * Rot(y=90) * Cylinder(1, 4)

flange = Lathe([(25, 0), (60, 0), (60, 12), (35, 12), (35, 40), (25, 40)])
flange -= PolarLocations(47.5, 8) * Cylinder(5, 30)
print(flange.evaluate((47.5, 0, 6)))  # 5.0

rail = Locations((0, 0), (10, 0), (25, 0, 2)) * Sphere(2)
```

A placement is not a shape, and a rigid one (`Pos`, `Rot` and their products) also serves as a
modifier's frame.

## Modifiers

A modifier applies to everything the shape has become so far, so order matters:
`block.solidify(0.2) - hole` cuts through a shell, while `(block - hole).solidify(0.2)` also
walls the hole.

| Method | Does |
|---|---|
| `solidify(thickness)` | Keeps a wall this thick inside the surface |
| `mirror("X")`, `mirror("XY")` | Reflects across those planes, `blend=` smooths the seam |
| `array(count, (x, y, z), blend=0)` | `count` copies in all, each `(x, y, z)` further on |
| `twist(strength, axis="Z")` | Turns `strength` radians per unit along the axis |
| `bend(strength, axis="Z", limits=None)` | Curls `strength` radians per unit along the axis |
| `taper(amount, axis="Z")` | Narrows towards the axis's positive end, `amount` from -1 to 0.99 |
| `bisect(frame=None, blend=0)` | Cuts away what lies above the frame's XY plane, by default above Z = 0 |
| `revolve(radius, axis="Z")` | Moves the shape out by `radius` and sweeps it around the axis |
| `infill(cell_size, wall, pattern="GYROID", mode="SHEET", shell=0)` | Fills with a lattice; `pattern` is also `"DIAMOND"` or `"SCHWARZ_P"` |

`mirror`, `twist`, `bend`, `taper`, `revolve` and `infill` also take `frame=`.

```python
from eas3l import *

shell = (Box(4, 4, 2) - Cylinder(0.5, 4)).solidify(0.2)
pair = (Pos(3) * Box(1, 1, 1)).mirror("X", blend=0.1)
row = Sphere(1).array(5, (3, 0, 0))
twisted = Box(1, 2, 8).twist(0.2)
curled = Box(1, 1, 8).bend(0.1)
wedge = Box(2, 2, 4).taper(0.5)
half = Sphere(2).bisect()
slanted = Sphere(2).bisect(Pos(z=1) * Rot(x=30))
ring = Box(1, 1, 1).revolve(4)
lattice = Box(4, 4, 4).infill(1, 0.1, pattern="DIAMOND", shell=0.2)
```

## Asking the field

`evaluate` takes one point and gives a float, or a list or `N x 3` array of points and gives an
array. It compiles the shape each time, which takes well under a millisecond for a small shape.
For many separate queries on a large one, hold on to `compile()`.

```python
from eas3l import *

part = Box(4, 4, 2) - Cylinder(0.5, 4)

print(part.evaluate((1.5, 0, 0)))  # -0.5
values = part.evaluate([(0, 0, 0), (1.5, 0, 0), (3, 0, 0)])

field = part.compile()
print(field.evaluate((3, 0, 0)))  # 1.0
minimum, maximum = field.bounds
```

The value is the kernel's field. Near sharp joins, deformations and smooth blends it bounds the
distance to the surface rather than being that distance exactly.

## Writing a mesh

`export` meshes the shape with the kernel's mesher and writes binary STL or OBJ, by the file's
suffix. `resolution` is the number of grid cells along each side of the shape's bounds.
`method` also takes `"DUAL_CONTOURING"` or `"ADAPTIVE_DUAL_CONTOURING"`, whose quads stay quads
in an OBJ. A shape with no surface refuses to write a file.

```python
from eas3l import *

part = Box(4, 4, 2) - Cylinder(0.5, 4)
part.export("part.stl")
part.export("part.obj", resolution=128, method="DUAL_CONTOURING")

mesh = part.compile().mesh(resolution=32)
mesh.write("coarse.obj")
```

## Sketches

A sketch is an editable 2D drawing on a plane: points, lines, arcs and circles, the constraints
between them, and the operations that join the drawn regions into one outline. It compiles to a 2D
field, and that field extrudes or revolves into a shape like any other.

```python
from eas3l import *
from eas3l.modeling import source
from eas3l.sketch import DrawingSession, apply_drawing, compile_profile, create_sketch

sketch = create_sketch("front")

plate = DrawingSession("RECTANGLE", sketch.document)
plate.confirm((0, 0))
sketch = apply_drawing(sketch, plate.confirm((40, 30)), "plate")

hole = DrawingSession("CIRCLE", sketch.document)
hole.confirm((20, 15))
sketch = apply_drawing(sketch, hole.confirm((25, 15)), "hole", boolean="DIFFERENCE")

# The 2D field: inside the plate, then inside the hole.
profile = compile_profile(sketch)
print(profile.evaluate((5, 5)))  # -5.0
print(profile.evaluate((20, 15)))  # 5.0

# The outline as a solid 6 thick, with a dent cut by a shape from the front door.
solid = source(profile.source_spec(6, units_to_model=1.0))
part = solid - Pos(5, 5, 6) * Sphere(4)
print(part.evaluate((5, 5, 5)))  # 3.0
part.export("plate.stl")
```

- **Drawing.** A `DrawingSession` takes one input at a time, as a drawing tool takes clicks:
  `confirm` places a point and returns the finished drawing after the last one. `DRAWING_KINDS`
  names the tools (`LINE`, `RECTANGLE`, `CIRCLE`, `ARC`, `POLYGON`) and `DRAWING_METHODS` the ways
  each one reads its points.
- **Models are values.** `apply_drawing` and every other command return a new `SketchModel` and
  leave the given one as it was. The third argument is the prefix of the new records' ids
  (`plate:p0`, `hole:circle`). `boolean` says how the drawing joins what the sketch already
  holds: `"UNION"` unless given, or `"DIFFERENCE"`, `"INTERSECTION"` and their `SMOOTH_` forms.
- **Constraints.** `add_constraint`, `remove_constraint` and `solve_constraints` work on
  `Constraint` records, one of `CONSTRAINT_KINDS` each. A `SolveReport` says whether the sketch is
  fully constrained, underconstrained or in conflict, and which records are involved.
- **The field.** `compile_profile(model)` is the sketch's 2D field: `evaluate` and `values` read
  it, `bounds` gives its extent, and `guarantee` says whether a value is an exact distance, a bound
  on it or only a sign.
- **Solids.** `profile.source_spec(depth, units_to_model=...)` describes the outline extruded from
  the sketch plane, and `profile.revolved_source_spec(...)` the outline turned about an axis.
  `eas3l.modeling.source()` makes either a shape, which combines with every other shape. Sketch
  coordinates and `depth` are in sketch units; `units_to_model` is the size of one of them in the
  model's units.
- **Saving.** `model.to_json()` writes a sketch as text and `SketchModel.from_json()` reads it
  back.
- **Editing sessions.** `Eas3lSession` holds a `Workspace` of sketches with previews, commit,
  undo and redo. `query_snaps`, `query_hits` and the selection queries answer what lies under a
  pointer, for a program that draws the sketch on screen.
- **Ordered drawings.** `apply_drawing(..., linear=True)` keeps the drawings as an ordered list,
  the sketch's tape, which `tape_entries(model)` reads.

A refused command raises `CommandError`, a model that cannot be built `ModelError`; each carries a
`.code` naming the reason.

## Limits

- The kernel refuses what it cannot build with a `ValueError` whose `.code` names the reason,
  when the shape is first compiled.
- `CAPACITY`: one shape holds 256 primitive records and 4,096 field instructions. `Locations`
  and `PolarLocations` spend one record per copy and reach 255 copies. `GridLocations` and
  `array` repeat the field instead, so a grid of plain cylinders reaches about 30 by 30.
- `UNSUPPORTED_TRANSFORM`: placements are rigid, so a finished shape cannot be scaled or sheared.
  A tapered shape can move but not turn.
- Bounds carry a padding of 0.01 units, and the mesh grid covers the bounds. Below about a unit
  in size the padding takes a visible share of the grid: raise `resolution`, or model in larger
  units.
- There are no STEP or BREP files, because Eas3l has no exact surfaces to write.
- There is no `Text` shape here: the kernel takes a text's outlines as input and has no fonts of
  its own.

## Behind the front door

`from eas3l import *` is `eas3l.shapes`. The rest stays importable by name:

- `eas3l.modeling`: the same shapes in lower case with named parameters,
  `primitive()` and `source()` for every native parameter, and versioned descriptions.
- `eas3l.sources`: tubes, lathes, springs, screws, profiles and grid assets.
- `eas3l.sketch`: editable 2D sketches, as [Sketches](#sketches) describes.
- `eas3l.native`: the evaluators and meshers themselves.

The compiled kernel is one module, `eas3l_native`, and the modules above load it when they first
need it. `eas3l.native` and `eas3l.sketch` add no classes of their own: each name in them is the
compiled module's, so `eas3l.sketch.SketchModel` is `eas3l_native.sketch.SketchModel`.
