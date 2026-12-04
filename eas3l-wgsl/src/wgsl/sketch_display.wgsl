// One sketch on its plane, drawn by the host's own draw call with no renderer behind it. Fill where
// the sketch's field is negative, a line where the field crosses zero, and a line along each source
// no operation uses. The field is profile.wgsl's: nobody writes another evaluator.
//
// The rows are `easel_wgsl::profile::display::display_rows`:
//   rows[0]  the owner header vmProfileLeaf reads
//   rows[1]  first step, step count, output register, the lone sources' leaf or -1
// A step is [kind + 256 * destination, a, b, width]; kind 255 is a leaf, whose index is `a`.
//
// A line is 1.5 pixels wide whatever the view: a distance is divided by how fast it changes per
// pixel, so a smooth Boolean, whose gradient is not 1, and a perspective view both need nothing more.

struct SketchRows {
    rows: array<vec4<f32>, 4096>,
}

struct SketchColours {
    colours: array<vec4<f32>, 2048>,
}

@group(0) @binding(0) var<uniform> sketchRows: SketchRows;
@group(0) @binding(1) var<uniform> sketchColours: SketchColours;

// Read by the tagged lines of vmProfileBoundary: the nearest span so far and its normal, and
// whether any line draws on top and the pixel's span does.
var<private> sketchNearest: f32;
var<private> sketchSpan: i32;
var<private> sketchNormal: vec2<f32>;
var<private> sketchAnyOnTop: bool;
var<private> sketchPriority: i32;

// A line that draws on top of one it lies along, a selected one or one being drawn, has this
// added to its colour's alpha.
const SKETCH_ON_TOP: f32 = 2.0;
// Gray context draws behind ordinary lines, which draw behind selection.
const SKETCH_CONTEXT: f32 = 4.0;
// Unselected gray context has the same priority, with screen-space dashes.
const SKETCH_DASHED_CONTEXT: f32 = 8.0;

const SKETCH_FAR: f32 = 1.0e30;
const SKETCH_LEAF_STEP: i32 = 255;
const SKETCH_LINE_REACH: f32 = 1.25; // Half of 1.5 pixels, and half a pixel of soft rim.

fn getCurveVert(idx: i32) -> vec4<f32> {
    return sketchRows.rows[idx];
}

fn sketchMarked(span: i32) -> i32 {
    let alpha = sketchColours.colours[span].a;
    if (alpha > SKETCH_CONTEXT - 0.5) { return -1; }
    return select(0, 1, alpha > SKETCH_ON_TOP - 0.5);
}

// Two spans this near each other's distance at a point lie along each other there.
fn sketchTie(p: vec2<f32>) -> f32 {
    return 1.0e-5 * max(abs(p.x) + abs(p.y), 1.0);
}

fn sketchProgram(p: vec2<f32>, program: vec4<f32>) -> f32 {
    let count = i32(program.y);
    if (count == 0) { return SKETCH_FAR; }
    var values: array<f32, 16>;
    for (var i = 0; i < count; i = i + 1) {
        let step = getCurveVert(i32(program.x) + i);
        let code = i32(step.x);
        let kind = code & 255;
        if (kind == SKETCH_LEAF_STEP) {
            values[code >> 8] = vmProfileLeaf(0, i32(step.y), p);
        } else {
            values[code >> 8] =
                vmProfileCombine(kind, values[i32(step.y)], values[i32(step.z)], step.w);
        }
    }
    return values[i32(program.z)];
}

// What one pixel of the sketch looks like, before the framebuffer's colour conversion.
fn sketchPixel(plane: vec2<f32>, fill: vec4<f32>, anyOnTop: bool, pixel: vec2<f32>) -> vec4<f32> {
    let program = getCurveVert(1);
    // Plane units per pixel along each screen axis.
    let alongX = dpdx(plane);
    let alongY = dpdy(plane);

    sketchNearest = SKETCH_FAR;
    sketchSpan = 0;
    sketchAnyOnTop = anyOnTop;
    sketchPriority = 0;
    let d = sketchProgram(plane, program);
    let dx = dpdx(d);
    let dy = dpdy(d);
    let across = d / max(sqrt(dx * dx + dy * dy), 1e-30);
    let fillCover = clamp(0.5 - across, 0.0, 1.0);
    var lineCover = clamp(SKETCH_LINE_REACH - abs(across), 0.0, 1.0);
    var span = sketchSpan;
    let priority = sketchPriority;

    let lone = i32(program.w);
    if (lone >= 0) {
        // Unsigned, so its gradient flips across the line and a derivative would thin it. The
        // span's own normal is steady there.
        sketchNearest = SKETCH_FAR;
        sketchPriority = 0;
        let distance = abs(vmProfileLeaf(0, lone, plane));
        let normal = sketchNormal / max(sqrt(dot(sketchNormal, sketchNormal)), 1e-30);
        let perX = dot(alongX, normal);
        let perY = dot(alongY, normal);
        var loneCover =
            clamp(SKETCH_LINE_REACH - distance / max(sqrt(perX * perX + perY * perY), 1e-30), 0.0, 1.0);
        if (sketchColours.colours[sketchSpan].a > SKETCH_DASHED_CONTEXT - 0.5) {
            // Follow the tangent's major screen axis, so lines and circular arcs keep readable
            // six-pixel dashes and four-pixel gaps as the view zooms or turns. Mask before choosing
            // between this source and the output: a gap reveals the complete result and its fill.
            let along = select(pixel.x, pixel.y, abs(perX) > abs(perY));
            loneCover = loneCover * clamp(6.0 - fract(along / 10.0) * 10.0, 0.0, 1.0);
        }
        // Of a lone line and the result's line along it, the one on top draws.
        var loneWins = loneCover > lineCover;
        if (sketchPriority < 0 && lineCover > 0.0) {
            // Keep the result's complete antialiased rim: a duplicate gray source must never
            // replace one of its partially covered pixels with a lighter one.
            loneWins = false;
        } else if (sketchPriority != priority && abs(loneCover - lineCover) < 0.05) {
            loneWins = sketchPriority > priority;
        }
        if (loneWins) {
            lineCover = loneCover;
            span = sketchSpan;
        }
    }

    let line = sketchColours.colours[span];
    var lineAlpha = line.a;
    if (lineAlpha > SKETCH_DASHED_CONTEXT - 0.5) {
        lineAlpha = lineAlpha - SKETCH_DASHED_CONTEXT;
    } else if (lineAlpha > SKETCH_CONTEXT - 0.5) {
        lineAlpha = lineAlpha - SKETCH_CONTEXT;
    } else if (lineAlpha > SKETCH_ON_TOP - 0.5) {
        lineAlpha = lineAlpha - SKETCH_ON_TOP;
    }
    lineAlpha = lineAlpha * lineCover;
    let fillAlpha = fill.a * fillCover * (1.0 - lineAlpha);
    let alpha = lineAlpha + fillAlpha;
    if (alpha <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>((line.rgb * lineAlpha + fill.rgb * fillAlpha) / alpha, alpha);
}

@fragment
fn fs_main(@location(0) plane: vec2<f32>, @builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    return sketchPixel(plane, vec4<f32>(0.0), false, pixel.xy);
}
