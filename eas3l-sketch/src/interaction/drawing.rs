use super::*;
use eas3l_sdf::field2::{Arc2, Circle2, Segment2};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DrawingKind {
    Line,
    Rectangle,
    Circle,
    Arc,
    /// A regular polygon: its corners on a circle, as many as the session's sides.
    Polygon,
}
/// The fewest and the most sides a polygon has.
pub const POLYGON_SIDES: std::ops::RangeInclusive<u32> = 3..=256;
/// How a tool reads its clicks. Every kind has a first way, and a rectangle, a circle and an
/// arc a second. The intent a session ends in is the same for both: the method only says where
/// the clicks went.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DrawingMethod {
    /// A circle from its centre, then a point on it; a polygon from its centre, then a
    /// corner.
    Center,
    /// A line's two ends, a rectangle's two corners, the two ends of a circle's diameter, or
    /// an arc's two ends followed by its height.
    TwoPoints,
    /// An arc through three points in drawing order: its start, a point on it, its end. A
    /// rectangle by its first side's two ends, at any angle, then how far it reaches to one
    /// side of it: the rectangle is turned to that side.
    ThreePoints,
}
impl DrawingMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Center => "CENTER",
            Self::TwoPoints => "TWO_POINTS",
            Self::ThreePoints => "THREE_POINTS",
        }
    }
    /// The ways `kind` can be drawn, the one a session takes when none is named first.
    pub fn of(kind: DrawingKind) -> &'static [Self] {
        match kind {
            DrawingKind::Line => &[Self::TwoPoints],
            DrawingKind::Rectangle => &[Self::TwoPoints, Self::ThreePoints],
            DrawingKind::Circle => &[Self::Center, Self::TwoPoints],
            DrawingKind::Polygon => &[Self::Center],
            DrawingKind::Arc => &[Self::TwoPoints, Self::ThreePoints],
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrawingPoint {
    pub position: [f64; 2],
    #[serde(default)]
    pub point_id: Option<String>,
    #[serde(default)]
    pub snap: Option<SnapCandidate>,
}
impl DrawingPoint {
    fn new(position: [f64; 2]) -> Self {
        Self {
            position,
            point_id: None,
            snap: None,
        }
    }
    pub fn validate(&self) -> Result<()> {
        finite(self.position)?;
        if self
            .point_id
            .as_ref()
            .is_some_and(|id| id.trim().is_empty())
        {
            return Err(SketchError::new(
                "INVALID_ID",
                "expected a nonempty point ID",
            ));
        }
        if let Some(snap) = &self.snap {
            snap.validate()?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrawingIntent {
    pub kind: DrawingKind,
    pub points: Vec<DrawingPoint>,
    pub parameters: Vec<(String, f64)>,
    pub observed_document_id: String,
    pub observed_revision: u64,
}
impl DrawingIntent {
    pub fn parameter(&self, name: &str) -> Option<f64> {
        self.parameters
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
    }
    pub fn validate(&self) -> Result<()> {
        if self.points.len() != 2 || self.observed_document_id.trim().is_empty() {
            return Err(SketchError::new(
                "INVALID_INTENT",
                "drawing intent needs two source inputs",
            ));
        }
        let mut names = BTreeSet::new();
        for (name, value) in &self.parameters {
            if name.trim().is_empty() || !value.is_finite() || !names.insert(name) {
                return Err(SketchError::new(
                    "INVALID_INTENT",
                    "invalid or duplicate drawing parameters",
                ));
            }
        }
        for p in &self.points {
            finite(p.position)?;
            if p.point_id.as_ref().is_some_and(|id| id.trim().is_empty()) {
                return Err(SketchError::new(
                    "INVALID_ID",
                    "expected a nonempty point ID",
                ));
            }
            if let Some(s) = &p.snap {
                s.validate()?;
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrawingPreview {
    pub kind: DrawingKind,
    pub method: DrawingMethod,
    pub stage: String,
    pub hint: String,
    /// What to show. With an intent these are its two inputs, and between them what the
    /// method placed besides: a two-point circle's first point then its centre, a
    /// three-point arc's middle point, a centred shape's first click. The first and last are
    /// what a size is measured between.
    pub points: Vec<DrawingPoint>,
    pub parameters: Vec<(String, f64)>,
    pub valid: bool,
    pub diagnostic: String,
    pub intent: Option<DrawingIntent>,
    /// The first click is the shape's middle: see `DrawingSession::set_centered`.
    #[serde(default)]
    pub centered: bool,
}
/// An intent and the points its preview shows.
type Computed = (DrawingIntent, Vec<DrawingPoint>);
#[derive(Clone, Debug)]
pub struct DrawingSession {
    pub kind: DrawingKind,
    pub method: DrawingMethod,
    pub document: Arc<Document>,
    points: Vec<DrawingPoint>,
    cursor: Option<DrawingPoint>,
    numeric: BTreeMap<String, f64>,
    /// The finished intent's preview points.
    shown: Vec<DrawingPoint>,
    /// The first click is the shape's middle, and the other input is mirrored through it.
    centered: bool,
    /// A polygon's sides: see `DrawingSession::set_sides`.
    sides: u32,
    pub intent: Option<DrawingIntent>,
    pub cancelled: bool,
}
impl DrawingSession {
    pub fn new(
        kind: DrawingKind,
        document: Arc<Document>,
        preselection: &[SelectionRef],
    ) -> Result<Self> {
        Self::with_method(kind, None, document, preselection)
    }
    /// A session that reads its clicks by `method`, or by the kind's first one.
    pub fn with_method(
        kind: DrawingKind,
        method: Option<DrawingMethod>,
        document: Arc<Document>,
        preselection: &[SelectionRef],
    ) -> Result<Self> {
        let methods = DrawingMethod::of(kind);
        let method = method.unwrap_or(methods[0]);
        if !methods.contains(&method) {
            return Err(SketchError::new(
                "INVALID_METHOD",
                "this drawing tool has no such method",
            ));
        }
        let mut points = vec![];
        for r in preselection {
            if r.kind != "point" {
                return Err(SketchError::new(
                    "INVALID_PRESELECTION",
                    "drawing preselection must reference source points",
                ));
            }
            let p = document.point(&r.id).ok_or_else(|| {
                SketchError::new(
                    "INVALID_PRESELECTION",
                    "drawing preselection must reference source points",
                )
            })?;
            points.push(DrawingPoint {
                position: p.position,
                point_id: Some(p.id.clone()),
                snap: None,
            });
        }
        if points.len() > 2 {
            return Err(SketchError::new(
                "INVALID_PRESELECTION",
                "drawing accepts at most two preselected points",
            ));
        }
        Ok(Self {
            kind,
            method,
            document,
            points,
            cursor: None,
            numeric: BTreeMap::new(),
            shown: vec![],
            // A centre circle or polygon is drawn from its middle from the start.
            centered: method == DrawingMethod::Center,
            sides: *POLYGON_SIDES.start(),
            intent: None,
            cancelled: false,
        })
    }
    /// Whether the first click is the shape's middle.
    pub fn centered(&self) -> bool {
        self.centered
    }
    /// A polygon's sides, a triangle's until set.
    pub fn sides(&self) -> u32 {
        self.sides
    }
    /// Give the polygon being drawn `sides` sides from now on, `POLYGON_SIDES` at most and
    /// least: the placed clicks and typed sizes stay, and the corners are spread again from
    /// the one the clicks place. Only a polygon has sides.
    pub fn set_sides(&mut self, sides: u32) -> Result<DrawingPreview> {
        self.active()?;
        if self.kind != DrawingKind::Polygon {
            return Err(SketchError::new(
                "INVALID_SIDES",
                "only a polygon has a number of sides",
            ));
        }
        if !POLYGON_SIDES.contains(&sides) {
            return Err(SketchError::new(
                "INVALID_SIDES",
                format!(
                    "a polygon has {} to {} sides",
                    POLYGON_SIDES.start(),
                    POLYGON_SIDES.end()
                ),
            ));
        }
        self.sides = sides;
        Ok(self.preview())
    }
    /// Whether this is a rectangle drawn side first: its first side's two ends, then how far
    /// it reaches from that side.
    fn side_first(&self) -> bool {
        self.kind == DrawingKind::Rectangle && self.method == DrawingMethod::ThreePoints
    }
    /// A side-first rectangle's second input where `end` is placed: there, or as far toward it
    /// from `start` as a typed width says. Centred, the side drawn is half the middle line.
    fn side_end(&self, start: &DrawingPoint, end: DrawingPoint) -> DrawingPoint {
        let Some(width) = self.numeric.get("width").copied() else {
            return end;
        };
        let delta = [
            end.position[0] - start.position[0],
            end.position[1] - start.position[1],
        ];
        let angle = if delta != [0.0, 0.0] {
            delta[1].atan2(delta[0])
        } else {
            self.document.drawing_axis_angle
        };
        let reach = if self.centered { width / 2.0 } else { width };
        Self::adjusted(
            end,
            [
                start.position[0] + reach * angle.cos(),
                start.position[1] + reach * angle.sin(),
            ],
            width,
        )
    }
    /// Whether the kind is drawn as a circle is: from its centre, or across its diameter.
    fn round(&self) -> bool {
        matches!(self.kind, DrawingKind::Circle | DrawingKind::Polygon)
    }
    /// How far a polygon of `sides` sides reaches from a corner straight across its centre,
    /// in radii: to the opposite corner for an even count, else to the middle of the
    /// opposite side.
    pub fn polygon_span(sides: u32) -> f64 {
        if sides.is_multiple_of(2) {
            2.0
        } else {
            1.0 + (std::f64::consts::PI / f64::from(sides)).cos()
        }
    }
    /// Read the first click as the shape's middle, or not, from now on: a rectangle's centre,
    /// the middle of a line or of an arc's chord, a circle's centre. The shape then grows both
    /// ways from it, its other input mirrored through it, and a typed size is still the whole
    /// shape's. A circle is either way one of its methods: centred it is drawn as a centre
    /// circle, else between the ends of a diameter. A rectangle drawn side first, centred, is
    /// drawn from its centre along its middle line, then out to both sides of it. A polygon centred is drawn from its centre
    /// to a corner, else from a corner straight across its centre to the far corner or the
    /// middle of the far side. A three-point arc has no middle input and
    /// refuses. The intent is the same as ever; the click on the middle is in none of its inputs
    /// except a circle's centre.
    pub fn set_centered(&mut self, centered: bool) -> Result<DrawingPreview> {
        self.active()?;
        if centered && self.kind == DrawingKind::Arc && self.method == DrawingMethod::ThreePoints {
            return Err(SketchError::new(
                "INVALID_METHOD",
                "a three-point arc cannot be drawn from its middle",
            ));
        }
        self.centered = centered;
        Ok(self.preview())
    }
    pub fn stage(&self) -> &'static str {
        if self.cancelled {
            "CANCELLED"
        } else if self.intent.is_some() {
            "COMPLETE"
        } else if self.kind == DrawingKind::Arc {
            if self.method == DrawingMethod::ThreePoints {
                ["FIRST_ENDPOINT", "THROUGH_POINT", "SECOND_ENDPOINT"][self.points.len()]
            } else if self.centered {
                ["CHORD_MIDDLE", "ARC_ENDPOINT", "SAGITTA"][self.points.len()]
            } else {
                ["FIRST_ENDPOINT", "SECOND_ENDPOINT", "SAGITTA"][self.points.len()]
            }
        } else if self.side_first() {
            if self.centered {
                ["RECTANGLE_CENTER", "MIDDLE_LINE_END", "EXPAND"][self.points.len()]
            } else {
                ["SIDE_START", "SIDE_END", "EXPAND"][self.points.len()]
            }
        } else if self.points.len() == 2 {
            "CONFIRM"
        } else if self.kind == DrawingKind::Polygon {
            match (self.centered, self.points.is_empty()) {
                (true, true) => "POLYGON_CENTER",
                (true, false) => "CORNER",
                (false, true) => "POLYGON_CORNER",
                (false, false) => "ACROSS",
            }
        } else if self.kind == DrawingKind::Circle {
            match (self.centered, self.points.is_empty()) {
                (false, true) => "DIAMETER_START",
                (false, false) => "DIAMETER_END",
                (true, true) => "CENTER",
                (true, false) => "RADIUS",
            }
        } else if self.centered {
            match (self.kind, self.points.is_empty()) {
                (DrawingKind::Rectangle, true) => "RECTANGLE_CENTER",
                (DrawingKind::Rectangle, false) => "CORNER",
                (_, true) => "MIDDLE",
                (_, false) => "LINE_END",
            }
        } else if self.points.is_empty() {
            "FIRST_POINT"
        } else {
            "SECOND_POINT"
        }
    }
    fn hint(&self) -> &'static str {
        match self.stage() {
            "CANCELLED" => "Drawing cancelled",
            "COMPLETE" => "Drawing intent ready",
            "FIRST_POINT" => "Place the first point",
            "SECOND_POINT" => "Place the second point",
            "FIRST_ENDPOINT" => "Place the first arc endpoint",
            "SECOND_ENDPOINT" => "Place the second arc endpoint",
            "SAGITTA" => "Choose arc height and side",
            "THROUGH_POINT" => "Place a point on the arc",
            "CENTER" => "Place the circle centre",
            "RADIUS" => "Choose the radius",
            "DIAMETER_START" => "Place one end of the diameter",
            "DIAMETER_END" => "Place the opposite end of the diameter",
            "RECTANGLE_CENTER" => "Place the rectangle's centre",
            "CORNER" => "Place a corner",
            "MIDDLE" => "Place the line's middle",
            "LINE_END" => "Place one end of the line",
            "CHORD_MIDDLE" => "Place the middle between the arc's ends",
            "ARC_ENDPOINT" => "Place one arc endpoint",
            "POLYGON_CENTER" => "Place the polygon's centre",
            "POLYGON_CORNER" => "Place a corner of the polygon",
            "ACROSS" => "Place the far side, across the centre",
            "SIDE_START" => "Place one end of the rectangle's first side",
            "SIDE_END" => "Place the side's other end, at any angle",
            "MIDDLE_LINE_END" => "Place one end of the rectangle's middle line",
            "EXPAND" => "Pull the side out into the rectangle",
            _ => "Confirm selected inputs",
        }
    }
    /// The sizes that can be typed, by the field's name.
    fn numeric_names(&self) -> &'static [&'static str] {
        match (self.kind, self.method) {
            (DrawingKind::Line, _) => &["length", "angle"],
            (DrawingKind::Rectangle, _) => &["width", "height"],
            // A polygon's are its corners' circle's.
            (DrawingKind::Circle | DrawingKind::Polygon, _) => &["radius", "diameter"],
            // Three placed points leave no size to type.
            (DrawingKind::Arc, DrawingMethod::ThreePoints) => &[],
            (DrawingKind::Arc, _) => &["sagitta", "radius"],
        }
    }
    /// The height over the chord from `start` to `end` of the arc through `via`, positive to
    /// the chord's left.
    fn sagitta_through(start: [f64; 2], via: [f64; 2], end: [f64; 2]) -> Result<f64> {
        let chord = numeric(Segment2::new(start, end))?;
        let middle = numeric(chord.point_at(0.5))?;
        let direction = chord.direction();
        let half = chord.length() / 2.0;
        let offset = [via[0] - middle[0], via[1] - middle[1]];
        let along = offset[0] * direction[0] + offset[1] * direction[1];
        let above = offset[1] * direction[0] - offset[0] * direction[1];
        if above == 0.0 {
            return Err(SketchError::new(
                "INVALID_ARC",
                "the three points lie on one line",
            ));
        }
        // The circle's centre sits `centre` above the chord's middle, and the arc's top a
        // radius farther on the side of `via`. The two tops multiply to minus half squared,
        // which gives the nearer one without subtracting two close numbers.
        let centre = ((along - half) * (along + half) + above * above) / (2.0 * above);
        let radius = half.hypot(centre).copysign(above);
        let height = if centre * above >= 0.0 {
            centre + radius
        } else {
            -(half * half) / (centre - radius)
        };
        if !height.is_finite() || height == 0.0 {
            return Err(SketchError::new(
                "INVALID_ARC",
                "the three points lie on one line",
            ));
        }
        if height.abs() > half * (1.0 + 1e-12) {
            return Err(SketchError::new(
                "INVALID_ARC",
                "an arc is at most a half circle: place the end beyond the middle point",
            ));
        }
        // A half circle within rounding is the half circle.
        Ok(height.clamp(-half, half))
    }
    fn active(&self) -> Result<()> {
        if self.cancelled || self.intent.is_some() {
            Err(SketchError::new(
                "SESSION_FINISHED",
                "drawing session has already ended",
            ))
        } else {
            Ok(())
        }
    }
    pub fn update(
        &mut self,
        position: [f64; 2],
        snap: Option<SnapCandidate>,
    ) -> Result<DrawingPreview> {
        self.active()?;
        finite(position)?;
        let p = if let Some(snap) = snap {
            snap.validate()?;
            if snap.document_id != self.document.id || snap.revision != self.document.revision {
                return Err(SketchError::new(
                    "STALE_SNAP",
                    "snap belongs to another document or revision",
                ));
            }
            if let Some(id) = &snap.point_id {
                if self
                    .document
                    .point(id)
                    .is_none_or(|p| p.position != snap.position)
                {
                    return Err(SketchError::new(
                        "INVALID_SNAP",
                        "shared point snap does not match its source",
                    ));
                }
            }
            DrawingPoint {
                position: snap.position,
                point_id: snap.point_id.clone(),
                snap: Some(snap),
            }
        } else {
            DrawingPoint::new(position)
        };
        self.cursor = Some(p);
        Ok(self.preview())
    }
    pub fn set_numeric(&mut self, name: &str, value: Option<f64>) -> Result<DrawingPreview> {
        self.active()?;
        if !self.numeric_names().contains(&name) {
            return Err(SketchError::new(
                "INVALID_NUMERIC_FIELD",
                "numeric field does not belong to this tool",
            ));
        }
        let (name, value) = if name == "diameter" {
            ("radius", value.map(|v| v / 2.0))
        } else {
            (name, value)
        };
        if let Some(value) = value {
            if !value.is_finite() {
                return Err(SketchError::new(
                    "INVALID_NUMBER",
                    "drawing parameter must be finite",
                ));
            }
            if name != "angle" && (value == 0.0 || name != "sagitta" && value < 0.0) {
                return Err(SketchError::new(
                    "INVALID_SIZE",
                    "drawing size must be positive; sagitta must be nonzero",
                ));
            }
            self.numeric.insert(name.into(), value);
            if self.kind == DrawingKind::Arc {
                self.numeric.remove(if name == "sagitta" {
                    "radius"
                } else {
                    "sagitta"
                });
            }
        } else {
            self.numeric.remove(name);
        }
        Ok(self.preview())
    }
    fn adjusted(p: DrawingPoint, position: [f64; 2], scale: f64) -> DrawingPoint {
        if p.position == position {
            return p;
        }
        if p.point_id.is_some() || p.snap.is_some() {
            let ulp = |v: f64| {
                let v = v.abs();
                if v == 0.0 {
                    f64::from_bits(1)
                } else {
                    f64::from_bits(v.to_bits() + 1) - v
                }
            };
            let tolerance = (1e-12 * scale).max(
                4.0 * position
                    .into_iter()
                    .chain(p.position)
                    .map(ulp)
                    .fold(0.0, f64::max),
            );
            if tolerance < scale * 1e-6 && distance(p.position, position) <= tolerance {
                return p;
            }
        }
        DrawingPoint::new(position)
    }
    fn computed(&self, points: &[DrawingPoint]) -> Result<Option<Computed>> {
        if points.is_empty() {
            return Ok(None);
        }
        let axis = self.document.drawing_axis_angle;
        let (final_points, parameters, shown) = if self.side_first() {
            // The first side's two ends, at any angle, and the cursor: how far the rectangle
            // reaches to one side of it. Centred, the first click is the rectangle's middle,
            // the side drawn half its middle line, and it reaches as far to both sides.
            let Some(placed) = points.get(1) else {
                return Ok(None);
            };
            let start = &points[0];
            let end = self.side_end(start, placed.clone());
            let side = numeric(Segment2::new(start.position, end.position))?;
            let along = side.direction();
            let left = [-along[1], along[0]];
            let half = if self.centered { 0.5 } else { 1.0 };
            let width = side.length() / half;
            let mut reach = self.cursor.as_ref().map_or(0.0, |c| {
                (c.position[0] - start.position[0]) * left[0]
                    + (c.position[1] - start.position[1]) * left[1]
            });
            if let Some(height) = self.numeric.get("height") {
                reach = (height * half).copysign(if reach == 0.0 { 1.0 } else { reach });
            } else if reach == 0.0 {
                // The cursor on the side's line, or none yet: the side alone.
                return Ok(None);
            }
            let far = DrawingPoint::new([
                end.position[0] + reach * left[0],
                end.position[1] + reach * left[1],
            ]);
            let near = if self.centered {
                Self::mirrored(far.position, start.position)
            } else {
                start.clone()
            };
            let shown = if self.centered {
                vec![near.clone(), start.clone(), end.clone(), far.clone()]
            } else {
                vec![near.clone(), end.clone(), far.clone()]
            };
            (
                vec![near, far],
                vec![
                    ("width".into(), width),
                    ("height".into(), reach.abs() / half),
                    ("axis_angle".into(), along[1].atan2(along[0])),
                ],
                shown,
            )
        } else if self.kind == DrawingKind::Arc && self.method == DrawingMethod::ThreePoints {
            // The cursor is the arc's end, and nothing typed stands in for it.
            let (Some(via), Some(end)) = (points.get(1), &self.cursor) else {
                return Ok(None);
            };
            let start = &points[0];
            let height = Self::sagitta_through(start.position, via.position, end.position)?;
            let arc = numeric(Arc2::from_sagitta(start.position, end.position, height))?;
            (
                vec![start.clone(), end.clone()],
                vec![
                    ("sagitta".into(), height),
                    ("radius".into(), arc.radius()),
                    ("clockwise".into(), if arc.clockwise { 1.0 } else { 0.0 }),
                ],
                vec![start.clone(), via.clone(), end.clone()],
            )
        } else if self.kind == DrawingKind::Arc {
            if points.len() < 2 {
                return Ok(None);
            }
            // Centred, the first click is the chord's middle and the start mirrors the end.
            let a = &if self.centered {
                Self::mirrored(points[1].position, points[0].position)
            } else {
                points[0].clone()
            };
            let b = &points[1];
            let chord = numeric(Segment2::new(a.position, b.position))?;
            let middle = numeric(chord.point_at(0.5))?;
            let direction = chord.direction();
            let left = [-direction[1], direction[0]];
            let mut h = self.cursor.as_ref().map_or(0.0, |c| {
                (c.position[0] - middle[0]) * left[0] + (c.position[1] - middle[1]) * left[1]
            });
            if let Some(value) = self.numeric.get("sagitta") {
                h = *value;
            } else if let Some(radius) = self.numeric.get("radius") {
                let half = chord.length() / 2.0;
                if *radius < half {
                    return Err(SketchError::new(
                        "INVALID_RADIUS",
                        "arc radius must be at least half the chord",
                    ));
                }
                let root = (radius - half).sqrt() * (radius + half).sqrt();
                h = (half * (half / (radius + root))).copysign(if h == 0.0 { 1.0 } else { h });
            } else if self.cursor.is_none() {
                return Ok(None);
            }
            let arc = numeric(Arc2::from_sagitta(a.position, b.position, h))?;
            (
                vec![a.clone(), b.clone()],
                vec![
                    ("sagitta".into(), h),
                    ("radius".into(), arc.radius()),
                    ("clockwise".into(), if arc.clockwise { 1.0 } else { 0.0 }),
                ],
                if self.centered {
                    vec![a.clone(), points[0].clone(), b.clone()]
                } else {
                    vec![a.clone(), b.clone()]
                },
            )
        } else {
            // A two-point circle's centre: the intent's first input in place of the click.
            let mut centre = None;
            // Drawn across, a polygon's corner is its first click, a circle's rim the cursor.
            let mut corner_first = false;
            // A centred line's or rectangle's first click, its middle: the intent's first
            // input mirrors the second through it, and a size is twice the half from it.
            let pivot = (self.centered && !self.round()).then(|| points[0].clone());
            let half = if pivot.is_some() { 0.5 } else { 1.0 };
            let mut a = points[0].clone();
            let mut b = points
                .get(1)
                .cloned()
                .or_else(|| self.cursor.clone())
                .or_else(|| {
                    if self.numeric.is_empty() {
                        None
                    } else {
                        Some(DrawingPoint::new(a.position))
                    }
                });
            let Some(mut b) = b.take() else {
                return Ok(None);
            };
            let delta = [b.position[0] - a.position[0], b.position[1] - a.position[1]];
            let parameters = match self.kind {
                DrawingKind::Line => {
                    let length = self
                        .numeric
                        .get("length")
                        .copied()
                        .unwrap_or_else(|| delta[0].hypot(delta[1]) / half);
                    let angle = self.numeric.get("angle").copied().unwrap_or_else(|| {
                        if delta != [0.0, 0.0] {
                            delta[1].atan2(delta[0]) - axis
                        } else {
                            0.0
                        }
                    });
                    if !self.numeric.is_empty() {
                        b = Self::adjusted(
                            b,
                            [
                                a.position[0] + length * half * (angle + axis).cos(),
                                a.position[1] + length * half * (angle + axis).sin(),
                            ],
                            length,
                        );
                    }
                    if let Some(pivot) = &pivot {
                        a = Self::mirrored(b.position, pivot.position);
                    }
                    let line = numeric(Segment2::new(a.position, b.position))?;
                    let d = line.direction();
                    vec![
                        ("length".into(), line.length()),
                        ("angle".into(), d[1].atan2(d[0]) - axis),
                        ("axis_angle".into(), axis),
                    ]
                }
                DrawingKind::Rectangle => {
                    let da = local_to_drawing(a.position, axis);
                    let db = local_to_drawing(b.position, axis);
                    let typed_width = self.numeric.get("width").copied();
                    let typed_height = self.numeric.get("height").copied();
                    let width = typed_width.unwrap_or((db[0] - da[0]).abs() / half);
                    let height = typed_height.unwrap_or((db[1] - da[1]).abs() / half);
                    if width <= 0.0 || height <= 0.0 {
                        return Err(SketchError::new(
                            "INVALID_SIZE",
                            "rectangle needs positive width and height",
                        ));
                    }
                    if !self.numeric.is_empty() {
                        let sign = |x: f64| if x == 0.0 { 1.0 } else { x };
                        let opposite = [
                            da[0] + (width * half).copysign(sign(db[0] - da[0])),
                            da[1] + (height * half).copysign(sign(db[1] - da[1])),
                        ];
                        b = Self::adjusted(b, drawing_to_local(opposite, axis), width.max(height));
                    }
                    // A centred rectangle's sides are measured between the corners it ends in.
                    let (width, height) = match &pivot {
                        Some(pivot) => {
                            a = Self::mirrored(b.position, pivot.position);
                            let da = local_to_drawing(a.position, axis);
                            let db = local_to_drawing(b.position, axis);
                            (
                                typed_width.unwrap_or((db[0] - da[0]).abs()),
                                typed_height.unwrap_or((db[1] - da[1]).abs()),
                            )
                        }
                        None => (width, height),
                    };
                    vec![
                        ("width".into(), width),
                        ("height".into(), height),
                        ("axis_angle".into(), axis),
                    ]
                }
                // Not centred, a circle is drawn between the ends of a diameter.
                DrawingKind::Circle if !self.centered => {
                    let d = delta[0].hypot(delta[1]);
                    let typed = self.numeric.get("radius").copied();
                    let radius = typed.unwrap_or(d / 2.0);
                    let middle = if typed.is_some() {
                        // The first point stays, and the typed size runs toward the cursor.
                        let angle = if d != 0.0 {
                            delta[1].atan2(delta[0])
                        } else {
                            axis
                        };
                        let (c, s) = (angle.cos(), angle.sin());
                        b = Self::adjusted(
                            b,
                            [
                                a.position[0] + 2.0 * radius * c,
                                a.position[1] + 2.0 * radius * s,
                            ],
                            2.0 * radius,
                        );
                        [a.position[0] + radius * c, a.position[1] + radius * s]
                    } else {
                        [
                            0.5 * (a.position[0] + b.position[0]),
                            0.5 * (a.position[1] + b.position[1]),
                        ]
                    };
                    numeric(Circle2::new(middle, radius))?;
                    centre = Some(DrawingPoint::new(middle));
                    vec![("radius".into(), radius)]
                }
                // Not centred, the first click is a polygon's corner and the cursor is
                // straight across its centre: the far corner, or the far side's middle.
                DrawingKind::Polygon if !self.centered => {
                    let d = delta[0].hypot(delta[1]);
                    let span = Self::polygon_span(self.sides);
                    let typed = self.numeric.get("radius").copied();
                    let radius = typed.unwrap_or(d / span);
                    let angle = if d != 0.0 {
                        delta[1].atan2(delta[0])
                    } else {
                        axis
                    };
                    let (c, s) = (angle.cos(), angle.sin());
                    if typed.is_some() {
                        // The corner stays, and the typed size runs toward the cursor.
                        b = Self::adjusted(
                            b,
                            [
                                a.position[0] + span * radius * c,
                                a.position[1] + span * radius * s,
                            ],
                            span * radius,
                        );
                    }
                    let middle = [a.position[0] + radius * c, a.position[1] + radius * s];
                    numeric(Circle2::new(middle, radius))?;
                    centre = Some(DrawingPoint::new(middle));
                    corner_first = true;
                    self.round_parameters(radius)
                }
                // Centred, a circle's or polygon's first click is its centre and the cursor
                // on its rim: a polygon's corner.
                DrawingKind::Circle | DrawingKind::Polygon => {
                    let d = delta[0].hypot(delta[1]);
                    let radius = self.numeric.get("radius").copied().unwrap_or(d);
                    numeric(Circle2::new(a.position, radius))?;
                    if self.numeric.contains_key("radius") {
                        let angle = if d != 0.0 {
                            delta[1].atan2(delta[0])
                        } else {
                            axis
                        };
                        b = Self::adjusted(
                            b,
                            [
                                a.position[0] + radius * angle.cos(),
                                a.position[1] + radius * angle.sin(),
                            ],
                            radius,
                        );
                    }
                    self.round_parameters(radius)
                }
                DrawingKind::Arc => unreachable!(),
            };
            match (centre, pivot) {
                (Some(centre), _) => (
                    vec![
                        centre.clone(),
                        if corner_first { a.clone() } else { b.clone() },
                    ],
                    parameters,
                    vec![a, centre, b],
                ),
                (None, Some(pivot)) => (vec![a.clone(), b.clone()], parameters, vec![a, pivot, b]),
                (None, None) => (vec![a.clone(), b.clone()], parameters, vec![a, b]),
            }
        };
        let intent = DrawingIntent {
            kind: self.kind,
            points: final_points,
            parameters,
            observed_document_id: self.document.id.clone(),
            observed_revision: self.document.revision,
        };
        intent.validate()?;
        Ok(Some((intent, shown)))
    }
    /// A circle's sizes, and a polygon's with its sides.
    fn round_parameters(&self, radius: f64) -> Vec<(String, f64)> {
        let mut parameters = vec![("radius".into(), radius)];
        if self.kind == DrawingKind::Polygon {
            parameters.push(("sides".into(), f64::from(self.sides)));
        }
        parameters
    }
    /// A new point where `p` lands mirrored through `pivot`.
    fn mirrored(p: [f64; 2], pivot: [f64; 2]) -> DrawingPoint {
        DrawingPoint::new([2.0 * pivot[0] - p[0], 2.0 * pivot[1] - p[1]])
    }
    pub fn preview(&self) -> DrawingPreview {
        let mut raw = self.points.clone();
        if let Some(c) = &self.cursor {
            // A side-first rectangle's side runs as far as a typed width says.
            let c = &if self.side_first() && raw.len() == 1 {
                self.side_end(&raw[0], c.clone())
            } else {
                c.clone()
            };
            // A centred shape with its middle placed shows the far input too: a two-point
            // arc's chord before it has a height, or a shape that is not valid yet.
            if self.centered && !self.round() && raw.len() == 1 {
                raw.insert(0, Self::mirrored(c.position, raw[0].position));
            }
            raw.push(c.clone());
        }
        let result = if self.cancelled {
            Ok(None)
        } else if let Some(intent) = &self.intent {
            Ok(Some((intent.clone(), self.shown.clone())))
        } else {
            self.computed(&self.points)
        };
        let (intent, shown, diagnostic) = match result {
            Ok(Some((intent, shown))) => (Some(intent), shown, String::new()),
            Ok(None) => (None, raw, String::new()),
            Err(e) => (None, raw, e.message),
        };
        DrawingPreview {
            kind: self.kind,
            method: self.method,
            stage: self.stage().into(),
            hint: self.hint().into(),
            points: if self.cancelled { vec![] } else { shown },
            parameters: intent.as_ref().map_or(vec![], |i| i.parameters.clone()),
            valid: intent.is_some(),
            diagnostic,
            intent,
            centered: self.centered,
        }
    }
    pub fn confirm(
        &mut self,
        position: Option<[f64; 2]>,
        snap: Option<SnapCandidate>,
    ) -> Result<Option<DrawingIntent>> {
        self.active()?;
        if position.is_some() || snap.is_some() {
            let p = position
                .or_else(|| snap.as_ref().map(|s| s.position))
                .expect("position or snap");
            self.update(p, snap)?;
        }
        let computed = if self.points.len() < 2 {
            let Some(cursor) = &self.cursor else {
                if self.points.len() == 1 && self.kind != DrawingKind::Arc {
                    if let Some((intent, shown)) = self.computed(&self.points)? {
                        self.shown = shown;
                        self.intent = Some(intent.clone());
                        return Ok(Some(intent));
                    }
                }
                return Err(SketchError::new(
                    "MISSING_INPUT",
                    "place the next drawing input",
                ));
            };
            let mut points = self.points.clone();
            points.push(match points.first() {
                Some(start) if self.side_first() => self.side_end(start, cursor.clone()),
                _ => cursor.clone(),
            });
            if points.len() == 1 {
                self.points = points;
                self.cursor = None;
                return Ok(None);
            }
            if self.kind == DrawingKind::Arc || self.side_first() {
                numeric(Segment2::new(points[0].position, points[1].position))?;
                self.points = points;
                self.cursor = None;
                return Ok(None);
            }
            self.computed(&points)?
        } else {
            self.computed(&self.points)?
        };
        let (intent, shown) = computed.ok_or_else(|| {
            SketchError::new("MISSING_INPUT", "choose the remaining drawing parameter")
        })?;
        self.points = intent.points.clone();
        self.shown = shown;
        self.cursor = None;
        self.intent = Some(intent.clone());
        Ok(Some(intent))
    }
    pub fn back(&mut self) -> Result<DrawingPreview> {
        self.active()?;
        self.points.pop();
        self.cursor = None;
        Ok(self.preview())
    }
    pub fn cancel(&mut self) -> Result<()> {
        if self.intent.is_some() {
            return Err(SketchError::new(
                "SESSION_FINISHED",
                "drawing intent is already complete",
            ));
        }
        self.points.clear();
        self.cursor = None;
        self.numeric.clear();
        self.cancelled = true;
        Ok(())
    }
}
