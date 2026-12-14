use crate::bridge::Stroke;
use gpui::{prelude::*, *};
use serde_json::{Value, json};
use std::{cell::Cell, rc::Rc};

pub type Surface = Rc<Cell<Bounds<Pixels>>>;
pub type Path2 = Vec<[f32; 2]>;

#[derive(Clone, Copy)]
pub struct Fit {
    x: f32,
    y: f32,
    scale: f32,
}

impl Fit {
    pub fn new(size: Size<Pixels>, bounds: [f32; 4]) -> Self {
        let [l, t, r, b] = bounds;
        let w: f32 = size.width.into();
        let h: f32 = size.height.into();
        let scale = ((w - 36.) / (r - l).max(10.))
            .min((h - 36.) / (b - t).max(10.))
            .max(0.01);
        Self {
            x: (w - (r + l) * scale) / 2.,
            y: (h - (b + t) * scale) / 2.,
            scale,
        }
    }
    fn at(&self, [x, y]: [f32; 2]) -> Point<Pixels> {
        point(px(self.x + x * self.scale), px(self.y + y * self.scale))
    }
    pub fn nearest(&self, strokes: &[Stroke], pos: Point<Pixels>) -> Option<u32> {
        let mut best = 12_f32.powi(2);
        let mut hit = None;
        for s in strokes {
            let mut prev = None;
            for &p in &s.points {
                let b = self.at(p);
                let a = prev.unwrap_or(b);
                let (dx, dy) = (f32::from(b.x - a.x), f32::from(b.y - a.y));
                let (x, y) = (f32::from(pos.x - a.x), f32::from(pos.y - a.y));
                let u = ((x * dx + y * dy) / (dx * dx + dy * dy).max(0.0001)).clamp(0., 1.);
                let distance = (x - u * dx).powi(2) + (y - u * dy).powi(2);
                if distance < best {
                    best = distance;
                    hit = Some(s.id);
                }
                prev = Some(b);
            }
        }
        hit
    }
}

pub fn extent<'a>(strokes: impl Iterator<Item = &'a Stroke>) -> [f32; 4] {
    path_extent(strokes.map(|s| &s.points))
}

pub fn path_extent<'a>(paths: impl Iterator<Item = &'a Path2>) -> [f32; 4] {
    let mut rect = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &[x, y] in paths.flatten() {
        rect = [
            rect[0].min(x),
            rect[1].min(y),
            rect[2].max(x),
            rect[3].max(y),
        ];
    }
    if rect[0].is_finite() {
        rect
    } else {
        [0., 0., 800., 450.]
    }
}

pub fn paint_line(
    points: impl Iterator<Item = Point<Pixels>>,
    color: u32,
    width: f32,
    window: &mut Window,
) {
    let mut points = points;
    let Some(first) = points.next() else { return };
    let mut path = PathBuilder::stroke(px(width));
    path.move_to(first);
    path.line_to(first + point(px(0.1), px(0.1)));
    for p in points {
        path.line_to(p);
    }
    if let Ok(path) = path.build() {
        window.paint_path(path, rgb(color));
    }
}

pub fn drawing(
    surface: Surface,
    paths: Vec<(Path2, u32, f32)>,
    rect: [f32; 4],
) -> impl IntoElement {
    canvas(
        move |b, _, _| surface.set(b),
        move |bounds, _, window, _| {
            let fit = Fit::new(bounds.size, rect);
            for (path, color, width) in paths {
                paint_line(
                    path.into_iter().map(|p| bounds.origin + fit.at(p)),
                    color,
                    width,
                    window,
                );
            }
        },
    )
    .size_full()
}

#[derive(Default)]
pub struct Pad {
    pub surface: Surface,
    pub ink: Vec<Vec<[f64; 6]>>,
    pub size: Option<[f32; 2]>,
    pub down: bool,
    pub pressure: bool,
    pub tilt: bool,
    pub hover: Option<Point<Pixels>>,
    start: Option<f64>,
}

impl Pad {
    pub fn size(&self) -> [f32; 2] {
        let b = self.surface.get();
        self.size
            .unwrap_or([b.size.width.into(), b.size.height.into()])
    }
    pub fn clear(&mut self) {
        self.ink.clear();
        self.size = None;
        self.start = None;
        self.down = false;
        self.hover = None;
    }
    pub fn pen_position(&self, x: f32, y: f32, aspect: f32) -> Point<Pixels> {
        let b = self.surface.get();
        let [w, h] = self.size();
        let width = w.min(h * aspect);
        let height = width / aspect;
        b.origin
            + point(
                b.size.width * (0.5 + (x - 0.5) * width / w.max(1.)),
                b.size.height * (0.5 + (y - 0.5) * height / h.max(1.)),
            )
    }
    pub fn push(&mut self, pos: Point<Pixels>, time: f64, pressure: f32, tilt: [f32; 2]) {
        let bounds = self.surface.get();
        if !bounds.contains(&pos) {
            self.down = false;
            return;
        }
        let [w, h] = self.size();
        self.size = Some([w, h]);
        let p = pos - bounds.origin;
        let x = f32::from(p.x) * w / f32::from(bounds.size.width);
        let y = f32::from(p.y) * h / f32::from(bounds.size.height);
        let t = time - *self.start.get_or_insert(time);
        if !self.down {
            self.ink.push(vec![]);
            self.down = true;
        }
        self.ink.last_mut().unwrap().push([
            x.into(),
            y.into(),
            t.max(0.),
            pressure.into(),
            tilt[0].into(),
            tilt[1].into(),
        ]);
    }
    pub fn export(&self, pen: bool) -> Vec<Value> {
        self.ink
            .iter()
            .enumerate()
            .map(|(id, path)| {
                let telemetry = (pen && self.tilt)
                    .then(|| path.iter().map(|p| [p[4], p[5], 0.]).collect::<Vec<_>>());
                json!({"id":id,"pointer_type":if pen {"pen"} else {"mouse"},
                "pressure_reported":pen && self.pressure,
                "points":path.iter().map(|p|&p[..4]).collect::<Vec<_>>(),"telemetry":telemetry})
            })
            .collect()
    }
    pub fn view(&self, ppm: f32) -> impl IntoElement + use<> {
        let surface = self.surface.clone();
        let paths = self.ink.clone();
        let hover = self.hover;
        let [w, h] = self.size();
        canvas(
            move |b, _, _| surface.set(b),
            move |b, _, window, _| {
                let width: f32 = b.size.width.into();
                let height: f32 = b.size.height.into();
                let (sx, sy) = if w > 0. && h > 0. {
                    (width / w, height / h)
                } else {
                    (1., 1.)
                };
                let mut y = ppm * 12. * sy;
                while y < height {
                    paint_line(
                        [
                            b.origin + point(px(0.), px(y)),
                            b.origin + point(px(width), px(y)),
                        ]
                        .into_iter(),
                        0xdce3e9,
                        1.,
                        window,
                    );
                    y += ppm * 12. * sy;
                }
                for path in paths {
                    paint_line(
                        path.iter()
                            .map(|p| b.origin + point(px(p[0] as f32 * sx), px(p[1] as f32 * sy))),
                        0x192f52,
                        2.1,
                        window,
                    );
                }
                if let Some(p) = hover {
                    for d in [point(px(6.), px(0.)), point(px(0.), px(6.))] {
                        paint_line([p - d, p + d].into_iter(), 0x009463, 1.5, window);
                    }
                }
            },
        )
        .size_full()
    }
}

#[cfg(test)]
mod tests {
    use super::Pad;
    use gpui::{Bounds, point, px, size};
    use serde_json::json;
    #[test]
    fn tablet_preserves_scale_lifts_and_relative_time() {
        let mut pad = Pad {
            pressure: true,
            tilt: true,
            ..Default::default()
        };
        pad.surface.set(Bounds::new(
            point(px(120.), px(60.)),
            size(px(800.), px(600.)),
        ));
        let a = pad.pen_position(0., 0., 2.);
        let b = pad.pen_position(0.5, 0.5, 2.);
        assert_eq!(a, point(px(120.), px(160.)));
        pad.push(a, 12345., 0.25, [-8., 12.]);
        pad.push(b, 12355., 0.5, [0., 0.]);
        pad.down = false;
        pad.push(a, 12400., 0.75, [0., 0.]);
        let ink = pad.export(true);
        assert_eq!(ink.len(), 2);
        assert_eq!(ink[0]["points"][1], json!([400., 300., 10., 0.5]));
        assert_eq!(ink[0]["telemetry"][0], json!([-8., 12., 0.]));
        assert_eq!(ink[1]["points"][0][2], 55.);
    }
}
