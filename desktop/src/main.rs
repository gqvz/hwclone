mod bridge;
mod ink;
mod tablet;
mod views;

use bridge::{Info, Page};
use gpui::{prelude::*, *};
use gpui_component::slider::SliderState;
use gpui_component::{Root, Theme, ThemeMode, input::InputState};
use ink::{Fit, Pad, Path2, Surface};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Library,
    Import,
    Capture,
    Review,
    Render,
}

type Field = Entity<InputState>;
fn value(input: &Field, cx: &App) -> String {
    input.read(cx).value().to_string()
}
fn fill(input: &Field, text: impl Into<SharedString>, w: &mut Window, cx: &mut App) {
    input.update(cx, |input, cx| input.set_value(text, w, cx));
}

struct Studio {
    tab: Tab,
    busy: bool,
    error: bool,
    message: String,
    library: Vec<Info>,
    page: Option<Page>,
    selected: Option<usize>,
    ids: Vec<u32>,
    kind: String,
    zoom: bool,
    surface: Surface,
    writer: Field,
    prompt: Field,
    transcript: Field,
    identity: Field,
    document: Field,
    guide: String,
    example: Vec<Path2>,
    pad: Pad,
    device: String,
    pen: Option<tablet::Stream>,
    devices: Vec<(String, String)>,
    clock: Instant,
    ppm: f32,
    mode: &'static str,
    lettering: &'static str,
    ballpoint: bool,
    centre_fill: Entity<SliderState>,
    scanned_copy: bool,
    messiness: [usize; 4],
    output: Option<PathBuf>,
    photo: Option<PathBuf>,
}

impl Studio {
    fn new(w: &mut Window, cx: &mut Context<Self>) -> Self {
        let centre_fill = cx.new(|_| {
            SliderState::new()
                .min(0.)
                .max(100.)
                .step(1.)
                .default_value(95.)
        });
        cx.observe(&centre_fill, |_, _, cx| cx.notify()).detach();
        let mut field = |placeholder: &'static str, default: &'static str, rows: usize| {
            cx.new(|cx| {
                let input = InputState::new(w, cx)
                    .placeholder(placeholder)
                    .default_value(default);
                if rows > 1 {
                    input.multi_line(true).rows(rows)
                } else {
                    input
                }
            })
        };
        let mut app = Self {
            tab: Tab::Library,
            busy: false,
            error: false,
            message: String::new(),
            library: vec![],
            page: None,
            selected: None,
            ids: vec![],
            kind: "word".into(),
            zoom: false,
            surface: Default::default(),
            writer: field("Writer name", "me", 1),
            prompt: field("Paste the exact lines you will write…", "", 4),
            transcript: field("Page transcript, one written line per row", "", 3),
            identity: field("Tag identity", "", 1),
            document: field("Write a Markdown document…", "", 6),
            guide: String::new(),
            example: vec![],
            pad: Pad::default(),
            device: "Pointer".into(),
            pen: None,
            devices: tablet::devices(),
            clock: Instant::now(),
            ppm: 3.78,
            mode: "normal",
            lettering: "letters",
            ballpoint: false,
            centre_fill,
            scanned_copy: false,
            messiness: [0; 4],
            output: None,
            photo: None,
        };
        let mut args = std::env::args_os().skip(1);
        if let Some(path) = args.next() {
            let source = PathBuf::from(path);
            let text = args.next().map(std::fs::read_to_string).transpose();
            match text {
                Ok(prompt) => app.run(
                    json!({"action":"import","path":source.canonicalize().unwrap_or(source),
                    "text":prompt.unwrap_or_default(),"writer":"me"}),
                    "Importing your note…",
                    w,
                    cx,
                ),
                Err(e) => app.fail(format!("Cannot read prompt: {e}")),
            }
        } else {
            app.run(json!({"action":"list"}), "Opening library", w, cx);
        }
        app
    }

    fn fail(&mut self, msg: impl Into<String>) {
        self.error = true;
        self.message = msg.into();
    }

    fn go(&mut self, tab: Tab) {
        self.tab = tab;
        self.message.clear();
        self.pad.down = false;
        if tab != Tab::Capture {
            self.pen = None;
            self.pad.hover = None;
            if self.pad.ink.is_empty() {
                self.device = "Pointer".into();
            }
        }
        if tab == Tab::Capture {
            self.devices = tablet::devices();
        }
    }

    fn run(&mut self, mut req: Value, status: &str, w: &mut Window, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.error = false;
        self.message = status.into();
        let action = req["action"].as_str().unwrap().to_owned();
        req["mode"] = json!(self.mode);
        let job = cx
            .background_executor()
            .spawn(async move { bridge::worker(req) });
        cx.spawn_in(w, async move |this, cx| {
            let result = job.await;
            let _ = this.update_in(cx, |app, w, cx| {
                app.busy = false;
                app.message.clear();
                if let Err(err) = result.and_then(|data| app.accept(&action, data, w, cx)) {
                    if action == "guide" {
                        app.guide.clear();
                    }
                    app.fail(format!("{err:#}"));
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn accept(
        &mut self,
        action: &str,
        mut data: Value,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> anyhow::Result<()> {
        if data["library"].is_array() {
            self.library = serde_json::from_value(data["library"].take())?;
        }
        match action {
            "list" => {}
            "guide" => self.example = serde_json::from_value(data["paths"].take())?,
            "prompt" => {
                fill(
                    &self.prompt,
                    data["text"].as_str().unwrap_or("").to_owned(),
                    w,
                    cx,
                );
                self.guide.clear();
            }
            "render" => {
                self.output = Some(PathBuf::from(data["output"].as_str().unwrap()));
                self.message = format!(
                    "{} recorded  •  {} assembled  •  {} mixed  •  {} font  •  {} page(s)",
                    data["recorded_words"],
                    data["composed_words"],
                    data["mixed_words"],
                    data["font_words"],
                    data["pages"]
                );
                if let Some(letters) = data["missing_letters"].as_array().filter(|v| !v.is_empty())
                {
                    self.message.push_str("  •  Record: ");
                    self.message.push_str(
                        &letters
                            .iter()
                            .filter_map(|c| c.as_str())
                            .collect::<Vec<_>>()
                            .join(" "),
                    );
                }
            }
            _ => {
                let page: Page = serde_json::from_value(data)?;
                fill(&self.transcript, page.text.clone(), w, cx);
                fill(&self.writer, page.info.writer.clone(), w, cx);
                if action == "capture" {
                    self.pad.clear();
                    self.device = "Pointer".into();
                }
                if action == "import" {
                    self.go(Tab::Library);
                    self.message = format!("Added “{}” to your library", page.info.title);
                } else {
                    self.go(Tab::Review);
                }
                self.page = Some(page);
                self.zoom = false;
                let next = self
                    .page
                    .as_ref()
                    .unwrap()
                    .tags
                    .iter()
                    .position(|t| !t.approved());
                self.select(next, w, cx);
                if action == "save" {
                    self.message = "Review saved".into();
                }
            }
        }
        Ok(())
    }

    fn choose(&mut self, photo: bool, w: &mut Window, cx: &mut Context<Self>) {
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(if photo { "Open" } else { "Import" }.into()),
        });
        cx.spawn_in(w, async move |this, cx| {
            let selected = picker.await;
            let _ = this.update_in(cx, |app, w, cx| {
                match selected {
                    Ok(Ok(Some(paths))) if !paths.is_empty() => {
                        let path = paths[0].clone();
                        if photo {
                            app.photo = Some(path);
                        } else if !path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
                            matches!(s.to_ascii_lowercase().as_str(), "sba" | "sbn" | "sbn2")
                        }) {
                            app.fail("Choose a Saber note ending in .sba, .sbn2 or .sbn.");
                        } else {
                            app.run(
                                json!({"action":"import","path":path,"writer":value(&app.writer,cx)}),
                                "Importing your note…",
                                w,
                                cx,
                            );
                        }
                    }
                    Ok(Ok(_)) => {}
                    _ => app.fail("Could not open the desktop file picker. Check your XDG portal."),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn open(&mut self, key: &str, index: usize, w: &mut Window, cx: &mut Context<Self>) {
        self.run(
            json!({"action":"open","key":key,"index":index}),
            "Opening ink",
            w,
            cx,
        );
    }

    fn select(&mut self, i: Option<usize>, w: &mut Window, cx: &mut Context<Self>) {
        self.selected = i;
        let tag = i.and_then(|i| self.page.as_ref()?.tags.get(i));
        self.ids = tag.map(|t| t.stroke_ids.clone()).unwrap_or_default();
        self.kind = tag
            .map(|t| t.unit_type.as_str())
            .unwrap_or("word")
            .to_owned();
        fill(
            &self.identity,
            tag.map(|t| t.identity.clone()).unwrap_or_default(),
            w,
            cx,
        );
    }

    fn review_rect(&self) -> [f32; 4] {
        let page = self.page.as_ref().unwrap();
        if self.zoom && !self.ids.is_empty() {
            let [x, y, r, b] =
                ink::extent(page.strokes.iter().filter(|s| self.ids.contains(&s.id)));
            let d = (b - y).max(24.) * 1.4;
            [x - d, y - d, r + d, b + d]
        } else {
            ink::extent(page.strokes.iter())
        }
    }

    fn hit(&mut self, pos: Point<Pixels>, w: &mut Window, cx: &mut Context<Self>) {
        let bounds = self.surface.get();
        let fit = Fit::new(bounds.size, self.review_rect());
        let p = self.page.as_ref().unwrap();
        let Some(id) = fit.nearest(&p.strokes, pos - bounds.origin) else {
            return;
        };
        if let Some(i) = self.ids.iter().position(|n| *n == id) {
            self.ids.remove(i);
        } else if let Some(i) = p.tags.iter().position(|t| t.stroke_ids.contains(&id)) {
            if self.selected == Some(i) {
                self.ids.push(id);
            } else {
                self.select(Some(i), w, cx);
            }
        } else {
            self.ids.push(id);
        }
    }

    fn save(&mut self, mode: &str, w: &mut Window, cx: &mut Context<Self>) {
        let p = self.page.as_ref().unwrap();
        let mut tags = p.tags.clone();
        let text = value(&self.transcript, cx);
        let mut verified = p.verified && text == p.text;
        match mode {
            "tag" => {
                let identity = value(&self.identity, cx).trim().to_string();
                if identity.is_empty() || self.ids.is_empty() {
                    self.fail("Select ink and enter an identity.");
                    return;
                }
                let mut tag = self.selected.map(|i| tags[i].clone()).unwrap_or_default();
                self.ids.sort_unstable();
                if tag.stroke_ids != self.ids
                    || tag.identity != identity
                    || tag.unit_type != self.kind
                {
                    tag.attrs.clear();
                    tag.attrs.insert("recognizer".into(), "manual".into());
                    verified = false;
                }
                tag.stroke_ids = self.ids.clone();
                tag.identity = identity;
                tag.unit_type = self.kind.clone();
                tag.set_approved(true);
                if let Some(i) = self.selected {
                    tags[i] = tag;
                } else {
                    tags.push(tag);
                }
            }
            "remove" => {
                if let Some(i) = self.selected {
                    tags.remove(i);
                    verified = false;
                } else {
                    return;
                }
            }
            "approve" => {
                for tag in &mut tags {
                    tag.set_approved(true);
                }
            }
            "verify" => verified = !p.verified,
            "align" => {
                self.run(
                    json!({"action":"align","key":p.info.key,"index":p.index,"text":text}),
                    "Realigning ink",
                    w,
                    cx,
                );
                return;
            }
            _ => {}
        }
        self.run(json!({"action":"save","key":p.info.key,"index":p.index,"tags":tags,"text":text,"verified":verified}),"Saving review",w,cx);
    }

    fn connect(&mut self, index: usize, w: &mut Window, cx: &mut Context<Self>) {
        if !self.pad.ink.is_empty() {
            self.fail("Save or clear the current drawing before changing devices.");
            return;
        }
        let (path, name) = &self.devices[index];
        let reading = self.pen.is_some();
        match tablet::start(path) {
            Err(e) => self.fail(e),
            Ok(stream) => {
                self.device = name.clone();
                self.pad.clear();
                self.pad.pressure = stream.pressure;
                self.pad.tilt = stream.tilt;
                self.pen = Some(stream);
                self.message = "Pen enabled • the active tablet area maps to the paper".into();
                self.error = false;
                if !reading {
                    self.read_pen(w, cx);
                }
            }
        }
    }

    fn read_pen(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(w, async move |this, cx| {
            loop {
                Timer::after(std::time::Duration::from_millis(8)).await;
                let state = this.update_in(cx, |app, w, cx| {
                    let Some(rx) = &app.pen else {
                        return false;
                    };
                    let mut changed = false;
                    loop {
                        let e = match rx.try_recv() {
                            Ok(e) => e,
                            Err(std::sync::mpsc::TryRecvError::Empty) => break,
                            Err(_) => {
                                app.pen = None;
                                app.pad.down = false;
                                app.pad.hover = None;
                                app.fail("Tablet disconnected.");
                                cx.notify();
                                return false;
                            }
                        };
                        if !w.is_window_active() || app.busy {
                            app.pad.hover = None;
                            app.pad.down = false;
                            continue;
                        }
                        let pos = app.pad.pen_position(e.x, e.y, rx.aspect);
                        app.pad.hover = e.in_range.then_some(pos);
                        changed = true;
                        if !e.down {
                            app.pad.down = false;
                            continue;
                        }
                        if e.eraser {
                            if !app.pad.down {
                                app.pad.ink.pop();
                                app.pad.down = true;
                            }
                        } else {
                            app.pad
                                .push(pos, e.time_ms, e.pressure, [e.tilt_x, e.tilt_y]);
                        }
                    }
                    if changed {
                        cx.notify();
                    }
                    true
                });
                if !matches!(state, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }
}

fn main() {
    Application::new()
        .with_assets(gpui_component_assets::Assets)
        .run(|cx| {
            gpui_component::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            cx.on_window_closed(|cx| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();
            let bounds = Bounds::centered(None, size(px(1240.), px(820.)), cx);
            cx.open_window(
                WindowOptions {
                    app_id: Some("io.hwclone.Studio".into()),
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(960.), px(680.))),
                    titlebar: Some(TitlebarOptions {
                        title: Some("hwclone Studio".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                |w, cx| {
                    w.set_window_title("hwclone Studio");
                    let studio = cx.new(|cx| Studio::new(w, cx));
                    cx.new(|cx| Root::new(studio, w, cx))
                },
            )
            .expect("Open GPUI window");
            cx.activate(true);
        });
}
