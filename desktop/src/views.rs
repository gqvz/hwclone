use super::*;
use gpui_component::{Disableable, Icon, IconName as I, input::Input, switch::Switch};

const BG: u32 = 0x15181e;
const PANEL: u32 = 0x20242c;
const SOFT: u32 = 0x2c323c;
const MUTED: u32 = 0xa3aeba;
const TEXT: u32 = 0xf0f4f7;
const MINT: u32 = 0x61e6a7;
const DEEP: u32 = 0x153c31;

fn row() -> Div {
    div().flex().items_center().gap_2()
}
fn col() -> Div {
    div().flex().flex_col().gap_3()
}
fn flexible() -> Div {
    col().flex_1().min_w_0().min_h_0()
}
fn card() -> Div {
    col()
        .bg(rgb(PANEL))
        .border_1()
        .border_color(rgb(0x2b3039))
        .rounded_xl()
        .p_5()
}
fn muted(s: impl Into<SharedString>) -> Div {
    div().text_sm().text_color(rgb(MUTED)).child(s.into())
}
fn strong(s: impl Into<SharedString>) -> Div {
    div().font_weight(FontWeight::SEMIBOLD).child(s.into())
}
fn heading(s: impl Into<SharedString>) -> Div {
    strong(s).text_xl()
}
fn badge(s: impl Into<SharedString>) -> Div {
    div()
        .px_2()
        .py_1()
        .rounded_md()
        .bg(rgb(DEEP))
        .text_color(rgb(MINT))
        .text_xs()
        .child(s.into())
}
fn icon(i: I) -> Icon {
    Icon::new(i)
}
fn button(
    cx: &mut Context<Studio>,
    name: impl Into<SharedString>,
    glyph: I,
    primary: bool,
    action: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
) -> Stateful<Div> {
    let name = name.into();
    row()
        .id(name.clone())
        .flex_shrink_0()
        .h(px(36.))
        .px_3()
        .rounded_lg()
        .justify_center()
        .text_sm()
        .font_weight(FontWeight::SEMIBOLD)
        .cursor_pointer()
        .bg(rgb(if primary { MINT } else { SOFT }))
        .text_color(rgb(if primary { 0x0b2e22 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if primary { 0x8af3bf } else { 0x3c4552 })))
        .child(icon(glyph))
        .child(name)
        .on_click(cx.listener(move |a, _, w, cx| {
            if !a.busy {
                action(a, w, cx);
                cx.notify();
            }
        }))
}
fn chip(
    cx: &mut Context<Studio>,
    name: &'static str,
    active: bool,
    action: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
) -> Stateful<Div> {
    div()
        .id(name)
        .rounded_md()
        .py_1()
        .px_2()
        .text_sm()
        .cursor_pointer()
        .bg(rgb(if active { DEEP } else { SOFT }))
        .text_color(rgb(if active { MINT } else { TEXT }))
        .hover(|s| s.bg(rgb(0x39504c)))
        .child(name)
        .on_click(cx.listener(move |a, _, w, cx| {
            if !a.busy {
                action(a, w, cx);
                cx.notify();
            }
        }))
}

fn waves() -> impl IntoElement {
    canvas(
        |_, _, _| (),
        |b, _, w, _| {
            for j in 0..15 {
                let i = j as f32;
                ink::paint_line(
                    (0..180).map(|n| {
                        let t = n as f32 / 179.;
                        let y = 0.41
                            + 0.014 * i
                            + 0.22 * (t * 7.4 + i * 0.11).sin()
                            + 0.11 * (t * 13. - i * 0.12).cos();
                        b.origin + point(b.size.width * t, b.size.height * y)
                    }),
                    if j % 4 == 0 { 0x69e4ab } else { 0x388767 },
                    1.4,
                    w,
                );
            }
        },
    )
    .size_full()
}

impl Studio {
    fn sidebar(&self, cx: &mut Context<Self>) -> Div {
        let mut nav = col()
            .w(px(204.))
            .flex_shrink_0()
            .h_full()
            .bg(rgb(0x101318))
            .px_3()
            .py_6()
            .gap_1()
            .child(
                row()
                    .px_2()
                    .mb_6()
                    .child(
                        div()
                            .bg(rgb(MINT))
                            .text_color(rgb(0x123829))
                            .size_9()
                            .rounded_xl()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(icon(I::GalleryVerticalEnd)),
                    )
                    .child(
                        col()
                            .gap_0()
                            .child(strong("hwclone").text_lg())
                            .child(muted("Studio   /   v3").text_xs()),
                    ),
            )
            .child(muted("WORKSPACE").text_xs().px_3().mb_2());
        for (tab, label, glyph) in [
            (Tab::Library, "Library", I::LayoutDashboard),
            (Tab::Import, "Import Saber", I::FolderOpen),
            (Tab::Capture, "Write & draw", I::Frame),
            (Tab::Review, "Review", I::CircleCheck),
            (Tab::Render, "Generate", I::BookOpen),
        ] {
            let active = self.tab == tab;
            nav = nav.child(
                row()
                    .id(label)
                    .rounded_lg()
                    .gap_3()
                    .px_3()
                    .h_10()
                    .cursor_pointer()
                    .font_weight(FontWeight::MEDIUM)
                    .bg(rgb(if active { DEEP } else { 0x101318 }))
                    .text_color(rgb(if active { MINT } else { 0xb4bdca }))
                    .hover(|s| s.bg(rgb(0x283a38)))
                    .child(icon(glyph))
                    .child(label)
                    .on_click(cx.listener(move |a, _, _, cx| {
                        if !a.busy {
                            a.go(tab);
                            cx.notify();
                        }
                    })),
            );
        }
        let mut modes = row().gap_1().flex_wrap();
        for mode in ["neat", "normal", "rushed"] {
            modes = modes.child(chip(cx, mode, self.mode == mode, move |a, _, _| {
                a.mode = mode
            }));
        }
        nav.child(div().flex_1())
            .child(muted("WRITING MODE").text_xs().px_1())
            .child(modes.mb_4())
            .child(muted("WRITER PROFILE").text_xs().px_1())
            .child(Input::new(&self.writer))
            .child(
                row()
                    .pt_3()
                    .px_1()
                    .child(div().size_2().rounded_full().bg(rgb(MINT)))
                    .child(
                        muted(if bridge::remote().is_some() {
                            "SSH workspace"
                        } else {
                            "Local workspace"
                        })
                        .text_xs(),
                    ),
            )
    }

    fn library(&self, cx: &mut Context<Self>) -> Div {
        let approved: usize = self.library.iter().map(|i| i.approved).sum();
        let strokes: usize = self.library.iter().map(|i| i.strokes).sum();
        let mut list = col()
            .id("sessions")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .gap_2();
        for info in &self.library {
            let key = info.key.clone();
            list = list.child(
                row()
                    .id(SharedString::from(key.clone()))
                    .gap_4()
                    .bg(rgb(PANEL))
                    .px_4()
                    .py_3()
                    .rounded_xl()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(SOFT)))
                    .child(div().text_color(rgb(MINT)).child(icon(I::BookOpen)))
                    .child(
                        flexible()
                            .gap_1()
                            .child(strong(info.title.clone()).truncate())
                            .child(
                                muted(format!(
                                    "{}   /   {}   /   {} page{}   /   {} strokes",
                                    info.writer,
                                    info.device,
                                    info.pages,
                                    if info.pages == 1 { "" } else { "s" },
                                    info.strokes
                                ))
                                .truncate(),
                            ),
                    )
                    .child(muted(format!("{} verified", info.verified)))
                    .child(badge(format!("{} / {} tags", info.approved, info.tags)))
                    .child(icon(I::ChevronRight))
                    .on_click(cx.listener(move |a, _, w, cx| a.open(&key, 0, w, cx))),
            );
        }
        if self.library.is_empty() {
            list = list.child(
                card()
                    .items_center()
                    .py_8()
                    .child(icon(I::Inbox))
                    .child(strong("Your library is empty"))
                    .child(muted(
                        "Import a Saber note or record your first strokes to get started.",
                    )),
            );
        }
        flexible()
            .gap_5()
            .child(
                row()
                    .bg(rgb(0x192f2d))
                    .p_6()
                    .rounded_xl()
                    .child(
                        col()
                            .gap_3()
                            .child(row().child(badge("INK STUDIO")))
                            .child(heading("Start a recording").text_2xl())
                            .child(muted(
                                "Collect pen paths, check the labels and build your style.",
                            ))
                            .child(
                                row()
                                    .pt_2()
                                    .child(button(
                                        cx,
                                        "Import a note",
                                        I::FolderOpen,
                                        true,
                                        |a, _, _| a.go(Tab::Import),
                                    ))
                                    .child(button(cx, "Open canvas", I::Plus, false, |a, _, _| {
                                        a.go(Tab::Capture)
                                    })),
                            ),
                    )
                    .child(div().flex_1().h(px(150.)).child(waves())),
            )
            .child(
                row().gap_3().children(
                    [
                        ("Recordings", self.library.len(), I::Folder),
                        ("Pen strokes", strokes, I::Frame),
                        ("Approved tags", approved, I::CircleCheck),
                    ]
                    .into_iter()
                    .map(|(name, n, i)| {
                        card()
                            .flex_1()
                            .gap_2()
                            .p_4()
                            .child(row().text_color(rgb(MUTED)).child(icon(i)).child(name))
                            .child(heading(n.to_string()))
                    }),
                ),
            )
            .child(
                row()
                    .justify_between()
                    .child(heading("Recent recordings"))
                    .child(button(
                        cx,
                        if bridge::remote().is_some() {
                            "Local exports"
                        } else {
                            "Open data folder"
                        },
                        I::ExternalLink,
                        false,
                        |_, _, _| {
                            let path = bridge::workspace();
                            let _ = std::fs::create_dir_all(&path);
                            open_folder(path);
                        },
                    )),
            )
            .child(list)
    }

    fn guides(&self, cx: &mut Context<Self>) -> Div {
        let mut line = row().flex_wrap();
        for guide in [
            "",
            "Primitives",
            "Free body",
            "State machine",
            "Flowchart",
            "Organic",
        ] {
            line = line.child(chip(
                cx,
                if guide.is_empty() {
                    "Text / free"
                } else {
                    guide
                },
                self.guide == guide,
                move |a, w, cx| {
                    a.guide = guide.into();
                    a.example.clear();
                    if !guide.is_empty() {
                        a.run(
                            json!({"action":"guide","guide":guide}),
                            "Loading guide",
                            w,
                            cx,
                        );
                    }
                },
            ));
        }
        for category in ["Prose", "Letters", "Joins", "Math", "Symbols"] {
            line = line.child(chip(cx, category, false, move |a, w, cx| {
                a.run(
                    json!({"action":"prompt","category":category,"writer":value(&a.writer,cx),
                    "previous":value(&a.prompt,cx)}),
                    "Choosing a prompt",
                    w,
                    cx,
                );
            }));
        }
        line.child(chip(
            cx,
            "Custom paths",
            self.guide.starts_with('{'),
            |a, w, cx| {
                let guide = value(&a.prompt, cx).trim().to_string();
                if !guide.starts_with('{') {
                    a.fail(
                        "Paste a {\"paths\": …} drawing in Text / free, then choose Custom paths.",
                    );
                    return;
                }
                a.guide = guide;
                a.example.clear();
                a.run(
                    json!({"action":"guide","guide":a.guide}),
                    "Loading guide",
                    w,
                    cx,
                );
            },
        ))
    }

    fn reference(&self) -> Div {
        let frame = ink::path_extent(self.example.iter());
        div()
            .h(px(156.))
            .bg(rgb(0xf6faf6))
            .rounded_lg()
            .child(ink::drawing(
                Default::default(),
                self.example
                    .iter()
                    .map(|p| (p.clone(), 0x1c3b42, 2.))
                    .collect(),
                frame,
            ))
    }

    fn import(&self, cx: &mut Context<Self>) -> Div {
        let mut panel = card()
            .w_full()
            .max_w(px(560.))
            .items_center()
            .py_8()
            .gap_4()
            .child(
                row()
                    .size_12()
                    .justify_center()
                    .rounded_xl()
                    .bg(rgb(DEEP))
                    .text_color(rgb(MINT))
                    .child(icon(I::BookOpen)),
            );
        if self.busy {
            panel = panel
                .child(heading("Adding your note…"))
                .child(muted("Longer notes may take a few minutes."));
        } else {
            panel = panel
                .child(heading("Add a note to your library"))
                .child(button(
                    cx,
                    "Choose Saber note",
                    I::FolderOpen,
                    true,
                    |a, w, cx| a.choose(false, w, cx),
                ))
                .child(muted(".sba, .sbn2 or .sbn").text_xs());
        }
        flexible().items_center().justify_center().child(panel)
    }

    fn capture(&self, cx: &mut Context<Self>) -> Div {
        let mut devices =
            row()
                .flex_wrap()
                .child(chip(cx, "Pointer", self.pen.is_none(), |a, _, _| {
                    if a.pad.ink.is_empty() {
                        a.pad.clear();
                        a.pen = None;
                        a.device = "Pointer".into();
                    } else {
                        a.fail("Clear the canvas before switching devices.");
                    }
                }));
        for (i, (_, name)) in self.devices.iter().enumerate() {
            devices = devices.child(button(
                cx,
                name.clone(),
                I::Frame,
                self.pen.is_some() && *name == self.device,
                move |a, w, cx| a.connect(i, w, cx),
            ));
        }
        if self.devices.is_empty() {
            devices = devices.child(muted("No readable pen device"));
        }
        devices = devices
            .child(button(cx, "Scan", I::Redo, false, |a, _, _| {
                a.devices = tablet::devices()
            }))
            .child(div().flex_1())
            .child(muted(format!("{:.2} px/mm", self.ppm)))
            .child(chip(cx, "−", false, |a, _, _| {
                a.ppm = (a.ppm - 0.1).max(1.)
            }))
            .child(chip(cx, "+", false, |a, _, _| {
                a.ppm = (a.ppm + 0.1).min(20.)
            }));
        let mut body = flexible().child(devices).child(self.guides(cx));
        if self.guide.is_empty() {
            body = body.child(Input::new(&self.prompt).h(px(108.)));
        } else {
            body = body.child(self.reference());
        }
        let paper = div()
            .id("paper")
            .flex_1()
            .min_h(px(140.))
            .bg(rgb(0xfdfcf6))
            .rounded_lg()
            .overflow_hidden()
            .child(self.pad.view(self.ppm))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|a, e: &MouseDownEvent, _, cx| {
                    if a.pen.is_none() && a.device == "Pointer" && !a.busy {
                        a.pad.down = false;
                        a.pad.push(
                            e.position,
                            a.clock.elapsed().as_secs_f64() * 1000.,
                            0.5,
                            [0.; 2],
                        );
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|a, e: &MouseMoveEvent, _, cx| {
                if a.device == "Pointer"
                    && !a.busy
                    && a.pad.down
                    && e.pressed_button == Some(MouseButton::Left)
                {
                    a.pad.push(
                        e.position,
                        a.clock.elapsed().as_secs_f64() * 1000.,
                        0.5,
                        [0.; 2],
                    );
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|a, _, _, _| {
                    if a.pen.is_none() {
                        a.pad.down = false;
                    }
                }),
            );
        body.child(paper).child(row().child(muted(format!("{} strokes  •  12 mm ruling",self.pad.ink.len())))
            .child(div().flex_1()).child(button(cx,"Undo",I::Undo,false,|a,_,_|{a.pad.ink.pop();a.pad.down=false;}))
            .child(button(cx,"Clear",I::Delete,false,|a,_,_|{
                a.pad.clear();
                if a.pen.is_none(){a.device="Pointer".into();}
            }))
            .child(button(cx,"Save & review",I::Check,true,|a,w,cx|{
                if a.pad.ink.is_empty(){a.fail("Draw something first.");return;}
                a.run(json!({"action":"capture","strokes":a.pad.export(a.device!="Pointer"),"size":a.pad.size(),"device":a.device,
                    "ppm":a.ppm,"writer":value(&a.writer,cx),"guide":a.guide,"text":value(&a.prompt,cx)}),"Saving ink",w,cx);
            })))
    }

    fn review(&self, cx: &mut Context<Self>) -> Div {
        let Some(page) = &self.page else {
            return card()
                .child(heading("Choose a recording"))
                .child(muted(
                    "Open a library entry to inspect its original strokes.",
                ))
                .child(button(cx, "Browse library", I::Folder, false, |a, _, _| {
                    a.go(Tab::Library)
                }));
        };
        let mut bar = row()
            .child(strong(page.info.title.clone()).truncate())
            .child(muted(page.note.clone()))
            .child(div().flex_1())
            .child(badge(format!("{} / {}", page.index + 1, page.info.pages)));
        for (i, name, glyph) in [
            (page.index.checked_sub(1), "Previous", I::ChevronLeft),
            (
                (page.index + 1 < page.info.pages).then_some(page.index + 1),
                "Next",
                I::ChevronRight,
            ),
        ] {
            if let Some(i) = i {
                let key = page.info.key.clone();
                bar = bar.child(button(cx, name, glyph, false, move |a, w, cx| {
                    a.open(&key, i, w, cx)
                }));
            }
        }
        let colors: std::collections::HashMap<_, _> = page
            .tags
            .iter()
            .flat_map(|t| {
                t.stroke_ids
                    .iter()
                    .map(move |id| (*id, if t.approved() { 0x158466 } else { 0x365a9c }))
            })
            .collect();
        let paths = page
            .strokes
            .iter()
            .map(|s| {
                if self.ids.contains(&s.id) {
                    (s.points.clone(), 0xe35421, 2.8)
                } else {
                    (
                        s.points.clone(),
                        *colors.get(&s.id).unwrap_or(&0x60676e),
                        1.5,
                    )
                }
            })
            .collect();
        let mut left = flexible()
            .h_full()
            .child(
                div()
                    .id("review-ink")
                    .flex_1()
                    .min_h_0()
                    .bg(rgb(0xfdfcf7))
                    .rounded_lg()
                    .overflow_hidden()
                    .child(ink::drawing(
                        self.surface.clone(),
                        paths,
                        self.review_rect(),
                    ))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|a, e: &MouseDownEvent, w, cx| {
                            if !a.busy {
                                a.hit(e.position, w, cx);
                                cx.notify();
                            }
                        }),
                    ),
            )
            .child(
                row()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xff9865))
                            .child("● Selected"),
                    )
                    .child(div().text_xs().text_color(rgb(0x94b6fc)).child("● Pending"))
                    .child(div().text_xs().text_color(rgb(MINT)).child("● Approved"))
                    .child(div().flex_1())
                    .child(chip(cx, "Focus", self.zoom, |a, _, _| a.zoom = !a.zoom)),
            );
        if !page.diagram {
            left = left.child(Input::new(&self.transcript).h(px(88.))).child(
                row()
                    .flex_wrap()
                    .child(button(
                        cx,
                        "Re-align text",
                        I::Replace,
                        false,
                        |a, w, cx| a.save("align", w, cx),
                    ))
                    .child(button(
                        cx,
                        if page.verified {
                            "Unverify prose"
                        } else {
                            "Verify full prose"
                        },
                        I::Check,
                        false,
                        |a, w, cx| a.save("verify", w, cx),
                    )),
            );
        }
        let mut list = col()
            .id(SharedString::from(format!(
                "tags{}-{}",
                page.info.key, page.index
            )))
            .gap_1()
            .min_h_0()
            .flex_1()
            .overflow_y_scroll();
        for (i, t) in page.tags.iter().enumerate() {
            list = list.child(
                row()
                    .id(("tag", i))
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if self.selected == Some(i) {
                        0x39434f
                    } else {
                        PANEL
                    }))
                    .hover(|s| s.bg(rgb(SOFT)))
                    .child(div().size_2().rounded_full().bg(rgb(if t.approved() {
                        MINT
                    } else {
                        0x94b6fc
                    })))
                    .child(
                        strong(
                            if let Some(old) = t.attrs.get("ocr_identity").filter(|_| !t.approved())
                            {
                                format!("{old} → {}", t.identity)
                            } else {
                                t.identity.clone()
                            },
                        )
                        .flex_1()
                        .truncate(),
                    )
                    .child(muted(format!(
                        "{}{} · {}",
                        if t.approved() && t.attrs.contains_key("auto_verifier") {
                            "Auto · "
                        } else {
                            ""
                        },
                        t.attrs.get("position").unwrap_or(&t.unit_type),
                        t.stroke_ids.len()
                    )))
                    .on_click(cx.listener(move |a, _, w, cx| {
                        if !a.busy {
                            a.select(Some(i), w, cx);
                            cx.notify();
                        }
                    })),
            );
        }
        let mut kinds = row().gap_1().flex_wrap();
        for k in [
            "word",
            "symbol",
            "char",
            "line",
            "curve",
            "label",
            "component",
        ] {
            kinds = kinds.child(chip(cx, k, k == self.kind, move |a, _, _| {
                a.kind = k.into()
            }));
        }
        let right = card()
            .p_3()
            .w(px(286.))
            .h_full()
            .gap_2()
            .child(
                row()
                    .justify_between()
                    .child(strong(format!("{} tags", page.tags.len())))
                    .child(button(cx, "New", I::Plus, false, |a, w, cx| {
                        a.select(None, w, cx)
                    })),
            )
            .child(list)
            .child(muted(format!(
                "Selected: {} • tap ink to edit",
                self.ids.len()
            )))
            .child(Input::new(&self.identity))
            .child(kinds)
            .child(
                row()
                    .child(button(cx, "Approve", I::Check, true, |a, w, cx| {
                        a.save("tag", w, cx)
                    }))
                    .child(button(cx, "Untag", I::Delete, false, |a, w, cx| {
                        a.save("remove", w, cx)
                    })),
            )
            .child(button(
                cx,
                "Approve page tags",
                I::CircleCheck,
                false,
                |a, w, cx| a.save("approve", w, cx),
            ));
        flexible().child(bar).child(
            row()
                .items_start()
                .flex_1()
                .min_h_0()
                .gap_4()
                .child(left)
                .child(right),
        )
    }

    fn generate(&self, cx: &mut Context<Self>) -> Div {
        let fill_percent = self.centre_fill.read(cx).value().start();
        let messiness = row().flex_wrap().child(muted("Messiness")).children(
            [
                [
                    "Corrections · Off",
                    "Corrections · Light",
                    "Corrections · Medium",
                    "Corrections · Heavy",
                ],
                [
                    "Drift · Off",
                    "Drift · Light",
                    "Drift · Medium",
                    "Drift · Heavy",
                ],
                [
                    "Speed · Off",
                    "Speed · Light",
                    "Speed · Medium",
                    "Speed · Heavy",
                ],
                ["Ink · Off", "Ink · Light", "Ink · Medium", "Ink · Heavy"],
            ]
            .into_iter()
            .enumerate()
            .map(|(i, labels)| {
                let level = self.messiness[i];
                chip(cx, labels[level], level != 0, move |a, _, _| {
                    a.messiness[i] = (level + 1) % labels.len();
                    if i == 3 && a.messiness[i] != 0 {
                        a.ballpoint = true;
                    }
                })
            }),
        );
        let finish = row()
            .flex_wrap()
            .gap_4()
            .child(muted("Page effects"))
            .child(
                Switch::new("ballpoint")
                    .label("Ballpoint pen")
                    .tooltip("Vary the ink with pressure, pen angle and lift-off.")
                    .checked(self.ballpoint)
                    .disabled(self.busy)
                    .on_click(cx.listener(|a, enabled, _, cx| {
                        a.ballpoint = *enabled;
                        if !a.ballpoint {
                            a.messiness[3] = 0;
                        }
                        cx.notify();
                    })),
            )
            .when(self.ballpoint, |r| {
                r.child(
                    row()
                        .child(muted(format!("Centre fill {fill_percent:.0}%")))
                        .child(
                            div().w(px(110.)).child(
                                gpui_component::slider::Slider::new(&self.centre_fill)
                                    .disabled(self.busy),
                            ),
                        ),
                )
            })
            .child(
                Switch::new("scanned-copy")
                    .label("Scanned copy")
                    .tooltip("Simulate photographed paper in the PDF and preview. SVG stays clean.")
                    .checked(self.scanned_copy)
                    .disabled(self.busy)
                    .on_click(cx.listener(|a, enabled, _, cx| {
                        a.scanned_copy = *enabled;
                        cx.notify();
                    })),
            )
            .when(self.scanned_copy, |r| {
                r.child(muted("Image PDF · clean SVG"))
            });
        let mut body=flexible().child(card().p_4()
            .child(muted("Use approved ink. Mixed words use the built-in font for missing letters."))
            .child(Input::new(&self.document).h(px(138.)))
            .child(row().flex_wrap().child(muted("Lettering")).children(
                [("Letters","letters"),("Groups","clusters"),("Context","context"),("Spacing","rhythm"),("Neural line","neural")].map(|(label,profile)|
                    chip(cx,label,self.lettering==profile,move |a,_,_|a.lettering=profile)
                )
            ))
            .when(self.lettering=="neural",|r|r.child(muted("Experimental • trains on verified prose and refines complete lines.")))
            .child(row().flex_wrap().child(muted("Insert drawing")).children(
                ["Primitives","Free body","State machine","Flowchart","Organic","SVG"].map(|name|
                    chip(cx,name,false,move |a,w,cx|{
                        let doc=value(&a.document,cx);
                        let block = if name == "SVG" {
                            "svg\n<svg viewBox=\"0 0 120 60\">\n  <path d=\"M5 50 Q60 -35 115 50\"/>\n</svg>".to_owned()
                        } else {
                            format!("drawing\n{name}")
                        };
                        fill(&a.document,format!("{doc}\n\n```{block}\n```\n"),w,cx);
                    })
                )
            ))
            .child(messiness)
            .child(finish)
            .child(row().flex_wrap()
                .child(button(cx,"Build & render",I::ArrowRight,true,|a,w,cx|{
                    a.run(json!({
                        "action":"render","writer":value(&a.writer,cx),"text":value(&a.document,cx),
                        "lettering":a.lettering,"ballpoint":a.ballpoint,"scanned_copy":a.scanned_copy,
                        "centre_fill":a.centre_fill.read(cx).value().start() / 100.,
                        "messiness":{"corrections":a.messiness[0],"drift":a.messiness[1],
                                     "speed":a.messiness[2],"ink":a.messiness[3]}
                    }),"Building bank and rendering",w,cx);
                }))
                .child(button(cx,"Compare photo",I::Eye,false,|a,w,cx|a.choose(true,w,cx)))
                .when(self.photo.is_some(),|r|r.child(chip(cx,"Remove photo",false,|a,_,_|a.photo=None)))
                .when(self.output.is_some(),|r|r.child(button(cx,"Open files",I::FolderOpen,false,|a,_,_|open_folder(a.output.clone().unwrap()))))));
        let mut compare = row().gap_4().flex_1().min_h_0();
        for (title, source) in [
            (
                "Generated • first page",
                self.output.as_ref().map(|o| o.join("preview.png")),
            ),
            ("Paper reference • visual only", self.photo.clone()),
        ] {
            let mut panel = card().h_full().flex_1().child(strong(title));
            if let Some(path) = source {
                panel = panel.child(
                    img(path)
                        .object_fit(ObjectFit::Contain)
                        .w_full()
                        .flex_1()
                        .min_h_0(),
                );
            } else {
                panel = panel.child(muted(if title.starts_with("Paper") {
                    "Choose a local photo to view it beside the result. It never enters training."
                } else {
                    "Your preview will appear here."
                }));
            }
            compare = compare.child(panel);
        }
        body = body.child(compare);
        body
    }
}

fn open_folder(path: PathBuf) {
    let _ = std::process::Command::new("xdg-open").arg(path).spawn();
}

impl Render for Studio {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (title, view) = match self.tab {
            Tab::Library => ("Library", self.library(cx)),
            Tab::Import => ("Import Saber", self.import(cx)),
            Tab::Capture => ("Write & draw", self.capture(cx)),
            Tab::Review => ("Review ink", self.review(cx)),
            Tab::Render => ("Generate", self.generate(cx)),
        };
        let mut content = flexible().h_full().p_6().gap_4().child(
            row()
                .justify_between()
                .child(heading(title).text_2xl())
                .child(
                    muted(
                        bridge::remote()
                            .map(|s| format!("SSH  /  {s}"))
                            .unwrap_or_else(|| "hwclone   /   03".into()),
                    )
                    .text_xs(),
                ),
        );
        if !self.message.is_empty() && !(self.tab == Tab::Import && self.busy) {
            content = content.child(
                row()
                    .bg(rgb(if self.error { 0x482b31 } else { DEEP }))
                    .px_3()
                    .py_2()
                    .rounded_lg()
                    .text_sm()
                    .child(icon(if self.error {
                        I::TriangleAlert
                    } else if self.busy {
                        I::LoaderCircle
                    } else {
                        I::Info
                    }))
                    .child(self.message.clone()),
            );
        }
        row()
            .size_full()
            .gap_0()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .text_base()
            .child(self.sidebar(cx))
            .child(content.child(view))
    }
}
