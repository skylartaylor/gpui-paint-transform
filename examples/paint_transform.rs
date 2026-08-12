//! Eyeball harness for the CPU-baked `PaintTransform`.
//!
//! The left column paints its content through `Window::with_paint_transform` at an animated
//! scale. The right column builds the *same* content with every dimension pre-multiplied by
//! that scale, so it is laid out and rasterized natively at the final size. Any difference
//! between the two columns is a fidelity cost of baking the transform rather than laying
//! out at the target size.
//!
//! Keys:
//!   space  toggle the transform between animating and pinned at identity (scale 1.0)
//!   s      toggle stress mode: ten panels inside a nested transform, ~10x primitives
//!   r      toggle the reference column
//!   1-9    pin the scale to 0.1 * n (9 = 0.9); 0 pins it to 1.0
//!   [ / ]  nudge the pinned scale by -/+ 0.01
//!   q w e  pin the scale to 1.25 / 1.50 / 2.00, where the transform grows past its
//!          layout box and the ancestor `overflow_hidden` must clip it
//!   t      translate-only: scale exactly 1.0 with a whole-pixel offset. The geometry is
//!          identical to identity, but the non-identity baking path runs, so the A/B
//!          against `0` isolates the cost of baking from every other difference.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use gpui::{
    App, Application, AssetSource, Bounds, BoxShadow, Context, Element, ElementId, FocusHandle,
    Focusable, GlobalElementId, Hsla, InspectorElementId, IntoElement, KeyDownEvent, LayoutId,
    PaintTransform, PathBuilder, Pixels, SharedString, Window, WindowBounds, WindowOptions, black,
    canvas, div, hsla, img, linear_color_stop, linear_gradient, point, prelude::*, px, size, svg,
    white,
};

// ---------------------------------------------------------------------------------------
// The element that applies the transform.
// ---------------------------------------------------------------------------------------

/// Paints its child through a [`PaintTransform`] anchored at the child's own top-left
/// corner, so that a scale shrinks the child toward its origin rather than toward the
/// window's.
///
/// The child is laid out at its natural, untransformed size: this is a paint-time
/// transform, and layout never sees it.
struct Transformed {
    scale: f32,
    translation: gpui::Point<Pixels>,
    child: gpui::AnyElement,
}

fn transformed(
    scale: f32,
    translation: gpui::Point<Pixels>,
    child: impl IntoElement,
) -> Transformed {
    Transformed {
        scale,
        translation,
        child: child.into_any_element(),
    }
}

impl Transformed {
    fn transform(&self, bounds: Bounds<Pixels>) -> PaintTransform {
        PaintTransform::scale_about(self.scale, bounds.origin)
            .compose(PaintTransform::translate(self.translation))
    }
}

impl IntoElement for Transformed {
    type Element = Self;
    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for Transformed {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        // Pushed during prepaint as well as paint so that a cached view nested inside the
        // transform sees it in its cache key.
        let transform = self.transform(bounds);
        window.with_paint_transform(transform, |window| self.child.prepaint(window, cx));
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        let transform = self.transform(bounds);
        window.with_paint_transform(transform, |window| self.child.paint(window, cx));
    }
}

// ---------------------------------------------------------------------------------------
// The content under test.
// ---------------------------------------------------------------------------------------

const BODY_LINES: usize = 220;

/// Stress mode paints ten copies of the panel inside a *second*, nested `PaintTransform`
/// that shrinks the grid back down to the same on-screen box. That raises the transformed
/// primitive count by ~10x with every primitive still visible (and therefore still
/// inserted into the scene), and exercises nested transform composition at the same time.
const STRESS_COLUMNS: usize = 5;
const STRESS_ROWS: usize = 2;
const STRESS_GAP: f32 = 20.;
const PANEL_WIDTH: f32 = 600.;
const PANEL_HEIGHT: f32 = 660.;

fn ink() -> Hsla {
    hsla(0.62, 0.30, 0.16, 1.0)
}
fn muted() -> Hsla {
    hsla(0.62, 0.18, 0.42, 1.0)
}
fn accent() -> Hsla {
    hsla(0.58, 0.72, 0.48, 1.0)
}

fn body_text(index: usize) -> SharedString {
    // Real prose, with ascenders, descenders, punctuation and digits, so that glyph
    // resampling is visible rather than hidden by uniform letterforms.
    const SAMPLE: [&str; 8] = [
        "The signed distance field never leaves device-pixel space, so the 0.5px threshold",
        "stays a real half pixel and antialiasing is unchanged by the baked transform.",
        "Quads, shadows and underlines are axis-aligned rects plus scalar radii; a uniform",
        "scale maps each of those exactly, which is why the shaders need no modification.",
        "Glyphs are sprites: they rasterize at the untransformed size and resample, so at",
        "scale 0.873 the stems soften slightly while the panel geometry stays crisp.",
        "Clips are re-expressed in subtree space on the way in and mapped back out at",
        "insert time, giving transform(inner) intersected with the ancestor clip exactly.",
    ];
    format!("{:>4}  {}", index + 1, SAMPLE[index % SAMPLE.len()]).into()
}

/// Builds the panel with every dimension multiplied by `k`.
///
/// The transformed column passes `k = 1.0` and lets the paint transform do the scaling;
/// the reference column passes `k = scale` and is laid out natively at the final size.
fn panel(k: f32, line_count: usize, label: impl Into<SharedString>) -> impl IntoElement {
    let p = |v: f32| px(v * k);

    div()
        .w(p(PANEL_WIDTH))
        .h(p(PANEL_HEIGHT))
        .bg(white())
        .rounded(p(20.))
        .border(p(2.))
        .border_color(hsla(0.62, 0.30, 0.80, 1.0))
        .shadow(vec![BoxShadow {
            color: hsla(0.62, 0.40, 0.30, 0.34),
            offset: point(p(0.), p(14.)),
            blur_radius: p(30.),
            spread_radius: p(1.),
        }])
        .p(p(18.))
        .flex()
        .flex_col()
        .gap(p(12.))
        .text_color(ink())
        // Header: SVG + title + a dashed-border chip.
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(p(10.))
                .child(
                    svg()
                        .path("svg/dragon.svg")
                        .w(p(34.))
                        .h(p(34.))
                        .text_color(accent()),
                )
                .child(
                    div()
                        .flex_1()
                        .text_size(p(20.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .child(label.into()),
                )
                .child(
                    div()
                        .px(p(9.))
                        .py(p(4.))
                        .rounded(p(7.))
                        .border_dashed()
                        .border(p(2.))
                        .border_color(accent())
                        .text_size(p(12.))
                        .text_color(accent())
                        .child("dashed"),
                ),
        )
        // Nested clip INSIDE the transform: an oversized gradient child clipped by a
        // rounded, overflow-hidden box.
        .child(
            div()
                .w_full()
                .h(p(96.))
                .rounded(p(12.))
                .border(p(1.))
                .border_color(hsla(0.62, 0.25, 0.78, 1.0))
                .overflow_hidden()
                .child(
                    div()
                        .w(p(1400.))
                        .h(p(300.))
                        .bg(linear_gradient(
                            0.35,
                            linear_color_stop(accent(), 0.0),
                            linear_color_stop(hsla(0.88, 0.66, 0.62, 1.0), 1.0),
                        ))
                        .p(p(10.))
                        .text_size(p(13.))
                        .text_color(white())
                        .child(
                            "overflow_hidden inside the transform clips this oversized gradient",
                        ),
                ),
        )
        // A second, deeper nesting: clip within a clip, offset so both edges are visible.
        .child(
            div()
                .w_full()
                .h(p(52.))
                .overflow_hidden()
                .rounded(p(10.))
                .bg(hsla(0.62, 0.30, 0.95, 1.0))
                .child(
                    div()
                        .ml(p(24.))
                        .w(p(400.))
                        .h(p(120.))
                        .overflow_hidden()
                        .border(p(1.))
                        .border_color(hsla(0.02, 0.70, 0.55, 1.0))
                        .child(
                            div()
                                .w(p(900.))
                                .h(p(40.))
                                .text_size(p(12.))
                                .text_color(hsla(0.02, 0.70, 0.45, 1.0))
                                .child("nested clip inside a clip inside the transform"),
                        ),
                ),
        )
        // The remaining primitive kinds: a tessellated path (with a curve, so the
        // quadratic-curve SDF is exercised), an underline, a strikethrough, and a raster
        // image. Paths are the only primitive that is not an axis-aligned rect.
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(p(10.))
                .h(p(64.))
                .child(
                    canvas(move |_, _, _| {}, {
                        // `k` is copied in so the closure does not borrow the enclosing frame.
                        move |bounds: Bounds<Pixels>, _, window: &mut Window, _: &mut App| {
                            let q = |v: f32| px(v * k);
                            let o = bounds.origin;
                            let mut builder = PathBuilder::fill();
                            builder.move_to(o + point(q(2.), q(56.)));
                            builder.curve_to(o + point(q(60.), q(52.)), o + point(q(26.), q(0.)));
                            builder.curve_to(o + point(q(118.), q(56.)), o + point(q(96.), q(0.)));
                            builder.line_to(o + point(q(118.), q(60.)));
                            builder.line_to(o + point(q(2.), q(60.)));
                            builder.close();
                            if let Ok(path) = builder.build() {
                                window.paint_path(path, accent());
                            }
                        }
                    })
                    .w(p(120.))
                    .h(p(62.)),
                )
                .child(img("image/app-icon.png").w(p(48.)).h(p(48.)))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(p(3.))
                        .text_size(p(13.))
                        .child(div().underline().child("underlined text primitive"))
                        .child(div().line_through().child("strikethrough primitive")),
                ),
        )
        // Volume: a few hundred lines of real text, clipped by the panel.
        .child(
            div()
                .flex_1()
                .w_full()
                .overflow_hidden()
                .flex()
                .flex_col()
                .text_size(p(11.))
                .line_height(p(14.))
                .text_color(muted())
                .children((0..line_count).map(body_text)),
        )
}

// ---------------------------------------------------------------------------------------
// The harness view.
// ---------------------------------------------------------------------------------------

struct Harness {
    focus: FocusHandle,
    animating: bool,
    pinned_scale: f32,
    stress: bool,
    show_reference: bool,
    translate_only: bool,
    started: Instant,
    last_render: Option<Instant>,
    periods: Vec<Duration>,
    draw_times: Vec<Duration>,
    reported: bool,
}

impl Harness {
    fn new(cx: &mut Context<Self>) -> Self {
        Self {
            focus: cx.focus_handle(),
            animating: true,
            pinned_scale: 1.0,
            stress: false,
            show_reference: true,
            translate_only: false,
            started: Instant::now(),
            last_render: None,
            periods: Vec::new(),
            draw_times: Vec::new(),
            reported: false,
        }
    }

    /// The translation applied to the transformed column. Non-zero only in translate-only
    /// mode, where it is a whole number of logical pixels so that the baked geometry is the
    /// identity geometry shifted, and nothing else differs.
    fn translation(&self) -> gpui::Point<Pixels> {
        if self.translate_only {
            point(px(12.), px(12.))
        } else {
            point(px(0.), px(0.))
        }
    }

    fn scale(&self) -> f32 {
        if !self.animating {
            return self.pinned_scale;
        }
        // Sweep 0.85 .. 1.0 and back, once every four seconds.
        let t = self.started.elapsed().as_secs_f32() / 4.0;
        let phase = (t * std::f32::consts::TAU).cos() * 0.5 + 0.5;
        0.85 + phase * 0.15
    }

    fn on_key(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        match event.keystroke.key.as_str() {
            "space" => {
                if self.animating {
                    self.pinned_scale = self.scale();
                    self.animating = false;
                } else if self.pinned_scale == 1.0 {
                    self.animating = true;
                } else {
                    self.pinned_scale = 1.0;
                }
            }
            "s" => self.stress = !self.stress,
            // Scales above 1.0, where the ancestor clip actually has to bite.
            magnify @ ("q" | "w" | "e") => {
                self.animating = false;
                self.translate_only = false;
                self.pinned_scale = match magnify {
                    "q" => 1.25,
                    "w" => 1.5,
                    _ => 2.0,
                };
            }
            "t" => {
                self.translate_only = !self.translate_only;
                self.animating = false;
                self.pinned_scale = 1.0;
            }
            "r" => self.show_reference = !self.show_reference,
            "0" => {
                self.animating = false;
                self.translate_only = false;
                self.pinned_scale = 1.0;
            }
            digit @ ("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9") => {
                self.animating = false;
                self.pinned_scale = digit.parse::<f32>().unwrap() / 10.0;
            }
            "[" => {
                self.animating = false;
                self.pinned_scale = (self.pinned_scale - 0.01).max(0.05);
            }
            "]" => {
                self.animating = false;
                self.pinned_scale = (self.pinned_scale + 0.01).min(4.0);
            }
            _ => return,
        }
        self.periods.clear();
        self.draw_times.clear();
        self.reported = false;
        cx.notify();
    }

    fn hud(&mut self, window: &mut Window, scale: f32, stress: bool) -> gpui::AnyElement {
        let now = Instant::now();
        if let Some(last) = self.last_render.replace(now) {
            self.periods.push(now - last);
            if self.periods.len() > 120 {
                self.periods.remove(0);
            }
        }
        self.draw_times.push(window.last_draw_duration());
        if self.draw_times.len() > 120 {
            self.draw_times.remove(0);
        }

        let mean = |v: &Vec<Duration>| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.iter().map(|d| d.as_secs_f64()).sum::<f64>() / v.len() as f64 * 1000.0
        };
        let worst = |v: &Vec<Duration>| -> f64 {
            v.iter().map(|d| d.as_secs_f64()).fold(0.0, f64::max) * 1000.0
        };

        let period_ms = mean(&self.periods);
        let fps = if period_ms > 0.0 {
            1000.0 / period_ms
        } else {
            0.0
        };

        // Report each full sample window on stdout so the numbers can be read exactly
        // rather than off a screenshot.
        if self.draw_times.len() == 120 && !self.reported {
            self.reported = true;
            let mut sorted = self.draw_times.clone();
            sorted.sort();
            let p50 = sorted[sorted.len() / 2].as_secs_f64() * 1000.0;
            let p95 = sorted[sorted.len() * 95 / 100].as_secs_f64() * 1000.0;
            println!(
                "MEASURE mode={:<9} scale={:.4} stress={:<3} reference={:<3} panels={:<3} \
                 primitives={:<6} draw_mean={:.3}ms draw_p50={:.3}ms draw_p95={:.3}ms \
                 draw_max={:.3}ms frame_mean={:.3}ms fps={:.1}",
                if self.animating {
                    "animating"
                } else if self.translate_only {
                    "translate"
                } else {
                    "pinned"
                },
                scale,
                if stress { "on" } else { "off" },
                if self.show_reference && !stress {
                    "on"
                } else {
                    "off"
                },
                if stress {
                    STRESS_COLUMNS * STRESS_ROWS
                } else {
                    1
                },
                window.last_frame_primitive_count(),
                mean(&self.draw_times),
                p50,
                p95,
                worst(&self.draw_times),
                period_ms,
                fps,
            );
        }

        let stat = |label: &str, value: String| {
            div()
                .flex()
                .flex_col()
                .gap(px(1.))
                .child(
                    div()
                        .text_size(px(9.))
                        .text_color(hsla(0.0, 0.0, 1.0, 0.55))
                        .child(SharedString::from(label.to_string())),
                )
                .child(
                    div()
                        .text_size(px(15.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .child(SharedString::from(value)),
                )
        };

        div()
            .w_full()
            .px(px(16.))
            .py(px(9.))
            .bg(hsla(0.62, 0.45, 0.14, 1.0))
            .text_color(white())
            .flex()
            .flex_row()
            .items_center()
            .gap(px(26.))
            .child(stat("SCALE", format!("{scale:.4}")))
            .child(stat(
                "MODE",
                if self.animating {
                    "animating".into()
                } else if self.translate_only {
                    "translate".into()
                } else if scale == 1.0 {
                    "identity".into()
                } else {
                    "pinned".to_string()
                },
            ))
            .child(stat("DRAW ms (mean)", format!("{:.2}", mean(&self.draw_times))))
            .child(stat("DRAW ms (max)", format!("{:.2}", worst(&self.draw_times))))
            .child(stat("FRAME ms", format!("{period_ms:.2}")))
            .child(stat("FPS", format!("{fps:.0}")))
            .child(stat("PRIMITIVES", format!("{}", window.last_frame_primitive_count())))
            .child(stat("PANELS", format!("{}", if stress { STRESS_COLUMNS * STRESS_ROWS } else { 1 })))
            .child(stat("STRESS", if stress { "10x nested".into() } else { "off".to_string() }))
            .child(
                div()
                    .flex_1()
                    .text_size(px(10.))
                    .text_color(hsla(0.0, 0.0, 1.0, 0.6))
                    .child("space animate  t translate-only  s stress  r reference  0-9 scale  [ ] nudge"),
            )
            .into_any_element()
    }
}

impl Focusable for Harness {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for Harness {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        window.request_animation_frame();

        let scale = self.scale();
        let stress = self.stress;
        let translation = self.translation();
        let show_reference = self.show_reference;
        let hud = self.hud(window, scale, stress);

        // In stress mode the transformed subtree is a grid of ten panels, shrunk back to
        // the same on-screen size by a nested transform.
        let grid_width =
            STRESS_COLUMNS as f32 * PANEL_WIDTH + (STRESS_COLUMNS - 1) as f32 * STRESS_GAP;
        let inner_scale = PANEL_WIDTH / grid_width;
        let subject = if stress {
            transformed(
                inner_scale,
                point(px(0.), px(0.)),
                div()
                    .flex()
                    .flex_col()
                    .gap(px(STRESS_GAP))
                    .children((0..STRESS_ROWS).map(|row| {
                        div().flex().flex_row().gap(px(STRESS_GAP)).children(
                            (0..STRESS_COLUMNS).map(move |col| {
                                panel(
                                    1.0,
                                    BODY_LINES,
                                    format!("panel {}", row * STRESS_COLUMNS + col + 1),
                                )
                            }),
                        )
                    })),
            )
            .into_any_element()
        } else {
            panel(1.0, BODY_LINES, "baked transform").into_any_element()
        };

        div()
            .key_context("PaintTransform")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .size_full()
            .flex()
            .flex_col()
            .bg(hsla(0.62, 0.22, 0.90, 1.0))
            .text_color(black())
            .child(hud)
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_row()
                    .items_start()
                    .gap(px(24.))
                    .p(px(20.))
                    .child(
                        // The transform nested INSIDE an overflow_hidden ancestor: the clip
                        // below is in screen space and must survive the transform.
                        div()
                            .w(px(PANEL_WIDTH))
                            .h(px(PANEL_HEIGHT + 20.))
                            .overflow_hidden()
                            .child(transformed(scale, translation, subject)),
                    )
                    .when(show_reference && !stress, |this| {
                        this.child(panel(scale, BODY_LINES, "native reference"))
                    }),
            )
    }
}

// ---------------------------------------------------------------------------------------

struct Assets {
    base: PathBuf,
}

impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<std::borrow::Cow<'static, [u8]>>> {
        fs::read(self.base.join(path))
            .map(|data| Some(std::borrow::Cow::Owned(data)))
            .map_err(|err| err.into())
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        fs::read_dir(self.base.join(path))
            .map(|entries| {
                entries
                    .filter_map(|entry| {
                        entry
                            .ok()
                            .and_then(|entry| entry.file_name().into_string().ok())
                            .map(SharedString::from)
                    })
                    .collect()
            })
            .map_err(|err| err.into())
    }
}

fn main() {
    Application::new()
        .with_assets(Assets {
            base: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples"),
        })
        .run(|cx: &mut App| {
            let window_bounds = Bounds::centered(None, size(px(1320.), px(820.)), cx);
            let window = cx
                .open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(window_bounds)),
                        focus: true,
                        ..Default::default()
                    },
                    |_, cx| cx.new(Harness::new),
                )
                .unwrap();

            window
                .update(cx, |view, window, cx| {
                    window.focus(&view.focus_handle(cx));
                })
                .unwrap();

            cx.activate(true);
        });
}
