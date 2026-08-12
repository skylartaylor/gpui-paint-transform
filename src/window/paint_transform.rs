use crate::{
    Bounds, ContentMask, IsZero, Pixels, Point, ScaledPixels, TransformationMatrix, Window, point,
};

/// A uniform scale and a translation applied to everything painted inside
/// [`Window::with_paint_transform`].
///
/// Unlike [`TransformationMatrix`], which is handed to the GPU and applied in the vertex
/// stage, a `PaintTransform` is baked into primitive geometry on the CPU at paint time.
/// This works because every gpui primitive's geometry is an axis-aligned rect plus scalar
/// radii, widths and blur values, and every fragment shader derives its signed distance
/// field from those fields in device-pixel space. A uniform scale plus a translation maps
/// an axis-aligned rect to an axis-aligned rect exactly, and maps a radius or a thickness
/// to a scaled one exactly, so the unmodified shaders produce the correct result --
/// including correct antialiasing, because the SDF never leaves device-pixel space and the
/// shaders' 0.5px threshold stays a real half pixel.
///
/// Rotation and non-uniform scale are deliberately not representable: either would turn an
/// axis-aligned rect into a shape the primitives cannot describe.
///
/// Sprite-backed content (text, emoji, SVG, images) is rasterized at the *untransformed*
/// size and resampled bilinearly by the transform, so it is slightly soft while the
/// transform is not the identity. This is intentional: keying the rasterizer on the
/// transformed size would re-rasterize every glyph on every frame of an animation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaintTransform {
    /// The uniform scale factor. Must be finite and non-negative; a scale of zero collapses
    /// the subtree to nothing.
    pub scale: f32,
    /// The translation, in logical pixels, applied after the scale.
    pub translation: Point<Pixels>,
}

impl Default for PaintTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl PaintTransform {
    /// The transform that changes nothing.
    pub fn identity() -> Self {
        Self {
            scale: 1.0,
            translation: Point::default(),
        }
    }

    /// A uniform scale about the window's origin.
    pub fn scale(scale: f32) -> Self {
        Self {
            scale,
            translation: Point::default(),
        }
    }

    /// A translation, in logical pixels.
    pub fn translate(translation: Point<Pixels>) -> Self {
        Self {
            scale: 1.0,
            translation,
        }
    }

    /// A uniform scale about the given fixed point, which maps to itself.
    pub fn scale_about(scale: f32, origin: Point<Pixels>) -> Self {
        Self {
            scale,
            translation: origin - origin * scale,
        }
    }

    /// Whether this transform leaves geometry untouched.
    pub fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.translation.is_zero()
    }

    /// The transform that applies `inner` first and then `self`.
    pub fn compose(self, inner: Self) -> Self {
        Self {
            scale: self.scale * inner.scale,
            translation: inner.translation * self.scale + self.translation,
        }
    }

    /// Maps a point out of this transform's coordinate space and into its parent's.
    pub fn map_point(&self, point: Point<Pixels>) -> Point<Pixels> {
        point * self.scale + self.translation
    }

    /// Maps a point out of this transform's parent's coordinate space and into its own.
    ///
    /// Returns the origin for a zero scale, which has no inverse.
    pub fn invert_point(&self, point: Point<Pixels>) -> Point<Pixels> {
        if self.scale == 0.0 {
            return Point::default();
        }
        (point - self.translation) * self.scale.recip()
    }

    /// Maps a rect out of this transform's coordinate space and into its parent's.
    pub fn map_bounds(&self, mut bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        bounds *= self.scale;
        bounds + self.translation
    }

    /// Maps a rect out of this transform's parent's coordinate space and into its own.
    /// This is exact, and rect-preserving, so no approximation enters the clip stack.
    ///
    /// Returns an empty rect for a zero scale, which has no inverse: nothing painted under
    /// it has a pre-image, and an empty clip discards the whole subtree.
    pub fn invert_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        if self.scale == 0.0 {
            return Bounds::default();
        }
        let mut bounds = bounds - self.translation;
        bounds *= self.scale.recip();
        bounds
    }

    /// This transform's translation, in device pixels.
    #[inline]
    pub(crate) fn device_translation(&self, scale_factor: f32) -> Point<ScaledPixels> {
        point(
            ScaledPixels(self.translation.x.0 * scale_factor),
            ScaledPixels(self.translation.y.0 * scale_factor),
        )
    }

    /// Maps a rect that is already in device-pixel space.
    ///
    /// Prefer folding [`Self::scale`] into the scale factor where the geometry starts out
    /// in logical pixels; this exists for the sprite paths, whose device-space geometry is
    /// only known after an atlas lookup that must not see the transform.
    #[inline]
    pub(crate) fn map_device_bounds(
        &self,
        mut bounds: Bounds<ScaledPixels>,
        scale_factor: f32,
    ) -> Bounds<ScaledPixels> {
        bounds *= self.scale;
        bounds + self.device_translation(scale_factor)
    }

    /// This transform as a device-space matrix, for the primitives that already accept one.
    #[inline]
    pub(crate) fn to_device_matrix(&self, scale_factor: f32) -> TransformationMatrix {
        let translation = self.device_translation(scale_factor);
        TransformationMatrix {
            rotation_scale: [[self.scale, 0.0], [0.0, self.scale]],
            translation: [translation.x.0, translation.y.0],
        }
    }
}

#[inline]
#[track_caller]
fn debug_assert_transform(transform: &PaintTransform) {
    debug_assert!(
        transform.scale.is_finite() && transform.scale >= 0.0,
        "a paint transform's scale must be finite and non-negative, got {}",
        transform.scale
    );
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units into device pixels and then translate it,
    /// baking in a [`PaintTransform`] whose scale has already been folded into `factor`.
    #[inline]
    pub(crate) fn scale_and_translate(
        &self,
        factor: f32,
        offset: Point<ScaledPixels>,
    ) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor) + offset,
        }
    }
}

impl Window {
    /// Invoke the given function with the given [`PaintTransform`] composed onto the current
    /// one, scaling and translating everything painted inside it.
    ///
    /// The transform is baked into primitive geometry rather than applied by the GPU, so it
    /// costs one multiply and one add per primitive and needs no shader support. See
    /// [`PaintTransform`] for why that is exact.
    ///
    /// This is a paint-phase call, and wrapping paint alone is the intended way to use it.
    /// Layout, hit testing and everything else recorded during prepaint stay exactly as they
    /// were, which is what makes an element under an animating transform hit-testable at its
    /// final bounds from the first frame: you click the pane, not the gap it left.
    ///
    /// # View caching
    ///
    /// A `.cached()` view decides during *prepaint* whether to replay the primitives it
    /// painted last frame, and those primitives have the transform of that frame baked into
    /// their geometry. Prepaint cannot see a transform that is only pushed during paint, so
    /// a cached view anywhere inside one **does not use its cache at all**: [`crate::AnyView`]
    /// records the transform its primitives were baked under and refuses to replay them
    /// unless prepaint expected that same transform. Correct pixels, no cache.
    ///
    /// To keep the cache, tell prepaint what paint is going to do by wrapping the same
    /// subtree in [`Window::with_expected_paint_transform`]. That costs nothing in hit
    /// testing -- prepaint still leaves the clip stack alone -- and buys back caching for as
    /// long as the transform holds still.
    ///
    /// # Clipping
    ///
    /// During paint, the current clip is re-expressed in the *subtree's* coordinate space on
    /// the way in, so that everything on the content mask stack is in the same space as the
    /// geometry it will clip. Each paint method then applies the transform to the mask along
    /// with the geometry, which yields `transform(inner_clip)` intersected with the ancestor
    /// clip -- what the screen-space renderer needs. Both halves of that are exact for a
    /// scale plus a translation.
    ///
    /// # What this does not do
    ///
    /// * Hit testing is unaffected. Hitboxes are recorded during prepaint, in logical
    ///   pixels, and this is a paint-phase transform, so the interactive region of a
    ///   transformed element stays where it was laid out. Use [`PaintTransform::invert_point`]
    ///   if you need to relate the two.
    /// * Elements painted through [`Window::defer_draw`] escape the transform, because
    ///   deferred draws are prepainted and painted from the top level, after the transform
    ///   has been popped. This matches how deferred draws already escape the clip stack, and
    ///   keeps them consistent with the hitboxes they are laid out against. Tooltips, drag
    ///   images and prompts escape for the same reason: they are drawn as roots of their own.
    /// * Anything that consults the clip during prepaint to decide how much to lay out --
    ///   a virtualized list working out its visible range, say -- sees the untransformed
    ///   clip. Scaling up therefore lays out more than it needs to, and scaling down lays
    ///   out less than fills the screen. This follows from keeping prepaint transform-blind
    ///   for hit testing's sake; wrap the transform around a subtree whose extent does not
    ///   depend on the clip if it matters.
    pub fn with_paint_transform<R>(
        &mut self,
        transform: PaintTransform,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        debug_assert_transform(&transform);

        if transform.is_identity() {
            return f(self);
        }

        let previous = self.paint_transform;
        self.paint_transform = previous.compose(transform);

        // Re-express the current clip in the subtree's coordinate space, so that clips
        // pushed inside the transform and clips inherited from outside it can share a
        // stack. Each paint method maps the result back out.
        let mask = ContentMask {
            bounds: transform.invert_bounds(self.content_mask().bounds),
        };
        self.content_mask_stack.push(mask);

        let result = f(self);

        self.content_mask_stack.pop();
        self.paint_transform = previous;
        result
    }

    /// Tell prepaint that paint is going to wrap this same subtree in
    /// [`Window::with_paint_transform`] with the given transform.
    ///
    /// This is purely an optimization, and it is optional. Its only effect is that a
    /// `.cached()` view inside the subtree may keep using its cache: the cached primitives
    /// have a transform baked into their geometry, and prepaint will only let them be
    /// replayed if it knows paint is about to use that same transform. Without this call a
    /// cached view under a paint transform re-renders every frame, which is correct but not
    /// free.
    ///
    /// It deliberately does *not* touch the clip stack, so hitboxes and everything else
    /// recorded during prepaint are exactly as they would be with no transform at all. There
    /// is no hit-testing cost to calling this; the only cost of getting it wrong is a wasted
    /// re-render, or -- if the declared transform and the painted one disagree for a frame
    /// after having agreed -- one frame of stale geometry, which trips a debug assertion.
    ///
    /// Pair it with the paint-side call around the same subtree:
    ///
    /// ```ignore
    /// fn prepaint(&mut self, .., window: &mut Window, cx: &mut App) {
    ///     window.with_expected_paint_transform(self.transform, |window| {
    ///         self.child.prepaint(window, cx)
    ///     });
    /// }
    ///
    /// fn paint(&mut self, .., window: &mut Window, cx: &mut App) {
    ///     window.with_paint_transform(self.transform, |window| self.child.paint(window, cx));
    /// }
    /// ```
    pub fn with_expected_paint_transform<R>(
        &mut self,
        transform: PaintTransform,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        debug_assert_transform(&transform);

        if transform.is_identity() {
            return f(self);
        }

        let previous = self.paint_transform;
        self.paint_transform = previous.compose(transform);
        let result = f(self);
        self.paint_transform = previous;
        result
    }

    /// The [`PaintTransform`] currently in effect.
    ///
    /// During paint this is composed from every enclosing [`Window::with_paint_transform`]
    /// and is what primitive geometry is being baked with. During prepaint it is composed
    /// from every enclosing [`Window::with_expected_paint_transform`], and so is the
    /// transform paint has been *promised* to use -- the identity, unless a caller opted in.
    pub fn paint_transform(&self) -> PaintTransform {
        self.paint_transform
    }

    /// The current paint transform, baked into a device-pixel scale factor and a
    /// device-pixel translation.
    ///
    /// Every paint method already scales its logical geometry by the window's scale factor,
    /// so folding the transform's scale into that factor makes the scale free: what would
    /// have been `bounds.scale(scale_factor)` becomes `bounds.scale(scale_factor) + offset`
    /// with the transform already inside `scale_factor`.
    #[inline]
    pub(crate) fn paint_transform_folded(&self) -> (f32, Point<ScaledPixels>) {
        let scale_factor = self.scale_factor();
        let transform = self.paint_transform;
        (
            scale_factor * transform.scale,
            transform.device_translation(scale_factor),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        self as gpui, AnyElement, AnyView, App, AppContext as _, Bounds, BoxShadow, Context,
        Corners, DevicePixels, DrawPhase, Drawable, Edges, Element, ElementId, Font, FontRun,
        GlobalElementId, HitboxBehavior, InspectorElementId, IntoElement, LayoutId, LineLayout,
        NoopTextSystem, ParentElement, PlatformTextSystem, Render, RenderGlyphParams, SharedString,
        Size, StyleRefinement, Styled, TestAppContext, TestDispatcher, TextRun, TextStyle,
        UnderlineStyle, VisualTestContext, canvas, deferred, div, fill, hsla, point, px,
        scene::Scene, size,
    };
    use anyhow::Result;
    use rand::{SeedableRng as _, rngs::StdRng};
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::rc::Rc;

    /// An element that paints its child through a [`PaintTransform`].
    ///
    /// `declare` mirrors the two ways a real caller can use the API: paint-only, which is
    /// the default, or paint plus a matching `with_expected_paint_transform` in prepaint.
    struct Transformed {
        transform: PaintTransform,
        declare: bool,
        /// When set, paint uses this scale instead of `transform`, so a test can make a
        /// caller lie about what it declared.
        painted_scale: Option<Rc<Cell<f32>>>,
        child: AnyElement,
    }

    /// The ergonomic default: wrap paint and nothing else.
    fn transformed(transform: PaintTransform, child: impl IntoElement) -> Transformed {
        Transformed {
            transform,
            declare: false,
            painted_scale: None,
            child: child.into_any_element(),
        }
    }

    /// Opts into declaring the transform during prepaint as well, so that cached
    /// descendants can keep their cache.
    fn transformed_and_declared(transform: PaintTransform, child: impl IntoElement) -> Transformed {
        Transformed {
            transform,
            declare: true,
            painted_scale: None,
            child: child.into_any_element(),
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
            _: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            if self.declare {
                window.with_expected_paint_transform(self.transform, |window| {
                    self.child.prepaint(window, cx)
                });
            } else {
                self.child.prepaint(window, cx);
            }
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            let transform = match &self.painted_scale {
                Some(scale) => PaintTransform::scale(scale.get()),
                None => self.transform,
            };
            window.with_paint_transform(transform, |window| self.child.paint(window, cx));
        }
    }

    /// A leaf that runs an arbitrary paint closure, so a test can pin geometry to fixed
    /// coordinates rather than to whatever layout happens to produce.
    fn painter(paint: impl 'static + FnOnce(&mut Window, &mut App)) -> impl IntoElement {
        canvas(|_, _, _| (), move |_, _, window, cx| paint(window, cx))
    }

    /// Draws `build` into a fresh scene and hands that scene to `inspect`.
    ///
    /// This runs the phases by hand rather than going through
    /// [`VisualTestContext::draw`], because that leaves the window dirty and the resulting
    /// frame is swapped out before the caller can look at it.
    fn draw_scene<E: Element, R>(
        cx: &mut VisualTestContext,
        build: impl FnOnce(&mut Window, &mut App) -> E,
        inspect: impl FnOnce(&Scene) -> R,
    ) -> R {
        cx.update(|window, cx| {
            window.next_frame.scene.clear();

            window.invalidator.set_phase(DrawPhase::Prepaint);
            let mut element = Drawable::new(build(window, cx));
            element.layout_as_root(size(px(400.), px(400.)).into(), window, cx);
            window.with_absolute_element_offset(point(px(0.), px(0.)), |window| {
                element.prepaint(window, cx)
            });

            window.invalidator.set_phase(DrawPhase::Paint);
            element.paint(window, cx);
            window.invalidator.set_phase(DrawPhase::None);

            let result = inspect(&window.next_frame.scene);
            window.next_frame.scene.clear();
            result
        })
    }

    #[track_caller]
    fn assert_close(actual: Bounds<ScaledPixels>, expected: Bounds<ScaledPixels>) {
        let tolerance = 0.001;
        let ok = (actual.origin.x.0 - expected.origin.x.0).abs() < tolerance
            && (actual.origin.y.0 - expected.origin.y.0).abs() < tolerance
            && (actual.size.width.0 - expected.size.width.0).abs() < tolerance
            && (actual.size.height.0 - expected.size.height.0).abs() < tolerance;
        assert!(ok, "expected {expected:?}, got {actual:?}");
    }

    fn device(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn logical(x: f32, y: f32, width: f32, height: f32) -> Bounds<Pixels> {
        Bounds {
            origin: point(px(x), px(y)),
            size: size(px(width), px(height)),
        }
    }

    // -- The transform itself -------------------------------------------------------------

    #[test]
    fn identity_maps_everything_to_itself() {
        let identity = PaintTransform::identity();
        assert!(identity.is_identity());
        assert_eq!(identity, PaintTransform::default());

        let bounds = logical(3., 5., 7., 11.);
        assert_eq!(identity.map_bounds(bounds), bounds);
        assert_eq!(identity.invert_bounds(bounds), bounds);
        assert_eq!(identity.compose(identity), identity);

        let scaled = PaintTransform::scale_about(0.87, point(px(40.), px(90.)));
        assert_eq!(identity.compose(scaled), scaled);
        assert_eq!(scaled.compose(identity), scaled);

        assert!(!PaintTransform::scale(0.5).is_identity());
        assert!(!PaintTransform::translate(point(px(1.), px(0.))).is_identity());
    }

    #[test]
    fn compose_applies_the_inner_transform_first() {
        let outer = PaintTransform {
            scale: 2.0,
            translation: point(px(10.), px(-4.)),
        };
        let inner = PaintTransform {
            scale: 0.5,
            translation: point(px(3.), px(7.)),
        };
        let composed = outer.compose(inner);

        assert_eq!(composed.scale, 1.0);
        for p in [point(px(0.), px(0.)), point(px(13.), px(-29.5))] {
            assert_eq!(composed.map_point(p), outer.map_point(inner.map_point(p)));
        }
        assert_eq!(
            composed.map_bounds(logical(1., 2., 3., 4.)),
            outer.map_bounds(inner.map_bounds(logical(1., 2., 3., 4.)))
        );
    }

    #[test]
    fn invert_undoes_map() {
        let transform = PaintTransform {
            scale: 0.87,
            translation: point(px(12.5), px(-33.25)),
        };

        let bounds = logical(3., 5., 7., 11.);
        let roundtripped = transform.invert_bounds(transform.map_bounds(bounds));
        assert!((roundtripped.origin.x.0 - bounds.origin.x.0).abs() < 0.001);
        assert!((roundtripped.origin.y.0 - bounds.origin.y.0).abs() < 0.001);
        assert!((roundtripped.size.width.0 - bounds.size.width.0).abs() < 0.001);
        assert!((roundtripped.size.height.0 - bounds.size.height.0).abs() < 0.001);

        let p = point(px(41.), px(-9.));
        let roundtripped = transform.invert_point(transform.map_point(p));
        assert!((roundtripped.x.0 - p.x.0).abs() < 0.001);
        assert!((roundtripped.y.0 - p.y.0).abs() < 0.001);
    }

    #[test]
    fn scale_about_fixes_its_origin() {
        let origin = point(px(120.), px(48.));
        let transform = PaintTransform::scale_about(0.4, origin);
        assert_eq!(transform.map_point(origin), origin);
        assert_eq!(transform.scale, 0.4);
    }

    #[test]
    fn zero_scale_has_no_pre_image() {
        let collapsed = PaintTransform::scale(0.0);
        assert_eq!(
            collapsed.invert_bounds(logical(1., 2., 3., 4.)),
            Bounds::default()
        );
        assert_eq!(
            collapsed.invert_point(point(px(1.), px(2.))),
            Point::default()
        );
    }

    #[test]
    fn the_device_matrix_composes_outside_an_element_transform() {
        // `paint_svg` hands the sprite `to_device_matrix(sf).compose(element_transform)`, and
        // the vertex shader applies that matrix to the sprite's absolute device-space
        // position. So the composed matrix has to agree with applying the element's own
        // transform first and the paint transform second, both about the device origin.
        let transform = PaintTransform {
            scale: 0.5,
            translation: point(px(10.), px(-4.)),
        };
        let scale_factor = 2.0;
        let paint = transform.to_device_matrix(scale_factor);
        let element =
            TransformationMatrix::unit().translate(point(ScaledPixels(7.), ScaledPixels(3.)));

        let apply = |m: &TransformationMatrix, p: (f32, f32)| {
            (
                p.0 * m.rotation_scale[0][0] + p.1 * m.rotation_scale[0][1] + m.translation[0],
                p.0 * m.rotation_scale[1][0] + p.1 * m.rotation_scale[1][1] + m.translation[1],
            )
        };

        let p = (40.0, 80.0);
        let expected = apply(&paint, apply(&element, p));
        let actual = apply(&paint.compose(element), p);
        assert!((actual.0 - expected.0).abs() < 0.001);
        assert!((actual.1 - expected.1).abs() < 0.001);

        // And on its own it agrees with the folded scale-and-offset every other paint
        // method uses, so the sprite paths and the rect paths cannot drift apart.
        let offset = transform.device_translation(scale_factor);
        let folded = (
            p.0 * transform.scale + offset.x.0,
            p.1 * transform.scale + offset.y.0,
        );
        let direct = apply(&paint, p);
        assert!((direct.0 - folded.0).abs() < 0.001);
        assert!((direct.1 - folded.1).abs() < 0.001);
    }

    // -- Primitive geometry ---------------------------------------------------------------

    #[gpui::test]
    fn identity_transform_is_a_no_op(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let paint = |window: &mut Window, _: &mut App| {
            window.paint_shadows(
                logical(10., 20., 60., 30.),
                Corners::all(px(8.)),
                &[BoxShadow {
                    color: hsla(0., 0., 0., 0.5),
                    offset: point(px(2.), px(3.)),
                    blur_radius: px(6.),
                    spread_radius: px(1.),
                }],
            );
            window.paint_quad(fill(logical(10., 20., 60., 30.), hsla(0.5, 0.5, 0.5, 1.)));
            window.paint_underline(
                point(px(10.), px(55.)),
                px(60.),
                &UnderlineStyle {
                    thickness: px(2.),
                    color: Some(hsla(0., 0., 0., 1.)),
                    wavy: false,
                },
            );
        };

        let untransformed = draw_scene(
            cx,
            |_, _| painter(paint).into_any_element(),
            |scene| {
                (
                    scene.quads.clone(),
                    scene.shadows.clone(),
                    scene.underlines.clone(),
                )
            },
        );
        let through_identity = draw_scene(
            cx,
            |_, _| transformed(PaintTransform::identity(), painter(paint)).into_any_element(),
            |scene| {
                (
                    scene.quads.clone(),
                    scene.shadows.clone(),
                    scene.underlines.clone(),
                )
            },
        );

        assert_eq!(
            format!("{untransformed:?}"),
            format!("{through_identity:?}"),
            "an identity paint transform must not perturb any primitive"
        );
    }

    #[gpui::test]
    fn quad_geometry_is_scaled_and_translated(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let transform = PaintTransform {
            scale: 0.5,
            translation: point(px(10.), px(20.)),
        };

        let quad = draw_scene(
            cx,
            move |_, _| {
                transformed(
                    transform,
                    painter(|window, _| {
                        window.paint_quad(crate::quad(
                            logical(40., 80., 100., 60.),
                            Corners::all(px(12.)),
                            hsla(0.5, 0.5, 0.5, 1.),
                            Edges::all(px(4.)),
                            hsla(0., 0., 0., 1.),
                            crate::BorderStyle::Solid,
                        ));
                    }),
                )
                .into_any_element()
            },
            |scene| scene.quads[0].clone(),
        );

        // Test windows report a scale factor of 2, so device pixels are
        // logical * 2 * transform scale, plus the translation * 2.
        assert_close(quad.bounds, device(60., 120., 100., 60.));
        // Corner radii and border widths scale with the geometry -- this is what a
        // bounds-only transform gets wrong, turning a rounded rect into a lozenge.
        assert!((quad.corner_radii.top_left.0 - 12.0).abs() < 0.001);
        assert!((quad.border_widths.left.0 - 4.0).abs() < 0.001);
    }

    #[gpui::test]
    fn shadow_geometry_is_scaled(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let shadow = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform::scale(0.5),
                    painter(|window, _| {
                        window.paint_shadows(
                            logical(40., 80., 100., 60.),
                            Corners::all(px(10.)),
                            &[BoxShadow {
                                color: hsla(0., 0., 0., 0.5),
                                offset: point(px(4.), px(8.)),
                                blur_radius: px(20.),
                                spread_radius: px(6.),
                            }],
                        );
                    }),
                )
                .into_any_element()
            },
            |scene| scene.shadows[0].clone(),
        );

        // offset + spread applied in logical space, then * DPI * 0.5.
        assert_close(shadow.bounds, device(38., 82., 112., 72.));
        assert!((shadow.blur_radius.0 - 20.0).abs() < 0.001);
        assert!((shadow.corner_radii.top_left.0 - 10.0).abs() < 0.001);
    }

    #[gpui::test]
    fn underline_geometry_is_scaled(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let (underline, strikethrough) = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform::scale(0.25),
                    painter(|window, _| {
                        window.paint_underline(
                            point(px(40.), px(80.)),
                            px(100.),
                            &UnderlineStyle {
                                thickness: px(4.),
                                color: Some(hsla(0., 0., 0., 1.)),
                                wavy: false,
                            },
                        );
                        window.paint_strikethrough(
                            point(px(40.), px(120.)),
                            px(100.),
                            &crate::StrikethroughStyle {
                                thickness: px(8.),
                                color: Some(hsla(0., 0., 0., 1.)),
                            },
                        );
                    }),
                )
                .into_any_element()
            },
            |scene| (scene.underlines[0].clone(), scene.underlines[1].clone()),
        );

        assert_close(underline.bounds, device(20., 40., 50., 2.));
        assert!((underline.thickness.0 - 2.0).abs() < 0.001);
        assert_close(strikethrough.bounds, device(20., 60., 50., 4.));
        assert!((strikethrough.thickness.0 - 4.0).abs() < 0.001);
    }

    #[gpui::test]
    fn path_geometry_is_scaled_and_translated(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        let transform = PaintTransform {
            scale: 0.5,
            translation: point(px(10.), px(0.)),
        };

        let path = draw_scene(
            cx,
            move |_, _| {
                transformed(
                    transform,
                    painter(|window, _| {
                        let mut path = crate::Path::new(point(px(40.), px(40.)));
                        path.line_to(point(px(80.), px(40.)));
                        path.line_to(point(px(80.), px(80.)));
                        path.line_to(point(px(40.), px(40.)));
                        window.paint_path(path, hsla(0., 1., 0.5, 1.));
                    }),
                )
                .into_any_element()
            },
            |scene| scene.paths[0].clone(),
        );

        assert_close(path.bounds, device(60., 40., 40., 40.));
        for vertex in &path.vertices {
            assert!(vertex.xy_position.x.0 >= 59.999 && vertex.xy_position.x.0 <= 100.001);
            assert!(vertex.xy_position.y.0 >= 39.999 && vertex.xy_position.y.0 <= 80.001);
        }
    }

    #[gpui::test]
    fn layers_are_transformed(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let layer = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform {
                        scale: 0.5,
                        translation: point(px(4.), px(6.)),
                    },
                    painter(|window, _| {
                        window.paint_layer(logical(20., 40., 60., 80.), |window| {
                            window.paint_quad(fill(
                                logical(20., 40., 60., 80.),
                                hsla(0.5, 0.5, 0.5, 1.),
                            ));
                        });
                    }),
                )
                .into_any_element()
            },
            |scene| match &scene.paint_operations[0] {
                crate::PaintOperation::StartLayer(bounds) => *bounds,
                _ => panic!("expected the first paint operation to start a layer"),
            },
        );

        assert_close(layer, device(28., 52., 60., 80.));
    }

    #[gpui::test]
    fn nested_transforms_compose(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let quad = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform::scale(0.5),
                    transformed(
                        PaintTransform::translate(point(px(100.), px(0.))),
                        painter(|window, _| {
                            window.paint_quad(fill(
                                logical(0., 0., 40., 40.),
                                hsla(0.5, 0.5, 0.5, 1.),
                            ));
                        }),
                    ),
                )
                .into_any_element()
            },
            |scene| scene.quads[0].clone(),
        );

        // Inner translation runs first, then the outer halving: (0+100, 0) * 0.5 = (50, 0).
        assert_close(quad.bounds, device(100., 0., 40., 40.));
    }

    // -- Clipping -------------------------------------------------------------------------

    #[gpui::test]
    fn an_ancestor_clip_applies_in_screen_space(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let quad = draw_scene(
            cx,
            |_, _| {
                div()
                    .absolute()
                    .left(px(0.))
                    .top(px(0.))
                    .w(px(50.))
                    .h(px(50.))
                    .overflow_hidden()
                    .child(transformed(
                        PaintTransform::scale(0.5),
                        painter(|window, _| {
                            window.paint_quad(fill(
                                logical(0., 0., 200., 200.),
                                hsla(0.5, 0.5, 0.5, 1.),
                            ));
                        }),
                    ))
                    .into_any_element()
            },
            |scene| scene.quads[0].clone(),
        );

        // The quad is 200 logical wide, halved to 100, and the clip is 50 logical.
        // The mask must land at the ancestor's screen-space rect, not the pre-image.
        assert_close(quad.bounds, device(0., 0., 200., 200.));
        assert_close(quad.content_mask.bounds, device(0., 0., 100., 100.));
    }

    #[gpui::test]
    fn a_clip_inside_the_transform_is_mapped_out(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let quad = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform {
                        scale: 0.5,
                        translation: point(px(10.), px(10.)),
                    },
                    div()
                        .absolute()
                        .left(px(0.))
                        .top(px(0.))
                        .w(px(80.))
                        .h(px(80.))
                        .overflow_hidden()
                        .child(painter(|window, _| {
                            window.paint_quad(fill(
                                logical(0., 0., 200., 200.),
                                hsla(0.5, 0.5, 0.5, 1.),
                            ));
                        })),
                )
                .into_any_element()
            },
            |scene| scene.quads[0].clone(),
        );

        // The inner 80x80 clip is expressed in the subtree's space, so it comes out at
        // 40x40 logical offset by the translation.
        assert_close(quad.content_mask.bounds, device(20., 20., 80., 80.));
    }

    #[gpui::test]
    fn clips_intersect_across_the_transform_boundary(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let quad = draw_scene(
            cx,
            |_, _| {
                div()
                    .absolute()
                    .left(px(0.))
                    .top(px(0.))
                    .w(px(30.))
                    .h(px(200.))
                    .overflow_hidden()
                    .child(transformed(
                        PaintTransform::scale(0.5),
                        div()
                            .absolute()
                            .left(px(0.))
                            .top(px(0.))
                            .w(px(200.))
                            .h(px(40.))
                            .overflow_hidden()
                            .child(painter(|window, _| {
                                window.paint_quad(fill(
                                    logical(0., 0., 400., 400.),
                                    hsla(0.5, 0.5, 0.5, 1.),
                                ));
                            })),
                    ))
                    .into_any_element()
            },
            |scene| scene.quads[0].clone(),
        );

        // Outer clip 30 wide in screen space; inner clip 200x40 in subtree space, which
        // maps out to 100x20. The intersection is 30 x 20.
        assert_close(quad.content_mask.bounds, device(0., 0., 60., 40.));
    }

    // -- Hit testing ----------------------------------------------------------------------

    #[gpui::test]
    fn hitboxes_ignore_the_transform(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        // Both usage styles, because declaring the transform during prepaint must buy back
        // view caching without costing final-bounds hit testing.
        for declared in [false, true] {
            let (bounds, mask) = hitbox_under_a_transform(cx, declared);
            // Both the hitbox and the clip it was recorded against stay in layout space: a
            // paint transform must not move or reshape the interactive region.
            assert_eq!(bounds, logical(0., 0., 200., 200.), "declared: {declared}");
            assert_eq!(mask, logical(0., 0., 50., 50.), "declared: {declared}");
        }
    }

    fn hitbox_under_a_transform(
        cx: &mut VisualTestContext,
        declared: bool,
    ) -> (Bounds<Pixels>, Bounds<Pixels>) {
        let recorded = Rc::new(Cell::new(None));

        let sink = recorded.clone();
        draw_scene(
            cx,
            move |_, _| {
                div()
                    .absolute()
                    .left(px(0.))
                    .top(px(0.))
                    .w(px(50.))
                    .h(px(50.))
                    .overflow_hidden()
                    .child({
                        let child = canvas(
                            move |_, window, _| {
                                let hitbox = window.insert_hitbox(
                                    logical(0., 0., 200., 200.),
                                    HitboxBehavior::Normal,
                                );
                                sink.set(Some((hitbox.bounds, hitbox.content_mask.bounds)));
                            },
                            |_, _, _, _| {},
                        );
                        let transform = PaintTransform::scale(0.5);
                        if declared {
                            transformed_and_declared(transform, child).into_any_element()
                        } else {
                            transformed(transform, child).into_any_element()
                        }
                    })
                    .into_any_element()
            },
            |_| (),
        );

        recorded.get().expect("the hitbox was never inserted")
    }

    // -- Sprites --------------------------------------------------------------------------

    /// A text system that rasterizes every glyph to a square, so that the sprite paths
    /// actually emit primitives. Everything else defers to [`NoopTextSystem`], whose
    /// `glyph_for_char` reports any astral-plane character as an emoji.
    struct SquareGlyphTextSystem;

    impl PlatformTextSystem for SquareGlyphTextSystem {
        fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
            let side = (params.font_size.0 * params.scale_factor) as i32;
            Ok(Bounds {
                origin: point(DevicePixels(0), DevicePixels(-side)),
                size: size(DevicePixels(side), DevicePixels(side)),
            })
        }

        fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
            NoopTextSystem.add_fonts(fonts)
        }

        fn all_font_names(&self) -> Vec<String> {
            NoopTextSystem.all_font_names()
        }

        fn font_id(&self, descriptor: &Font) -> Result<crate::FontId> {
            NoopTextSystem.font_id(descriptor)
        }

        fn font_metrics(&self, font_id: crate::FontId) -> crate::FontMetrics {
            NoopTextSystem.font_metrics(font_id)
        }

        fn typographic_bounds(
            &self,
            font_id: crate::FontId,
            glyph_id: crate::GlyphId,
        ) -> Result<Bounds<f32>> {
            NoopTextSystem.typographic_bounds(font_id, glyph_id)
        }

        fn advance(&self, font_id: crate::FontId, glyph_id: crate::GlyphId) -> Result<Size<f32>> {
            NoopTextSystem.advance(font_id, glyph_id)
        }

        fn glyph_for_char(&self, font_id: crate::FontId, ch: char) -> Option<crate::GlyphId> {
            NoopTextSystem.glyph_for_char(font_id, ch)
        }

        fn rasterize_glyph(
            &self,
            params: &RenderGlyphParams,
            raster_bounds: Bounds<DevicePixels>,
        ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
            NoopTextSystem.rasterize_glyph(params, raster_bounds)
        }

        fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
            NoopTextSystem.layout_line(text, font_size, runs)
        }
    }

    fn text_app() -> TestAppContext {
        TestAppContext::build_with_text_system(
            TestDispatcher::new(StdRng::seed_from_u64(0)),
            Some("paint_transform"),
            std::sync::Arc::new(SquareGlyphTextSystem),
        )
    }

    #[test]
    fn glyph_and_emoji_sprites_are_transformed() {
        let mut app = text_app();
        let cx = app.add_empty_window();

        let text: SharedString = "a\u{1f642}".into();
        let style = TextStyle::default();
        let run = TextRun {
            len: text.len(),
            font: style.font(),
            color: hsla(0., 0., 0., 1.),
            background_color: None,
            underline: None,
            strikethrough: None,
        };

        let sprites = draw_scene(
            cx,
            move |window, _| {
                let line = window.text_system().shape_line(text, px(16.), &[run], None);
                transformed(
                    PaintTransform {
                        scale: 0.5,
                        translation: point(px(8.), px(0.)),
                    },
                    painter(move |window, cx| {
                        line.paint(point(px(20.), px(40.)), px(20.), window, cx)
                            .unwrap();
                    }),
                )
                .into_any_element()
            },
            |scene| {
                (
                    scene.monochrome_sprites.clone(),
                    scene.polychrome_sprites.clone(),
                )
            },
        );

        let (monochrome, polychrome) = sprites;
        assert_eq!(monochrome.len(), 1, "expected one glyph sprite");
        assert_eq!(polychrome.len(), 1, "expected one emoji sprite");

        // A glyph sprite is rasterized at the untransformed size, so the transform shows up
        // as a scaled tile: 16px at a scale factor of 2 is a 32 device-pixel square,
        // halved to 16.
        assert!((monochrome[0].bounds.size.width.0 - 16.0).abs() < 0.001);
        assert!((polychrome[0].bounds.size.width.0 - 16.0).abs() < 0.001);
        // Both sprites are shifted by the translation in device pixels.
        assert!(monochrome[0].bounds.origin.x.0 >= 16.0);
        assert!(polychrome[0].bounds.origin.x.0 > monochrome[0].bounds.origin.x.0);
        // And both carry a transformed clip.
        assert_eq!(
            monochrome[0].content_mask.bounds,
            polychrome[0].content_mask.bounds
        );
    }

    #[gpui::test]
    fn image_geometry_is_scaled(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let sprite = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform {
                        scale: 0.5,
                        translation: point(px(10.), px(20.)),
                    },
                    painter(|window, _| {
                        let image =
                            std::sync::Arc::new(crate::RenderImage::new(vec![image::Frame::new(
                                image::ImageBuffer::new(8, 8),
                            )]));
                        window
                            .paint_image(
                                logical(40., 80., 100., 60.),
                                Corners::all(px(12.)),
                                image,
                                0,
                                false,
                            )
                            .unwrap();
                    }),
                )
                .into_any_element()
            },
            |scene| scene.polychrome_sprites[0].clone(),
        );

        assert_close(sprite.bounds, device(60., 120., 100., 60.));
        assert!((sprite.corner_radii.top_left.0 - 12.0).abs() < 0.001);
    }

    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn surface_geometry_is_scaled(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();

        let surface = draw_scene(
            cx,
            |_, _| {
                transformed(
                    PaintTransform {
                        scale: 0.5,
                        translation: point(px(10.), px(20.)),
                    },
                    painter(|window, _| {
                        let buffer = core_video::pixel_buffer::CVPixelBuffer::new(
                            core_video::pixel_buffer::kCVPixelFormatType_32BGRA,
                            8,
                            8,
                            None,
                        )
                        .expect("failed to allocate a pixel buffer");
                        window.paint_surface(logical(40., 80., 100., 60.), buffer);
                        window.paint_quad(fill(logical(40., 80., 100., 60.), hsla(0., 0., 0., 1.)));
                    }),
                )
                .into_any_element()
            },
            |scene| {
                (
                    scene.surfaces[0].bounds,
                    scene.surfaces[0].content_mask.bounds,
                    scene.quads[0].content_mask.bounds,
                )
            },
        );

        assert_close(surface.0, device(60., 120., 100., 60.));
        // A surface is clipped exactly like anything else painted beside it.
        assert_eq!(surface.1, surface.2);
    }

    // -- View caching and deferred draws ---------------------------------------------------

    struct Leaf {
        renders: Rc<Cell<usize>>,
    }

    impl Render for Leaf {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            painter(|window, _| {
                window.paint_quad(fill(logical(0., 0., 40., 20.), hsla(0.5, 0.5, 0.5, 1.)));
            })
        }
    }

    struct CachingRoot {
        leaf: crate::Entity<Leaf>,
        scale: f32,
        declare: bool,
    }

    impl Render for CachingRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let cached = AnyView::from(self.leaf.clone())
                .cached(StyleRefinement::default().w(px(40.)).h(px(20.)));
            let transform = PaintTransform::scale(self.scale);
            if self.declare {
                transformed_and_declared(transform, cached).into_any_element()
            } else {
                transformed(transform, cached).into_any_element()
            }
        }
    }

    /// The widest quad in the last rendered frame, in device pixels.
    fn widest_quad(cx: &mut VisualTestContext) -> f32 {
        cx.update(|window, _| {
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| quad.bounds.size.width.0)
                .fold(0.0f32, f32::max)
        })
    }

    #[gpui::test]
    fn a_cached_view_under_a_paint_only_transform_does_not_use_its_cache(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let leaf = cx.new(|_| Leaf {
            renders: renders.clone(),
        });
        let (root, cx) = cx.add_window_view(|_, _| CachingRoot {
            leaf: leaf.clone(),
            scale: 2.0,
            declare: false,
        });
        cx.run_until_parked();

        // 40 logical wide, doubled by the transform, doubled again by the scale factor.
        assert_eq!(widest_quad(cx), 160.0);
        let after_first_frame = renders.get();
        assert!(after_first_frame > 0);

        // Prepaint cannot see a transform that is only pushed during paint, so it must not
        // let the cached primitives be replayed: they have the old transform baked into
        // their geometry. Re-rendering every frame is the cost of paint-only usage.
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert!(
            renders.get() > after_first_frame,
            "a cached view replayed primitives baked under a transform prepaint never saw"
        );
        assert_eq!(widest_quad(cx), 160.0);

        // And the pixels stay right when the transform moves.
        let before_change = renders.get();
        root.update(cx, |root, cx| {
            root.scale = 3.0;
            cx.notify();
        });
        cx.run_until_parked();
        assert!(renders.get() > before_change);
        assert_eq!(widest_quad(cx), 240.0);
    }

    #[gpui::test]
    fn a_declared_transform_lets_a_cached_view_keep_its_cache(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let leaf = cx.new(|_| Leaf {
            renders: renders.clone(),
        });
        let (root, cx) = cx.add_window_view(|_, _| CachingRoot {
            leaf: leaf.clone(),
            scale: 2.0,
            declare: true,
        });
        cx.run_until_parked();

        assert_eq!(widest_quad(cx), 160.0);
        let after_first_frame = renders.get();
        assert!(after_first_frame > 0);

        // Prepaint now knows which transform paint will use, and it is the one the cached
        // primitives were baked under, so the cache holds.
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(
            renders.get(),
            after_first_frame,
            "declaring the transform should have kept the cache alive"
        );
        assert_eq!(widest_quad(cx), 160.0);

        // Changing it must still invalidate: the baked geometry is stale.
        root.update(cx, |root, cx| {
            root.scale = 3.0;
            cx.notify();
        });
        cx.run_until_parked();
        assert!(
            renders.get() > after_first_frame,
            "a cached view replayed stale geometry after its ancestor transform changed"
        );
        assert_eq!(widest_quad(cx), 240.0);
    }

    #[gpui::test]
    fn view_caching_is_untouched_without_a_transform(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let leaf = cx.new(|_| Leaf {
            renders: renders.clone(),
        });
        let (root, cx) = cx.add_window_view(|_, _| CachingRoot {
            leaf: leaf.clone(),
            scale: 1.0,
            declare: false,
        });
        cx.run_until_parked();

        assert_eq!(widest_quad(cx), 80.0);
        let after_first_frame = renders.get();

        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
        assert_eq!(
            renders.get(),
            after_first_frame,
            "an identity transform must not cost a cached view its cache"
        );
    }

    /// Declares one transform during prepaint and paints another, which is the one way a
    /// caller can still reach a stale replay.
    struct LyingRoot {
        leaf: crate::Entity<Leaf>,
        painted_scale: Rc<Cell<f32>>,
    }

    impl Render for LyingRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            Transformed {
                transform: PaintTransform::scale(2.0),
                declare: true,
                painted_scale: Some(self.painted_scale.clone()),
                child: AnyView::from(self.leaf.clone())
                    .cached(StyleRefinement::default().w(px(40.)).h(px(20.)))
                    .into_any_element(),
            }
        }
    }

    #[cfg(debug_assertions)]
    #[gpui::test]
    #[should_panic(expected = "baked under a different paint transform")]
    fn declaring_one_transform_and_painting_another_is_caught(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let leaf = cx.new(|_| Leaf {
            renders: renders.clone(),
        });
        let painted_scale = Rc::new(Cell::new(2.0));
        let (root, cx) = cx.add_window_view(|_, _| LyingRoot {
            leaf: leaf.clone(),
            painted_scale: painted_scale.clone(),
        });
        cx.run_until_parked();

        // The declaration and the painted transform have agreed so far, so the next
        // prepaint will accept the cache. Diverge them, and the replay that prepaint just
        // authorised would silently paint geometry baked at 2.0 under a transform of 3.0.
        painted_scale.set(3.0);
        root.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
    }

    struct DeferringRoot;

    impl Render for DeferringRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            transformed(
                PaintTransform::scale(0.5),
                div()
                    .child(painter(|window, _| {
                        window.paint_quad(fill(logical(0., 0., 40., 20.), hsla(0., 1., 0.5, 1.)));
                    }))
                    .child(deferred(painter(|window, _| {
                        window.paint_quad(fill(logical(0., 0., 40., 20.), hsla(0.5, 1., 0.5, 1.)));
                    }))),
            )
        }
    }

    #[gpui::test]
    fn deferred_draws_escape_the_transform(cx: &mut TestAppContext) {
        let (_root, cx) = cx.add_window_view(|_, _| DeferringRoot);
        cx.run_until_parked();

        let widths = cx.update(|window, _| {
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| quad.bounds.size.width.0)
                .collect::<Vec<_>>()
        });

        // The in-tree quad is halved (40 * 2 * 0.5); the deferred one is not, because
        // deferred draws are prepainted and painted from the top level with the transform
        // already popped. This is load-bearing behaviour, not an accident: it keeps a
        // deferred overlay aligned with the hitboxes it was laid out against.
        assert!(
            widths.contains(&40.0),
            "expected a transformed quad, got {widths:?}"
        );
        assert!(
            widths.contains(&80.0),
            "expected the deferred quad to escape the transform, got {widths:?}"
        );
    }
}
