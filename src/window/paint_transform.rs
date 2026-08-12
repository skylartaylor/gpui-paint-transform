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
