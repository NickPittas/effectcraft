//! Motion tracking, clean-room from textbook methods:
//!
//! - each **track point** has a *feature region* (the pattern to follow) and a *search region*
//!   (where to look for it in the next frame), as in After Effects' Tracker;
//! - the pattern is located by **normalized cross-correlation** (Lewis, "Fast Normalized
//!   Cross-Correlation", 1995) searched **coarse to fine over an image pyramid**;
//! - the integer match is refined to **sub-pixel** precision (and, optionally, the feature's
//!   patch warp) by **Lucas–Kanade** Gauss–Newton image alignment (Lucas & Kanade 1981;
//!   Baker & Matthews, "Lucas-Kanade 20 Years On", 2004) with a gain/bias photometric model;
//! - **confidence** is the correlation of the template with the matched region, in percent;
//!   when it drops below a threshold the tracker continues, stops, extrapolates the motion or
//!   adapts the feature (re-samples the template), like AE's Motion Tracker Options.
//!
//! Only the pixels around each search region are converted and pre-processed, so tracking cost is
//! independent of the frame size. Points are tracked in parallel and the coarse correlation search
//! is parallel over candidate rows (rayon).
//!
//! Coordinates are *layer* pixels: the frame image's pixel `(i, j)` covers `[i, i+1) × [j, j+1)`
//! after subtracting the frame's `offset` (see [`Frame`]).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod camtrack;
pub mod face;
pub mod fit;
pub mod klt;
pub mod mask;
pub mod plane;
pub mod roto;
pub mod solve;
pub mod stabilize;
pub mod subspace;

use effectcraft_raster::Image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use plane::{Channel, Plane};
pub use solve::{Homography, angle_and_length, unwrap_degrees};

/// What to do when a frame's confidence is below the threshold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ConfidenceAction {
    /// Keep the match anyway.
    Continue,
    /// Stop the analysis before this frame.
    Stop,
    /// Ignore the match and continue the previous motion.
    Extrapolate,
    /// Keep the match and re-sample the feature from this frame.
    #[default]
    Adapt,
}

impl ConfidenceAction {
    pub const ALL: [ConfidenceAction; 4] = [ConfidenceAction::Continue, ConfidenceAction::Stop, ConfidenceAction::Extrapolate, ConfidenceAction::Adapt];
    pub fn label(self) -> &'static str {
        match self {
            ConfidenceAction::Continue => "Continue Tracking",
            ConfidenceAction::Stop => "Stop Tracking",
            ConfidenceAction::Extrapolate => "Extrapolate Motion",
            ConfidenceAction::Adapt => "Adapt Feature",
        }
    }
    pub fn from_name(s: &str) -> Option<ConfidenceAction> {
        let n = s.to_ascii_lowercase().replace([' ', '_', '-'], "");
        ConfidenceAction::ALL.into_iter().find(|a| {
            format!("{a:?}").to_ascii_lowercase() == n
                || a.label().to_ascii_lowercase().replace(' ', "") == n
                || a.label().to_ascii_lowercase().replace(' ', "").starts_with(&n)
        })
    }
}

/// Shape freedom in addition to the tracker’s translation of the patch centre.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PatchWarp {
    Translation,
    Rotation,
    Scale,
    Similarity,
    Affine,
    Projective,
}

impl PatchWarp {
    fn motion_params(self) -> usize {
        match self {
            Self::Translation => 2,
            Self::Rotation | Self::Scale => 3,
            Self::Similarity => 4,
            Self::Affine => 6,
            Self::Projective => 8,
        }
    }
}

/// Motion Tracker Options that affect matching.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TrackOptions {
    pub channel: Channel,
    /// Pre-process blur radius in pixels (0 = off).
    pub blur: f64,
    /// Pre-process edge enhancement.
    pub enhance: bool,
    /// Sub-pixel positioning (else whole-pixel matches).
    pub subpixel: bool,
    /// Re-sample the feature on every frame.
    pub adapt_every_frame: bool,
    /// Confidence threshold in percent for `action`.
    pub threshold: f64,
    pub action: ConfidenceAction,
    /// Also estimate each feature's rotation and scale while matching (follows rotating or
    /// zooming features without adapting).
    pub track_shape: bool,
    /// Fit luminance gain and bias during sub-pixel refinement.
    pub adjust_luminance: bool,
    /// Explicit warp family. An absent value uses the legacy `track_shape` setting.
    pub warp: Option<PatchWarp>,
    /// Maximum Lucas–Kanade iterations per pyramid level.
    pub max_iter: usize,
    /// Positive convergence tolerance in native pixels.
    pub epsilon_px: f64,
    /// Use internal velocity when a caller has supplied no prediction.
    pub predict: bool,
}

impl Default for TrackOptions {
    fn default() -> Self {
        TrackOptions {
            channel: Channel::Luminance,
            blur: 0.0,
            enhance: false,
            subpixel: true,
            adapt_every_frame: false,
            threshold: 80.0,
            action: ConfidenceAction::Adapt,
            track_shape: true,
            adjust_luminance: true,
            warp: None,
            max_iter: 100,
            epsilon_px: 0.01,
            predict: false,
        }
    }
}

impl TrackOptions {
    fn patch_warp(&self) -> PatchWarp {
        self.warp.unwrap_or(if self.track_shape { PatchWarp::Similarity } else { PatchWarp::Translation })
    }
}

/// One track point's regions (layer pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PointSpec {
    pub center: [f64; 2],
    /// Feature region width and height.
    pub feature_size: [f64; 2],
    /// Search region centre relative to the feature centre.
    pub search_offset: [f64; 2],
    /// Search region width and height.
    pub search_size: [f64; 2],
}

/// A frame to track in: layer pixels map to image pixels by adding `offset`.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub img: &'a Image,
    pub offset: [f64; 2],
}

impl<'a> Frame<'a> {
    pub fn new(img: &'a Image) -> Frame<'a> {
        Frame { img, offset: [0.0; 2] }
    }
}

/// How a point's position on a frame was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Status {
    Tracked,
    /// Tracked, and the feature was re-sampled from this frame.
    Adapted,
    /// Low confidence: the previous motion was continued.
    Extrapolated,
    /// Low confidence with the Stop action: no result for this frame.
    Stopped,
}

/// How the finest-level subpixel refinement ended, independently of measured confidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Refinement {
    #[default]
    NotRefined,
    Converged,
    Exhausted,
}

/// A point's result on one frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PointResult {
    /// Feature centre (layer pixels).
    pub center: [f64; 2],
    /// Match confidence, 0–100 %.
    pub confidence: f64,
    /// Rotation (degrees) and length scale of the warped horizontal axis at the patch centre.
    pub rotation: f64,
    pub scale: f64,
    pub status: Status,
    #[serde(default)]
    pub refinement: Refinement,
}

/// Centre-relative homography with the centre displacement kept in the search position.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Warp {
    linear: [[f64; 2]; 2],
    perspective: [f64; 2],
}

impl Warp {
    const IDENTITY: Self = Self::similarity([1.0, 0.0]);

    const fn similarity([a, b]: [f64; 2]) -> Self {
        Self { linear: [[a, -b], [b, a]], perspective: [0.0; 2] }
    }

    /// Conjugate by the scale from this grid to a coarser grid.
    fn at_scale(self, scale: f64) -> Self {
        Self { perspective: self.perspective.map(|v| v * scale), ..self }
    }

    fn denominator(self, [x, y]: [f64; 2]) -> f64 {
        1.0 + self.perspective[0] * x + self.perspective[1] * y
    }

    fn offset(self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        let w = self.denominator([x, y]);
        // The centre has w=1. A point across a pole is invalid for this patch.
        if !w.is_finite() || w <= 1e-12 {
            return None;
        }
        let q = self.linear.map(|[a, b]| (a * x + b * y) / w);
        q.iter().all(|v| v.is_finite()).then_some(q)
    }

    fn position(self, c: [f64; 2], u: [f64; 2]) -> Option<[f64; 2]> {
        let [x, y] = self.offset(u)?;
        let q = [c[0] + x, c[1] + y];
        q.iter().all(|v| v.abs() < 1e9).then_some(q)
    }

    /// A pole cannot cross the rectangle if all four corner denominators are positive.
    fn footprint(self, c: [f64; 2], r: [i32; 2]) -> Option<[[f64; 2]; 5]> {
        let [[a, b], [d, e]] = self.linear;
        let det = a * e - b * d;
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let [x, y] = r.map(f64::from);
        Some([self.position(c, [-x, -y])?, self.position(c, [x, -y])?, self.position(c, [-x, y])?, self.position(c, [x, y])?, self.position(c, [0.0; 2])?])
    }

    fn scale(self) -> f64 {
        self.linear[0][0].hypot(self.linear[1][0])
    }
}

/// A template sampled on a unit grid around the feature centre at one pyramid level.
#[derive(Clone, Debug)]
struct Patch {
    r: [i32; 2],
    ch: usize,
    raw: Vec<f32>,
    /// Zero-mean values and their sum of squares.
    zm: Vec<f32>,
    ss: f64,
}

impl Patch {
    fn sample(plane: &Plane, c: [f64; 2], a: Warp, r: [i32; 2]) -> Option<Patch> {
        a.footprint(c, r)?;
        let ch = plane.ch;
        let mut raw = Vec::with_capacity(((2 * r[0] + 1) * (2 * r[1] + 1)) as usize * ch);
        let mut v = [0.0f32; 3];
        for gy in -r[1]..=r[1] {
            for gx in -r[0]..=r[0] {
                let [x, y] = a.position(c, [gx.into(), gy.into()])?;
                plane.sample(x, y, &mut v);
                raw.extend_from_slice(&v[..ch]);
            }
        }
        let mean = raw.iter().map(|x| *x as f64).sum::<f64>() / raw.len().max(1) as f64;
        let zm: Vec<f32> = raw.iter().map(|x| (*x as f64 - mean) as f32).collect();
        let ss: f64 = zm.iter().map(|x| (*x as f64) * (*x as f64)).sum();
        (ss.is_finite()).then_some(Patch { r, ch, raw, zm, ss })
    }
}

/// Normalized cross-correlation of the template with the warped image samples.
fn ncc(plane: &Plane, p: &Patch, c: [f64; 2], a: Warp) -> f64 {
    if a.footprint(c, p.r).is_none() {
        return f64::NEG_INFINITY;
    }
    if a == Warp::IDENTITY
        && let Some(score) = IdentityTaps::new(c).ncc(plane, p, 0, 0)
    {
        return score;
    }
    let ch = p.ch;
    let (mut s, mut s2, mut st) = (0.0f64, 0.0f64, 0.0f64);
    let mut v = [0.0f32; 3];
    let mut k = 0;
    for gy in -p.r[1]..=p.r[1] {
        for gx in -p.r[0]..=p.r[0] {
            let Some([x, y]) = a.position(c, [gx.into(), gy.into()]) else {
                return f64::NEG_INFINITY;
            };
            plane.sample(x, y, &mut v);
            for cc in 0..ch {
                let x = v[cc] as f64;
                s += x;
                s2 += x * x;
                st += x * p.zm[k] as f64;
                k += 1;
            }
        }
    }
    correlation(p, s, s2, st)
}

fn correlation(p: &Patch, s: f64, s2: f64, st: f64) -> f64 {
    let n = p.zm.len() as f64;
    let var = s2 - s * s / n;
    if !var.is_finite() || !st.is_finite() {
        return f64::NEG_INFINITY;
    }
    if var <= 1e-12 || p.ss <= 1e-12 {
        return 0.0;
    }
    (st / (var * p.ss).sqrt()).clamp(-1.0, 1.0)
}

/// With the identity warp, every sample shares weights and the support is a rectangle.
struct IdentityTaps {
    base: [isize; 2],
    weights: [f32; 4],
}

impl IdentityTaps {
    fn new(c: [f64; 2]) -> Self {
        let [x, y] = c.map(|v| v - 0.5);
        let [bx, by] = [x.floor(), y.floor()];
        let (tx, ty) = ((x - bx) as f32, (y - by) as f32);
        Self { base: [bx as isize, by as isize], weights: [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty] }
    }

    fn ncc(&self, plane: &Plane, p: &Patch, i: isize, j: isize) -> Option<f64> {
        let [rx, ry] = p.r.map(|v| v as isize);
        let (x, y) = (self.base[0] + i, self.base[1] + j);
        if x - rx < 0 || y - ry < 0 || x + rx + 1 >= plane.w as isize || y + ry + 1 >= plane.h as isize {
            return None;
        }
        let ch = p.ch;
        let row = plane.w * ch;
        let [w00, w10, w01, w11] = self.weights;
        let mut k = 0;
        let (mut s, mut s2, mut st) = (0.0f64, 0.0f64, 0.0f64);
        for y in y - ry..=y + ry {
            let base = y as usize * row;
            for x in x - rx..=x + rx {
                let i00 = base + x as usize * ch;
                for cc in 0..ch {
                    let v =
                        w00 * plane.data[i00 + cc] + w10 * plane.data[i00 + ch + cc] + w01 * plane.data[i00 + row + cc] + w11 * plane.data[i00 + row + ch + cc];
                    let v = v as f64;
                    s += v;
                    s2 += v * v;
                    st += v * p.zm[k] as f64;
                    k += 1;
                }
            }
        }
        Some(correlation(p, s, s2, st))
    }
}

/// The bilinear taps of every template pixel at `c + A u`. Candidates `c + (i, j)` with integer
/// `(i, j)` give each pixel the same fractional offsets, so one table serves them all and a
/// candidate is integer-indexed lerps (the arithmetic of `Plane::sample`) with one bounds check.
struct Taps {
    /// Offset (in samples) of the top-left tap per template pixel from the one at `base`.
    off: Vec<isize>,
    w: Vec<[f32; 2]>,
    base: isize,
    /// Tap bounding box (x0, y0, x1, y1) in plane pixels at the reference, `+1` taps included.
    bb: [isize; 4],
}

impl Taps {
    fn new(plane: &Plane, p: &Patch, c: [f64; 2], a: Warp) -> Option<Taps> {
        a.footprint(c, p.r)?;
        let n = ((2 * p.r[0] + 1) * (2 * p.r[1] + 1)) as usize;
        let (mut off, mut w) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (rx, ry) = ((c[0] - 0.5).floor(), (c[1] - 0.5).floor());
        if !(rx.abs() < 1e9 && ry.abs() < 1e9) {
            return None;
        }
        let (rx, ry) = (rx as isize, ry as isize);
        let mut bb = [isize::MAX, isize::MAX, isize::MIN, isize::MIN];
        for gy in -p.r[1]..=p.r[1] {
            for gx in -p.r[0]..=p.r[0] {
                let [fx, fy] = a.position(c, [gx.into(), gy.into()])?.map(|v| v - 0.5);
                let (x0, y0) = (fx.floor(), fy.floor());
                if !(x0.abs() < 1e9 && y0.abs() < 1e9) {
                    return None;
                }
                let (dx, dy) = (x0 as isize - rx, y0 as isize - ry);
                bb = [bb[0].min(dx), bb[1].min(dy), bb[2].max(dx + 1), bb[3].max(dy + 1)];
                off.push((dy * plane.w as isize + dx) * plane.ch as isize);
                w.push([(fx - x0) as f32, (fy - y0) as f32]);
            }
        }
        let base = (ry * plane.w as isize + rx) * plane.ch as isize;
        Some(Taps { off, w, base, bb: [bb[0] + rx, bb[1] + ry, bb[2] + rx, bb[3] + ry] })
    }

    /// The correlation at `c + (i, j)`, or `None` when a tap leaves the plane.
    fn ncc(&self, plane: &Plane, p: &Patch, i: isize, j: isize) -> Option<f64> {
        if self.bb[0] + i < 0 || self.bb[1] + j < 0 || self.bb[2] + i >= plane.w as isize || self.bb[3] + j >= plane.h as isize {
            return None;
        }
        let ch = p.ch;
        let row = plane.w * ch;
        let b = self.base + (j * plane.w as isize + i) * ch as isize;
        let d = &plane.data;
        let (mut s, mut s2, mut st) = (0.0f64, 0.0f64, 0.0f64);
        let mut k = 0;
        for (o, t) in self.off.iter().zip(&self.w) {
            let i00 = (b + o) as usize;
            let (i10, i01) = (i00 + ch, i00 + row);
            for cc in 0..ch {
                let top = d[i00 + cc] + (d[i10 + cc] - d[i00 + cc]) * t[0];
                let bot = d[i01 + cc] + (d[i01 + ch + cc] - d[i01 + cc]) * t[0];
                let x = (top + (bot - top) * t[1]) as f64;
                s += x;
                s2 += x * x;
                st += x * p.zm[k] as f64;
                k += 1;
            }
        }
        Some(correlation(p, s, s2, st))
    }
}

/// `ncc` of one template at integer offsets from a reference centre, through a [`Taps`] table
/// or a shared set of weights for the identity warp.
struct Scorer<'a> {
    plane: &'a Plane,
    p: &'a Patch,
    c: [f64; 2],
    a: Warp,
    taps: Option<Taps>,
    identity: Option<IdentityTaps>,
}

impl<'a> Scorer<'a> {
    fn new(plane: &'a Plane, p: &'a Patch, c: [f64; 2], a: Warp) -> Scorer<'a> {
        let is_identity = a == Warp::IDENTITY;
        let identity = (is_identity && a.footprint(c, p.r).is_some()).then(|| IdentityTaps::new(c));
        let taps = if is_identity { None } else { Taps::new(plane, p, c, a) };
        Scorer { plane, p, c, a, taps, identity }
    }

    /// The correlation at the reference centre plus `(i, j)` pixels.
    fn at(&self, i: i32, j: i32) -> f64 {
        let sample = if let Some(taps) = &self.identity {
            taps.ncc(self.plane, self.p, i as isize, j as isize)
        } else {
            self.taps.as_ref().and_then(|t| t.ncc(self.plane, self.p, i as isize, j as isize))
        };
        sample.unwrap_or_else(|| ncc(self.plane, self.p, [self.c[0] + i as f64, self.c[1] + j as f64], self.a))
    }
}

/// The largest pre-tracking blur (pixels), as the options command allows.
const MAX_BLUR: f64 = 100.0;

/// The pre-processed pixels around one point: a pyramid of a crop. Plane coordinates are image
/// pixels minus `origin`, divided by `2^level`.
struct Crop {
    origin: [f64; 2],
    levels: Vec<Plane>,
}

impl Crop {
    /// Crop image pixels `[c - ext, c + ext]` (image pixel coordinates), pre-processed.
    fn new(frame: &Frame, opts: &TrackOptions, c: [f64; 2], ext: [f64; 2], levels: usize) -> Crop {
        // A stored blur or search area past the frame adds only repeated edge pixels: both are
        // held to what the frame can use, so a few project numbers cannot size a huge crop.
        let sigma = opts.blur.clamp(0.0, MAX_BLUR) / 2.0;
        let ext = [ext[0].clamp(0.0, frame.img.width as f64), ext[1].clamp(0.0, frame.img.height as f64)];
        let margin = (sigma * 3.0).ceil() + 3.0 + if opts.enhance { 6.0 } else { 0.0 } + (1 << levels) as f64;
        let x0 = (c[0] - ext[0] - margin).floor();
        let y0 = (c[1] - ext[1] - margin).floor();
        let w = ((2.0 * (ext[0] + margin)).ceil() as usize + 2).max(4);
        let h = ((2.0 * (ext[1] + margin)).ceil() as usize + 2).max(4);
        let mut p = Plane::from_image(frame.img, opts.channel, x0 as i64, y0 as i64, w, h);
        if sigma > 0.05 {
            p = p.gaussian(sigma);
        }
        if opts.enhance {
            p = p.enhance();
        }
        let mut lv = vec![p];
        for _ in 0..levels {
            let d = lv.last().map(Plane::downsample).unwrap_or_default();
            lv.push(d);
        }
        Crop { origin: [x0, y0], levels: lv }
    }
    fn to_level(&self, p: [f64; 2], k: usize) -> [f64; 2] {
        let s = (1u32 << k) as f64;
        [(p[0] - self.origin[0]) / s, (p[1] - self.origin[1]) / s]
    }
    fn level_to_image(&self, p: [f64; 2], k: usize) -> [f64; 2] {
        let s = (1u32 << k) as f64;
        [p[0] * s + self.origin[0], p[1] * s + self.origin[1]]
    }
}

/// Largest distance (in top-level pixels, per axis) between the best coarse match and the
/// motion prediction for which the fine stage searches only ±1 pixel per level.
const SMALL_MOTION: f64 = 1.0;
/// Lowest coarse NCC score of the best match for which the fine stage may search only ±1.
const RELIABLE_SCORE: f64 = 0.8;

/// Per-point tracking state.
#[derive(Clone, Debug)]
struct PointState {
    spec: PointSpec,
    /// Current centre in image pixels.
    center: [f64; 2],
    /// Current patch warp in native pixels.
    shape: Warp,
    family: PatchWarp,
    velocity: [f64; 2],
    templates: Vec<Patch>,
    levels: usize,
}

fn half(v: [f64; 2]) -> [f64; 2] {
    [(v[0] / 2.0).max(1.0), (v[1] / 2.0).max(1.0)]
}

impl PointState {
    fn feature_r(&self) -> [i32; 2] {
        let h = half(self.spec.feature_size);
        [h[0].round().max(2.0) as i32, h[1].round().max(2.0) as i32]
    }
    fn level_r(&self, k: usize) -> [i32; 2] {
        let r = self.feature_r();
        let s = (1 << k) as f64;
        [((r[0] as f64 / s).ceil() as i32).max(2), ((r[1] as f64 / s).ceil() as i32).max(2)]
    }
    /// Search range around the predicted centre (pixels, per axis).
    fn range(&self) -> [f64; 2] {
        let f = half(self.spec.feature_size);
        let s = half(self.spec.search_size);
        [(s[0] - f[0]).max(2.0), (s[1] - f[1]).max(2.0)]
    }
    fn extent(&self) -> [f64; 2] {
        let mut ext = [0.0f64; 2];
        for k in 0..=self.levels {
            let scale = (1u32 << k) as f64;
            if let Some(points) = self.shape.at_scale(scale).footprint([0.0; 2], self.level_r(k)) {
                for [x, y] in points {
                    ext[0] = ext[0].max(x.abs() * scale);
                    ext[1] = ext[1].max(y.abs() * scale);
                }
            }
        }
        ext
    }

    fn new(spec: PointSpec, frame: &Frame, opts: &TrackOptions) -> PointState {
        let c = [spec.center[0] + frame.offset[0], spec.center[1] + frame.offset[1]];
        let mut st = PointState { spec, center: c, shape: Warp::IDENTITY, family: opts.patch_warp(), velocity: [0.0; 2], templates: vec![], levels: 0 };
        let range = st.range();
        let fr = st.feature_r();
        let mut l = 0;
        while l < 4 && range[0].min(range[1]) / (2u32 << l) as f64 >= 3.0 && (fr[0].min(fr[1]) as f64) / (2u32 << l) as f64 >= 3.0 {
            l += 1;
        }
        st.levels = l;
        st.resample(frame, opts);
        st
    }

    /// Re-sample every template with the accepted warp. Replace them only as a set.
    fn resample(&mut self, frame: &Frame, opts: &TrackOptions) -> bool {
        let crop = Crop::new(frame, opts, self.center, self.extent(), self.levels);
        let patches: Option<Vec<_>> = (0..=self.levels)
            .map(|k| {
                let shape = self.shape.at_scale((1u32 << k) as f64);
                Patch::sample(&crop.levels[k], crop.to_level(self.center, k), shape, self.level_r(k))
            })
            .collect();
        if let Some(patches) = patches {
            self.templates = patches;
            true
        } else {
            false
        }
    }

    fn step(&mut self, frame: &Frame, opts: &TrackOptions, prediction: Option<[f64; 2]>) -> PointResult {
        let prev = self.center;
        if self.templates.is_empty() {
            return self.result(prev, frame, 0.0, Status::Stopped, Refinement::NotRefined);
        }
        let family = opts.patch_warp();
        if self.family != family {
            self.family = family;
            self.shape = Warp::IDENTITY;
        }
        let predicted = match prediction {
            Some(p) => [p[0] + frame.offset[0], p[1] + frame.offset[1]],
            None if opts.predict => [prev[0] + self.velocity[0], prev[1] + self.velocity[1]],
            None => prev,
        };
        let sc = [predicted[0] + self.spec.search_offset[0], predicted[1] + self.spec.search_offset[1]];
        let range = self.range();
        let e = self.extent();
        let crop = Crop::new(frame, opts, sc, [range[0] + e[0], range[1] + e[1]], self.levels);
        let top = self.levels;
        // Coarse: exhaustive correlation over the search range at the top level.
        let s = (1u32 << top) as f64;
        let ctop = crop.to_level(sc, top);
        let (rx, ry) = ((range[0] / s).ceil() as i32, (range[1] / s).ceil() as i32);
        let plane = &crop.levels[top];
        let tpl = &self.templates[top];
        let scorer = Scorer::new(plane, tpl, ctop, self.shape.at_scale(s));
        let mut cands: Vec<(f64, [f64; 2])> = (-ry..=ry)
            .into_par_iter()
            .flat_map_iter(|j| {
                let scorer = &scorer;
                (-rx..=rx).map(move |i| {
                    let c = [ctop[0] + i as f64, ctop[1] + j as f64];
                    (scorer.at(i, j), c)
                })
            })
            .collect();
        // Best score first; ties (flat or repetitive regions) go to the candidate nearest the
        // prediction so featureless areas don't drift.
        let cp = crop.to_level(predicted, top);
        let d2 = |c: &[f64; 2]| (c[0] - cp[0]).powi(2) + (c[1] - cp[1]).powi(2);
        cands.retain(|(score, _)| score.is_finite());
        if cands.is_empty() {
            return self.result(prev, frame, 0.0, Status::Stopped, Refinement::NotRefined);
        }
        cands.sort_by(|a, b| if (a.0 - b.0).abs() < 1e-9 { d2(&a.1).total_cmp(&d2(&b.1)) } else { b.0.total_cmp(&a.0) });
        let mut seeds: Vec<(f64, [f64; 2])> = Vec::new();
        for &candidate in &cands {
            let (_, c) = candidate;
            if seeds.iter().all(|&(_, q)| (q[0] - c[0]).abs() > 1.5 || (q[1] - c[1]).abs() > 1.5) {
                seeds.push(candidate);
            }
            if seeds.len() == 3 {
                break;
            }
        }
        // Fine: refine each seed down the pyramid. A good motion prediction plus a reliable coarse
        // match only needs a 3 × 3 neighbourhood per level; otherwise keep 5 × 5.
        let near = cands[0].0 >= RELIABLE_SCORE && (seeds[0].1[0] - cp[0]).abs() <= SMALL_MOTION && (seeds[0].1[1] - cp[1]).abs() <= SMALL_MOTION;
        let rr = if near { 1 } else { 2 };
        let epsilon = if opts.epsilon_px.is_finite() && opts.epsilon_px > 0.0 { opts.epsilon_px } else { TrackOptions::default().epsilon_px };
        let mut shape = self.shape;
        let (mut conf, mut c) = cands[0];
        let mut refinement = Refinement::NotRefined;
        for k in (0..=top).rev() {
            let scale = (1u32 << k) as f64;
            let (plane, patch) = (&crop.levels[k], &self.templates[k]);
            let warp = shape.at_scale(scale);
            if k != top {
                // Search with the shape fixed, then refine only the strongest measured seed.
                for (score, center) in &mut seeds {
                    let seed = center.map(|v| v * 2.0);
                    let scorer = Scorer::new(plane, patch, seed, warp);
                    (*score, *center) = (scorer.at(0, 0), seed);
                    for j in -rr..=rr {
                        for i in -rr..=rr {
                            let candidate = scorer.at(i, j);
                            if candidate > *score + 1e-9 {
                                (*score, *center) = (candidate, [seed[0] + i as f64, seed[1] + j as f64]);
                            }
                        }
                    }
                }
            }
            let mut best = 0;
            for i in 1..seeds.len() {
                if seeds[i].0 > seeds[best].0 + 1e-9 {
                    best = i;
                }
            }
            (conf, c) = seeds[best];
            if !conf.is_finite() {
                return self.result(prev, frame, 0.0, Status::Stopped, Refinement::NotRefined);
            }
            if opts.subpixel && patch.ss >= 1e-6 {
                let mut grad = Grad::around(plane, c, warp, patch.r);
                let refined = lk_refine(plane, &mut grad, patch, c, warp, opts, epsilon / scale);
                let geometry_ok = |&(center, refined_warp, _): &([f64; 2], Warp, Refinement)| {
                    let native_warp = refined_warp.at_scale(1.0 / scale);
                    // The rounded template radius at a different level can have wider support.
                    let valid_at_all_levels = (0..=top).all(|i| native_warp.at_scale((1u32 << i) as f64).footprint([0.0; 2], self.level_r(i)).is_some());
                    let moved = (center[0] - c[0]).hypot(center[1] - c[1]);
                    let scale_ok =
                        !matches!(family, PatchWarp::Scale | PatchWarp::Similarity) || (0.75..=1.33).contains(&(refined_warp.scale() / warp.scale()));
                    valid_at_all_levels && moved <= 2.5 && scale_ok
                };
                let measure = |(center, refined_warp, end)| {
                    let measured = ncc(plane, patch, center, refined_warp);
                    (measured.is_finite() && measured + 0.02 >= conf).then_some((measured, center, refined_warp, end))
                };
                let mut exhausted = refined.is_some_and(|(_, _, end)| end == Refinement::Exhausted);
                let selected = if let Some(fit) = refined.filter(geometry_ok) {
                    measure(fit)
                } else if k == 0 && opts.warp.is_none() && opts.track_shape {
                    let translation = TrackOptions { warp: Some(PatchWarp::Translation), ..opts.clone() };
                    let retry = lk_refine(plane, &mut grad, patch, c, warp, &translation, epsilon);
                    exhausted |= retry.is_some_and(|(_, _, end)| end == Refinement::Exhausted);
                    retry.filter(geometry_ok).and_then(measure).or_else(|| measure((parabolic(plane, patch, c, warp), warp, Refinement::NotRefined)))
                } else if k == 0 && refined.is_none() {
                    measure((parabolic(plane, patch, c, warp), warp, Refinement::NotRefined))
                } else {
                    None
                };
                if k == 0 && exhausted {
                    refinement = Refinement::Exhausted;
                }
                if let Some((measured, center, refined_warp, end)) = selected {
                    (conf, c, shape) = (measured, center, refined_warp.at_scale(1.0 / scale));
                    seeds[best] = (conf, c);
                    if k == 0 && end == Refinement::Converged {
                        refinement = Refinement::Converged;
                    }
                }
            }
        }
        // A featureless template can't be matched: stay at the predicted position.
        if self.templates[0].ss < 1e-6 {
            (c, shape) = (crop.to_level(predicted, 0), self.shape);
            conf = ncc(&crop.levels[0], &self.templates[0], c, shape);
        }
        if !conf.is_finite() {
            return self.result(prev, frame, 0.0, Status::Stopped, refinement);
        }
        let confidence = (conf.max(0.0) * 100.0).min(100.0);
        let found = crop.level_to_image(c, 0);
        let low = confidence < opts.threshold;
        let mut status = Status::Tracked;
        if low {
            let rejected_refinement = if refinement == Refinement::Converged { Refinement::NotRefined } else { refinement };
            match opts.action {
                ConfidenceAction::Stop => {
                    return self.result(prev, frame, confidence, Status::Stopped, rejected_refinement);
                }
                ConfidenceAction::Extrapolate => {
                    self.center = predicted;
                    return self.result(predicted, frame, confidence, Status::Extrapolated, rejected_refinement);
                }
                ConfidenceAction::Continue => {}
                ConfidenceAction::Adapt => {}
            }
        }
        // Only confident matches predict the next search position.
        self.velocity = if low { [0.0; 2] } else { [found[0] - prev[0], found[1] - prev[1]] };
        self.center = found;
        self.shape = shape;
        if (opts.adapt_every_frame || (low && opts.action == ConfidenceAction::Adapt)) && self.resample(frame, opts) {
            status = Status::Adapted;
        }
        self.result(found, frame, confidence, status, refinement)
    }

    fn result(&self, c: [f64; 2], frame: &Frame, confidence: f64, status: Status, refinement: Refinement) -> PointResult {
        PointResult {
            center: [c[0] - frame.offset[0], c[1] - frame.offset[1]],
            confidence,
            rotation: self.shape.linear[1][0].atan2(self.shape.linear[0][0]).to_degrees(),
            scale: self.shape.scale(),
            status,
            refinement,
        }
    }
}

/// Sub-pixel peak from 1-D parabola fits of the correlation around `c`.
fn parabolic(plane: &Plane, p: &Patch, c: [f64; 2], a: Warp) -> [f64; 2] {
    let f = |dx: f64, dy: f64| ncc(plane, p, [c[0] + dx, c[1] + dy], a);
    let m = f(0.0, 0.0);
    let off = |l: f64, r: f64| {
        let d = l - 2.0 * m + r;
        if d.abs() < 1e-12 { 0.0 } else { (0.5 * (l - r) / d).clamp(-0.5, 0.5) }
    };
    [c[0] + off(f(-1.0, 0.0), f(1.0, 0.0)), c[1] + off(f(0.0, -1.0), f(0.0, 1.0))]
}

/// Level-0 gradients of a crop, computed only where `lk_refine` reads them: valid on the pixel
/// rectangle `valid` (x0, y0, x1, y1, inclusive) and zero elsewhere.
struct Grad {
    gx: Plane,
    gy: Plane,
    valid: [isize; 4],
}

impl Grad {
    /// Extra pixels around the first window of taps, for the drift of the refinement. A window that
    /// still runs out is replaced by the full gradients.
    const MARGIN: isize = 6;

    fn full(plane: &Plane) -> Grad {
        let (gx, gy) = plane.gradients();
        Grad { gx, gy, valid: [isize::MIN, isize::MIN, isize::MAX, isize::MAX] }
    }

    fn around(plane: &Plane, c: [f64; 2], a: Warp, r: [i32; 2]) -> Grad {
        let Some([x0, y0, x1, y1]) = Grad::taps(c, a, r) else {
            return Self::full(plane);
        };
        let m = Grad::MARGIN;
        let clip = |v: isize, hi: usize| v.clamp(0, (hi as isize - 1).max(0)) as usize;
        let rect = [clip(x0 - m, plane.w), clip(y0 - m, plane.h), clip(x1 + m, plane.w), clip(y1 + m, plane.h)];
        let (gx, gy) = plane.gradients_in(rect);
        Grad { gx, gy, valid: rect.map(|v| v as isize) }
    }

    /// Bilinear support bounds of the warped template.
    fn taps(c: [f64; 2], a: Warp, r: [i32; 2]) -> Option<[isize; 4]> {
        let mut bb = [isize::MAX, isize::MAX, isize::MIN, isize::MIN];
        for [x, y] in a.footprint(c, r)? {
            let (x, y) = ((x - 0.5).floor() as isize, (y - 0.5).floor() as isize);
            bb = [bb[0].min(x), bb[1].min(y), bb[2].max(x + 1), bb[3].max(y + 1)];
        }
        Some(bb)
    }

    fn covers(&self, c: [f64; 2], a: Warp, r: [i32; 2]) -> bool {
        Grad::taps(c, a, r).is_some_and(|t| t[0] >= self.valid[0] && t[1] >= self.valid[1] && t[2] <= self.valid[2] && t[3] <= self.valid[3])
    }
}

/// Forward-additive Lucas–Kanade alignment of one pyramid level. Minimises
/// Σ (I(c + warp(u)) − g T(u) − b)² with optional photometric gain and bias.
fn lk_refine(plane: &Plane, grad: &mut Grad, p: &Patch, c0: [f64; 2], a0: Warp, opts: &TrackOptions, epsilon: f64) -> Option<([f64; 2], Warp, Refinement)> {
    let family = opts.patch_warp();
    let adjust_luminance = opts.adjust_luminance;
    let mut footprint = a0.footprint(c0, p.r)?;
    let ch = p.ch;
    let (mut c, mut a) = (c0, a0);
    let mut g = 1.0f64;
    let mut b = 0.0;
    // Initial photometric estimate from means/variances.
    if adjust_luminance {
        let mut v = [0.0f32; 3];
        let (mut si, mut si2, mut st, mut st2, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut k = 0;
        for gy in -p.r[1]..=p.r[1] {
            for gx in -p.r[0]..=p.r[0] {
                let [x, y] = a.position(c, [gx.into(), gy.into()])?;
                plane.sample(x, y, &mut v);
                for cc in 0..ch {
                    let (i, t) = (v[cc] as f64, p.raw[k] as f64);
                    si += i;
                    si2 += i * i;
                    st += t;
                    st2 += t * t;
                    n += 1.0;
                    k += 1;
                }
            }
        }
        let (mi, mt) = (si / n, st / n);
        let (vi, vt) = ((si2 / n - mi * mi).max(0.0), (st2 / n - mt * mt).max(0.0));
        if vt > 1e-12 && vi > 1e-12 {
            g = (vi / vt).sqrt();
        }
        b = mi - g * mt;
    }
    let motion_params = family.motion_params();
    let np = motion_params + if adjust_luminance { 2 } else { 0 };
    let (mut v, mut vx, mut vy) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
    let mut end = Refinement::Exhausted;
    for _ in 0..opts.max_iter {
        if !grad.covers(c, a, p.r) {
            *grad = Grad::full(plane);
        }
        let (gxp, gyp) = (&grad.gx, &grad.gy);
        let mut h = [[0.0f64; 10]; 10];
        let mut rhs = [0.0f64; 10];
        let mut k = 0;
        for gy in -p.r[1]..=p.r[1] {
            for gx in -p.r[0]..=p.r[0] {
                let u = [gx.into(), gy.into()];
                let [x, y] = a.offset(u)?;
                let q = [c[0] + x, c[1] + y];
                let [ux, uy] = u.map(|v| v / a.denominator(u));
                plane.sample(q[0], q[1], &mut v);
                gxp.sample(q[0], q[1], &mut vx);
                gyp.sample(q[0], q[1], &mut vy);
                for cc in 0..ch {
                    let t = p.raw[k] as f64;
                    k += 1;
                    let (ix, iy) = (vx[cc] as f64, vy[cc] as f64);
                    let r = v[cc] as f64 - g * t - b;
                    let mut j = [0.0; 10];
                    j[..2].copy_from_slice(&[ix, iy]);
                    let angle = -ix * y + iy * x;
                    let log_scale = ix * x + iy * y;
                    match family {
                        PatchWarp::Translation => {}
                        PatchWarp::Rotation => j[2] = angle,
                        PatchWarp::Scale => j[2] = log_scale,
                        PatchWarp::Similarity => j[2..4].copy_from_slice(&[angle, log_scale]),
                        PatchWarp::Affine | PatchWarp::Projective => {
                            j[2..6].copy_from_slice(&[ix * ux, ix * uy, iy * ux, iy * uy]);
                            if family == PatchWarp::Projective {
                                j[6..8].copy_from_slice(&[-log_scale * ux, -log_scale * uy]);
                            }
                        }
                    }
                    if adjust_luminance {
                        j[motion_params] = -t;
                        j[motion_params + 1] = -1.0;
                    }
                    for m in 0..np {
                        rhs[m] -= j[m] * r;
                        for n in m..np {
                            h[m][n] += j[m] * j[n];
                        }
                    }
                }
            }
        }
        for m in 0..np {
            for n in 0..m {
                h[m][n] = h[n][m];
            }
            h[m][m] *= 1.0 + 1e-6;
            h[m][m] += 1e-9;
        }
        // Pad inactive parameters with unit diagonal entries for the shared fixed-size solver.
        for (i, row) in h.iter_mut().enumerate().skip(np) {
            row[i] = 1.0;
        }
        let d = solve::solve_linear(h, rhs)?;
        // Limit translation in one iteration to one pixel at this level.
        let step = d[0].hypot(d[1]).max(1.0);
        let d = d.map(|v| v / step);
        c[0] += d[0];
        c[1] += d[1];
        match family {
            PatchWarp::Translation => {}
            PatchWarp::Rotation | PatchWarp::Scale | PatchWarp::Similarity => {
                let (angle, log_scale) = match family {
                    PatchWarp::Rotation => (d[2], 0.0),
                    PatchWarp::Scale => (0.0, d[2]),
                    _ => (d[2], d[3]),
                };
                let (sin, cos) = angle.sin_cos();
                let [x, y] = [a.linear[0][0], a.linear[1][0]];
                let factor = log_scale.exp();
                a = Warp::similarity([factor * (cos * x - sin * y), factor * (sin * x + cos * y)]);
            }
            PatchWarp::Affine | PatchWarp::Projective => {
                for (coefficient, delta) in a.linear.iter_mut().flatten().zip(&d[2..6]) {
                    *coefficient += delta;
                }
                if family == PatchWarp::Projective {
                    a.perspective[0] += d[6];
                    a.perspective[1] += d[7];
                }
            }
        }
        if adjust_luminance {
            g += d[motion_params];
            b += d[motion_params + 1];
        }
        let next = a.footprint(c, p.r)?;
        let motion = next.iter().zip(footprint).map(|([x, y], [px, py])| (x - px).hypot(y - py)).fold(0.0, f64::max);
        footprint = next;
        if motion <= epsilon {
            end = Refinement::Converged;
            break;
        }
    }
    if !g.is_finite() || g <= 0.0 || !b.is_finite() {
        return None;
    }
    Some((c, a, end))
}

/// Tracks a set of points frame by frame (the points of one tracker).
#[derive(Clone, Debug)]
pub struct Tracker {
    pub opts: TrackOptions,
    points: Vec<PointState>,
}

impl Tracker {
    /// Start tracking `points` as they appear on `frame` (the start frame).
    pub fn new(opts: TrackOptions, points: &[PointSpec], frame: &Frame) -> Tracker {
        let pts = points.par_iter().map(|s| PointState::new(*s, frame, &opts)).collect();
        Tracker { opts, points: pts }
    }

    /// Track every point into the next frame (in either time direction).
    pub fn step(&mut self, frame: &Frame) -> Vec<PointResult> {
        self.step_with_predictions(frame, &[])
    }

    /// Track with optional predicted feature centres in layer pixels, in point order.
    /// A supplied centre replaces the velocity estimate before applying the point's search offset.
    /// Missing or non-finite entries use the configured internal prediction behavior.
    pub fn step_with_predictions(&mut self, frame: &Frame, predictions: &[Option<[f64; 2]>]) -> Vec<PointResult> {
        let opts = &self.opts;
        self.points
            .par_iter_mut()
            .enumerate()
            .map(|(i, p)| {
                let prediction = predictions.get(i).copied().flatten().filter(|c| c.iter().all(|v| v.is_finite()));
                p.step(frame, opts, prediction)
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

#[cfg(test)]
mod tests;
