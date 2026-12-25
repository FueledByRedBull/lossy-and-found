//! Continuous barrier-free multi-format R-D search engine.
//!
//! Unlike the staged search, every planned format runs concurrently without
//! round barriers, updating a shared `live_best` immediately whenever any
//! candidate passes and improves on the winner. Key accelerators:
//! - 15 ms lossless WebP crop gate for JPEG photos > 2 MP (preserving JXL
//!   lossless JPEG transcoding via `--lossless_jpeg=1`);
//! - 200 MP-safe 768x768 tile-mosaic `q0` warm-start for images > 16 MP;
//! - Fritsch–Carlson PCHIP / log-gap `ln(100 - s)` crossing estimation;
//! - Live monotonicity abort and dominated-candidate upper-bracket narrowing;
//! - Selective high-effort final polish (plus 10-bit AVIF polish on 8-bit
//!   opaque photos in Balanced and Exhaustive modes).

use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use image::{DynamicImage, GenericImageView};
use smart_compress_codecs::{
    Codec, EncodeHints, EncodeJob, EncoderSettings, MetadataPayload, cancellation_requested,
    run_process_threads, write_fast_png, write_pnm,
};

use super::{
    Optimizer,
    evaluate::record_candidate,
    guards::{TempUsageGuard, directory_bytes},
    inprocess,
    plan::{is_lossless_probe, lossless_gate},
    score::RemoveOnDrop,
    search::{BracketEnd, pchip_or_log_gap_crossing, two_point_crossing_t},
    stages::SearchContext,
    wait_stop_reason,
};
use crate::{
    candidate::{CandidateReport, CandidateStatus},
    config::SpeedPreset,
    decision::{AcceptedCandidate, DecisionPolicy},
    report::ImageReport,
    scoring::MetricTileRect,
};

/// Minimum pixel count for the fast lossless WebP crop gate.
const LOSSLESS_CROP_GATE_MIN_PIXELS: u64 = 2_000_000;
/// Minimum pixel count for the >16 MP tile-mosaic `q0` warm-start.
const WARM_START_MIN_PIXELS: u64 = 16_000_000;
/// Crop gate grid dimension (3x3 tiles of 256x256 px = 768x768 px).
const CROP_GRID: u32 = 3;
const CROP_TILE: u32 = 256;
/// Safety multiplier matching `LOSSLESS_GATE_MARGIN` in `plan.rs`.
const CROP_GATE_MARGIN: f64 = 3.0;
/// Non-monotonic file-size jitter tolerance (4%) for probe-effort aborts when
/// no separate polish pass follows.
const NON_MONOTONE_SIZE_MARGIN: f64 = 0.96;

/// Optimistic size factor applied to a codec's probe-effort size when deciding
/// whether final-effort (and optional 10-bit AVIF) polish can still beat
/// `live_best`. AVIF (speed 8->6 / 6->4 + 10-bit) and JXL (e3->e5 / e5->e7)
/// can drop 20–28% on noisy or grainy photos.
pub(super) fn polish_competitiveness_factor(
    codec: Codec,
    speed: SpeedPreset,
    wants_10bit_avif: bool,
) -> f64 {
    match (codec, speed, wants_10bit_avif) {
        (Codec::Avif, SpeedPreset::Exhaustive, true) => 0.70,
        (Codec::Avif, SpeedPreset::Balanced, true) => 0.72,
        (Codec::Avif, _, false) => 0.78,
        (Codec::Jxl, SpeedPreset::Exhaustive, _) => 0.78,
        (Codec::Jxl, SpeedPreset::Balanced, _) => 0.80,
        _ => 0.85,
    }
}

struct AdaptiveState {
    live_best: Mutex<Option<AcceptedCandidate>>,
    attempts: AtomicUsize,
    next_index: AtomicUsize,
    recorded: Mutex<Vec<CandidateReport>>,
    stop_reason: Mutex<Option<String>>,
    stopped: AtomicBool,
    active_codecs: AtomicUsize,
}

impl AdaptiveState {
    fn new(initial_codecs: usize) -> Self {
        Self {
            live_best: Mutex::new(None),
            attempts: AtomicUsize::new(0),
            next_index: AtomicUsize::new(0),
            recorded: Mutex::new(Vec::new()),
            stop_reason: Mutex::new(None),
            stopped: AtomicBool::new(false),
            active_codecs: AtomicUsize::new(initial_codecs.max(1)),
        }
    }

    fn live_best_snapshot(&self) -> Option<AcceptedCandidate> {
        self.live_best
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn set_stop(&self, reason: String) {
        self.stopped.store(true, Ordering::SeqCst);
        let mut slot = self
            .stop_reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(reason);
        }
    }

    fn should_stop(&self, optimizer: &Optimizer, ctx: &SearchContext<'_>) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            return true;
        }
        if cancellation_requested() {
            self.set_stop("cancelled".to_string());
            return true;
        }
        if let Some(limit) = optimizer.config.max_image_time
            && ctx.image_start.elapsed() >= limit
        {
            self.set_stop(format!("image wall-time budget of {limit:?} reached"));
            return true;
        }
        false
    }

    fn reserve_attempt(&self, optimizer: &Optimizer) -> bool {
        let Some(limit) = optimizer.config.max_candidate_attempts else {
            self.attempts.fetch_add(1, Ordering::Relaxed);
            return true;
        };
        let mut current = self.attempts.load(Ordering::Relaxed);
        loop {
            if current >= limit {
                self.set_stop(format!("candidate attempt budget of {limit} reached"));
                return false;
            }
            match self.attempts.compare_exchange_weak(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    fn record(&self, policy: &DecisionPolicy, candidate: CandidateReport) {
        if matches!(candidate.status, CandidateStatus::Accepted)
            && let (Some(size_bytes), Some(quality)) = (candidate.size_bytes, candidate.quality)
        {
            let mut best = self
                .live_best
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if policy.candidate_can_beat(size_bytes, best.as_ref(), candidate.codec) {
                *best = Some(AcceptedCandidate {
                    codec: candidate.codec,
                    size_bytes,
                    quality,
                });
            }
        }
        self.recorded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(candidate);
    }

    fn take_stop_reason(&self) -> Option<String> {
        self.stop_reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }
}

struct ActiveCodecGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveCodecGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether the 15 ms lossless WebP crop gate should skip a lossless candidate.
/// Always keeps `Codec::Jxl` lossless when `has_raw_jpeg_source` is true, since
/// `cjxl -d 0 --lossless_jpeg=1` transcodes JPEG entropy streams directly.
pub(super) fn crop_gate_skips(
    projected_bytes: f64,
    ceiling: Option<u64>,
    codec: Codec,
    has_raw_jpeg_source: bool,
) -> bool {
    let Some(ceiling) = ceiling else {
        return false;
    };
    if projected_bytes <= CROP_GATE_MARGIN * ceiling as f64 {
        return false;
    }
    !(codec == Codec::Jxl && has_raw_jpeg_source)
}

/// Builds a compact `768x768` warm-start mosaic centred inside the image's
/// energy-stratified `3x3` metric tiles so warm-start `q0` samples the same
/// high-detail regions as full-resolution scoring.
fn build_warm_start_mosaic(image: &DynamicImage, metric_tiles: &[MetricTileRect]) -> DynamicImage {
    if metric_tiles.len() != (CROP_GRID * CROP_GRID) as usize {
        return build_crop_mosaic(image, CROP_GRID, CROP_TILE);
    }
    let tile_w = CROP_TILE.min(metric_tiles[0].width);
    let tile_h = CROP_TILE.min(metric_tiles[0].height);
    let out_w = tile_w * CROP_GRID;
    let out_h = tile_h * CROP_GRID;
    let (img_w, _) = image.dimensions();

    if let DynamicImage::ImageRgb8(rgb) = image {
        let mut mosaic = vec![0_u8; out_w as usize * out_h as usize * 3];
        let src_raw = rgb.as_raw();
        let src_stride = img_w as usize * 3;
        let dst_stride = out_w as usize * 3;
        let copy_len = tile_w as usize * 3;
        for (idx, rect) in metric_tiles.iter().enumerate() {
            let row = idx as u32 / CROP_GRID;
            let col = idx as u32 % CROP_GRID;
            let src_x = (rect.x + (rect.width - tile_w) / 2) as usize * 3;
            let src_y = (rect.y + (rect.height - tile_h) / 2) as usize;
            let dst_x = (tile_w * col) as usize * 3;
            let dst_y = (tile_h * row) as usize;
            for dy in 0..tile_h as usize {
                let s = (src_y + dy) * src_stride + src_x;
                let d = (dst_y + dy) * dst_stride + dst_x;
                mosaic[d..d + copy_len].copy_from_slice(&src_raw[s..s + copy_len]);
            }
        }
        return DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(out_w, out_h, mosaic)
                .expect("warm-start mosaic RGB buffer matches dimensions"),
        );
    }

    let mut mosaic = image::RgbaImage::new(out_w, out_h);
    for (idx, rect) in metric_tiles.iter().enumerate() {
        let row = idx as u32 / CROP_GRID;
        let col = idx as u32 % CROP_GRID;
        let sub = image
            .crop_imm(
                rect.x + (rect.width - tile_w) / 2,
                rect.y + (rect.height - tile_h) / 2,
                tile_w,
                tile_h,
            )
            .to_rgba8();
        image::imageops::replace(
            &mut mosaic,
            &sub,
            i64::from(tile_w * col),
            i64::from(tile_h * row),
        );
    }
    if image.color().has_alpha() {
        DynamicImage::ImageRgba8(mosaic)
    } else {
        DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(mosaic).to_rgb8())
    }
}

/// Builds a compact mosaic of `grid x grid` centered tiles of up to `tile` px
/// per side cropped directly from `image` without resizing.
pub(super) fn build_crop_mosaic(image: &DynamicImage, grid: u32, tile: u32) -> DynamicImage {
    let (width, height) = image.dimensions();
    if width <= tile.saturating_mul(grid) && height <= tile.saturating_mul(grid) {
        return image.clone();
    }
    let cell_w = (width / grid).max(1);
    let cell_h = (height / grid).max(1);
    let tile_w = tile.min(cell_w);
    let tile_h = tile.min(cell_h);
    let out_w = tile_w * grid;
    let out_h = tile_h * grid;

    if let DynamicImage::ImageRgb8(rgb) = image {
        let mut mosaic = vec![0_u8; out_w as usize * out_h as usize * 3];
        let src_raw = rgb.as_raw();
        let src_stride = width as usize * 3;
        let dst_stride = out_w as usize * 3;
        let copy_len = tile_w as usize * 3;
        for row in 0..grid {
            for col in 0..grid {
                let src_x = (cell_w * col + (cell_w - tile_w) / 2) as usize * 3;
                let src_y = (cell_h * row + (cell_h - tile_h) / 2) as usize;
                let dst_x = (tile_w * col) as usize * 3;
                let dst_y = (tile_h * row) as usize;
                for dy in 0..tile_h as usize {
                    let s = (src_y + dy) * src_stride + src_x;
                    let d = (dst_y + dy) * dst_stride + dst_x;
                    mosaic[d..d + copy_len].copy_from_slice(&src_raw[s..s + copy_len]);
                }
            }
        }
        return DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(out_w, out_h, mosaic)
                .expect("crop mosaic RGB buffer matches dimensions"),
        );
    }

    let mut mosaic = image::RgbaImage::new(out_w, out_h);
    for row in 0..grid {
        for col in 0..grid {
            let sub = image
                .crop_imm(
                    cell_w * col + (cell_w - tile_w) / 2,
                    cell_h * row + (cell_h - tile_h) / 2,
                    tile_w,
                    tile_h,
                )
                .to_rgba8();
            image::imageops::replace(
                &mut mosaic,
                &sub,
                i64::from(tile_w * col),
                i64::from(tile_h * row),
            );
        }
    }
    if image.color().has_alpha() {
        DynamicImage::ImageRgba8(mosaic)
    } else {
        DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(mosaic).to_rgb8())
    }
}

fn prior_quality(codec: Codec, floor: f32) -> u8 {
    if floor >= 88.0 {
        match codec {
            Codec::Jpeg => 86,
            Codec::Webp => 90,
            Codec::Avif => 80,
            Codec::Jxl => 86,
            Codec::Png => 0,
        }
    } else if floor >= 76.0 {
        match codec {
            Codec::Jpeg => 70,
            Codec::Webp => 84,
            Codec::Avif => 66,
            Codec::Jxl => 76,
            Codec::Png => 0,
        }
    } else {
        match codec {
            Codec::Jpeg => 54,
            Codec::Webp => 70,
            Codec::Avif => 52,
            Codec::Jxl => 64,
            Codec::Png => 0,
        }
    }
}

fn prior_slope(codec: Codec) -> f32 {
    match codec {
        Codec::Jpeg => 0.63,
        Codec::Webp => 0.96,
        Codec::Avif => 0.60,
        Codec::Jxl => 0.61,
        Codec::Png => 1.0,
    }
}

fn codec_order(codec: Codec) -> usize {
    match codec {
        Codec::Jpeg => 0,
        Codec::Webp => 1,
        Codec::Avif => 2,
        Codec::Jxl => 3,
        Codec::Png => 4,
    }
}

fn settings_sort_key(settings: &EncoderSettings) -> (u8, u16, u16) {
    match settings {
        EncoderSettings::Lossless => (0, 0, 0),
        EncoderSettings::Palette { colors } => (1, *colors, 0),
        EncoderSettings::Quality { quality, effort } => {
            (2, u16::from(*quality), u16::from(*effort))
        }
    }
}

fn nearest_unseen(target: u8, lo: u8, hi: u8, seen: &HashSet<u8>) -> Option<u8> {
    if lo > hi {
        return None;
    }
    let clamped = target.clamp(lo, hi);
    if !seen.contains(&clamped) {
        return Some(clamped);
    }
    for delta in 1..=(hi - lo) {
        if let Some(down) = clamped.checked_sub(delta)
            && down >= lo
            && !seen.contains(&down)
        {
            return Some(down);
        }
        if let Some(up) = clamped.checked_add(delta)
            && up <= hi
            && !seen.contains(&up)
        {
            return Some(up);
        }
    }
    None
}

impl Optimizer {
    pub(super) fn run_adaptive(
        &self,
        ctx: &SearchContext<'_>,
        candidate_plan: Vec<(Codec, EncoderSettings)>,
        temp_usage: &mut TempUsageGuard,
        report: &mut ImageReport,
    ) -> Option<String> {
        let floor = ctx.policy.min_quality - self.config.quality_slack;
        let q_max = match self.config.speed {
            SpeedPreset::Fast => 90,
            SpeedPreset::Balanced => {
                if floor >= 88.0 {
                    95
                } else {
                    92
                }
            }
            SpeedPreset::Exhaustive => 96,
        };
        let max_probes = match self.config.speed {
            SpeedPreset::Fast => 3,
            SpeedPreset::Balanced => 6,
            SpeedPreset::Exhaustive => 9,
        };
        let tol = match self.config.speed {
            SpeedPreset::Fast => 1.2,
            SpeedPreset::Balanced => 0.35,
            SpeedPreset::Exhaustive => 0.12,
        };

        // Separate plan into lossless JPEG transcode, other lossless/palette,
        // and distinct lossy codecs.
        let mut jxl_lossless_jpeg: Option<(Codec, EncoderSettings)> = None;
        let mut other_lossless_and_palette: Vec<(Codec, EncoderSettings)> = Vec::new();
        let mut lossy_codecs: Vec<Codec> = Vec::new();
        for (codec, settings) in candidate_plan {
            match settings {
                EncoderSettings::Quality { .. } => {
                    if !lossy_codecs.contains(&codec) {
                        lossy_codecs.push(codec);
                    }
                }
                EncoderSettings::Lossless
                    if codec == Codec::Jxl && ctx.raw_jpeg_source.is_some() =>
                {
                    jxl_lossless_jpeg = Some((codec, settings));
                }
                _ => other_lossless_and_palette.push((codec, settings)),
            }
        }

        let state = AdaptiveState::new(lossy_codecs.len());

        // Step 0: 15 ms fast lossless WebP crop gate for JPEG photos > 2 MP.
        let crop_gate_triggered =
            self.run_lossless_crop_gate(ctx, &mut other_lossless_and_palette, &state);

        // Step 1: > 16 MP (including 200 MP) tile-mosaic q0 warm-start.
        let warm_starts = self.run_mosaic_warm_start(ctx, &lossy_codecs, floor, q_max, &state);

        // Step 2 & Step 3: Barrier-free parallel format workers.
        std::thread::scope(|scope| {
            // Fast path: `cjxl -d 0 --lossless_jpeg=1` sets a tight live_best
            // within ~250 ms for opaque JPEG inputs.
            if let Some((codec, settings)) = jxl_lossless_jpeg.clone() {
                let state = &state;
                scope.spawn(move || {
                    if state.should_stop(self, ctx) || !state.reserve_attempt(self) {
                        return;
                    }
                    if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                        state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                        return;
                    }
                    let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
                    let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
                    let live = state.live_best_snapshot();
                    let candidate = self.score_candidate_report(
                        ctx.request(idx, codec, settings.clone(), peers),
                        live.as_ref(),
                    );
                    if let Some(candidate) = candidate {
                        state.record(ctx.policy, candidate);
                    }
                });
            }

            // Remaining unskipped lossless and palette candidates.
            if !other_lossless_and_palette.is_empty() {
                let items = other_lossless_and_palette;
                let state = &state;
                scope.spawn(move || {
                    self.run_lossless_and_palette(ctx, items, crop_gate_triggered, state);
                });
            }

            // One independent concurrent state machine per planned lossy codec.
            for codec in lossy_codecs {
                let q0 = warm_starts
                    .get(&codec)
                    .copied()
                    .unwrap_or_else(|| prior_quality(codec, floor))
                    .clamp(1, q_max);
                let state = &state;
                scope.spawn(move || {
                    let _guard = ActiveCodecGuard(&state.active_codecs);
                    self.run_lossy_codec(ctx, codec, q0, q_max, max_probes, floor, tol, state);
                });
            }
        });

        let mut stop_reason = state.take_stop_reason();
        // Deterministic replay into report so `candidates`, `influence`, and
        // `best` never depend on thread scheduling order.
        let mut recorded = state
            .recorded
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        recorded.sort_by(|left, right| {
            codec_order(left.codec)
                .cmp(&codec_order(right.codec))
                .then_with(|| {
                    settings_sort_key(&left.settings).cmp(&settings_sort_key(&right.settings))
                })
                .then_with(|| left.path.cmp(&right.path))
        });
        let mut best: Option<AcceptedCandidate> = None;
        for candidate in recorded {
            record_candidate(ctx.policy, candidate, report, &mut best);
        }

        let temporary_bytes = directory_bytes(ctx.candidate_dir);
        report.temporary_bytes_current = temporary_bytes;
        report.temporary_bytes_peak = report.temporary_bytes_peak.max(temporary_bytes);
        if let Err(error) = temp_usage.set(temporary_bytes, self.config.max_run_temp_bytes)
            && stop_reason.is_none()
        {
            stop_reason = Some(format!("{error:#}"));
        }
        stop_reason
    }

    /// Runs a 15 ms lossless WebP crop check on JPEG photos > 2 MP. Returns
    /// `true` if pixel-lossless candidates were skipped as infeasible.
    fn run_lossless_crop_gate(
        &self,
        ctx: &SearchContext<'_>,
        other_lossless_and_palette: &mut Vec<(Codec, EncoderSettings)>,
        state: &AdaptiveState,
    ) -> bool {
        if state.should_stop(self, ctx)
            || !ctx.gated
            || ctx.source_pixels <= LOSSLESS_CROP_GATE_MIN_PIXELS
            || !ctx.is_photo
            || !other_lossless_and_palette
                .iter()
                .any(|(c, s)| is_lossless_probe(*c, s))
        {
            return false;
        }
        let Some(cwebp) = &self.backend.tools().cwebp.path else {
            return false;
        };
        let crop = build_warm_start_mosaic(ctx.original, ctx.original.metric_tiles());
        let crop_pixels = u64::from(crop.width()) * u64::from(crop.height());
        if crop_pixels == 0 {
            return false;
        }
        let crop_png = ctx.candidate_dir.join("_lossless-gate-crop.png");
        let crop_webp = ctx.candidate_dir.join("_lossless-gate-crop.webp");
        let _rm_png = RemoveOnDrop(&crop_png);
        let _rm_webp = RemoveOnDrop(&crop_webp);
        if write_fast_png(&crop, &crop_png, &MetadataPayload::default()).is_err() {
            return false;
        }
        let args = [
            OsString::from("-z"),
            OsString::from("3"),
            OsString::from("-mt"),
            crop_png.as_os_str().to_os_string(),
            OsString::from("-o"),
            crop_webp.as_os_str().to_os_string(),
        ];
        if run_process_threads(cwebp, &args, Duration::from_secs(10), 2).is_err() {
            return false;
        }
        let Ok(meta) = fs::metadata(&crop_webp) else {
            return false;
        };
        let projected = meta.len() as f64 * (ctx.source_pixels as f64 / crop_pixels as f64);
        let ceiling = ctx.policy.size_ceiling(None);
        let Some(ceil_bytes) = ceiling else {
            return false;
        };
        if !crop_gate_skips(
            projected,
            ceiling,
            Codec::Webp,
            ctx.raw_jpeg_source.is_some(),
        ) {
            return false;
        }
        let reason = format!(
            "cannot win: lossless WebP crop projects ~{} bytes, over {CROP_GATE_MARGIN:.1}x the {ceil_bytes} bytes ceiling",
            projected as u64
        );
        let mut kept = Vec::with_capacity(other_lossless_and_palette.len());
        for (codec, settings) in other_lossless_and_palette.drain(..) {
            if settings == EncoderSettings::Lossless
                && crop_gate_skips(projected, ceiling, codec, ctx.raw_jpeg_source.is_some())
            {
                state.record(
                    ctx.policy,
                    CandidateReport::unevaluated(codec, settings, reason.clone()),
                );
            } else {
                kept.push((codec, settings));
            }
        }
        *other_lossless_and_palette = kept;
        true
    }

    /// Runs 2 fast probes per planned lossy codec on a 768x768 tile mosaic for
    /// photos > 16 MP (including 200 MP). Never prunes any codec; only provides
    /// an accurate starting guess `q0` for full-resolution search.
    fn run_mosaic_warm_start(
        &self,
        ctx: &SearchContext<'_>,
        lossy_codecs: &[Codec],
        floor: f32,
        q_max: u8,
        state: &AdaptiveState,
    ) -> HashMap<Codec, u8> {
        let mut starts = HashMap::new();
        if state.should_stop(self, ctx)
            || ctx.source_pixels <= WARM_START_MIN_PIXELS
            || !self.scores_ssimulacra2(ctx.original.width(), ctx.original.height())
            || !self.ssimulacra2_in_process
            || !ctx.is_photo
            || ctx.has_alpha
            || lossy_codecs.is_empty()
        {
            return starts;
        }
        let crop = build_warm_start_mosaic(ctx.original, ctx.original.metric_tiles());
        if crop.width() < 8 || crop.height() < 8 {
            return starts;
        }
        let crop_png = ctx.candidate_dir.join("_warmstart-crop.png");
        let crop_pnm_ext = match crop {
            DynamicImage::ImageLuma8(_) => "pgm",
            DynamicImage::ImageRgb8(_) => "ppm",
            _ => "pam",
        };
        let crop_pnm = ctx
            .candidate_dir
            .join(format!("_warmstart-crop.{crop_pnm_ext}"));
        let _rm_png = RemoveOnDrop(&crop_png);
        let _rm_pnm = RemoveOnDrop(&crop_pnm);
        if write_fast_png(&crop, &crop_png, &MetadataPayload::default()).is_err() {
            return starts;
        }
        let has_pnm = write_pnm(&crop, &crop_pnm).is_ok();
        let Ok(crop_ref) = inprocess::build_reference(&crop) else {
            return starts;
        };
        let metadata = MetadataPayload::default();
        let hints = EncodeHints {
            pnm_source: has_pnm.then(|| crop_pnm.clone()),
            is_photo: true,
            ..EncodeHints::default()
        };

        let results: Mutex<Vec<(Codec, u8)>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for &codec in lossy_codecs {
                let crop = &crop;
                let crop_ref = &crop_ref;
                let crop_png = &crop_png;
                let metadata = &metadata;
                let hints = &hints;
                let results = &results;
                scope.spawn(move || {
                    if let Some(q0) = self.probe_codec_on_crop(
                        ctx, codec, crop, crop_ref, crop_png, metadata, hints, floor, q_max, state,
                    ) {
                        results
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push((codec, q0));
                    }
                });
            }
        });
        for (codec, q0) in results
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            starts.insert(codec, q0);
        }
        starts
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_codec_on_crop(
        &self,
        ctx: &SearchContext<'_>,
        codec: Codec,
        crop: &DynamicImage,
        crop_ref: &fast_ssim2::Ssimulacra2Reference,
        crop_png: &std::path::Path,
        metadata: &MetadataPayload,
        hints: &EncodeHints,
        floor: f32,
        q_max: u8,
        state: &AdaptiveState,
    ) -> Option<u8> {
        let effort = self.config.speed.probe_effort(codec);
        let eval_crop = |q: u8, tag: &str| -> Option<f32> {
            if state.should_stop(self, ctx) {
                return None;
            }
            let out_path = ctx.candidate_dir.join(format!(
                "_warmstart-{}-{tag}.{}",
                codec.name(),
                codec.extension()
            ));
            let _rm = RemoveOnDrop(&out_path);
            let artifact = self
                .backend
                .encode_with_hints(
                    EncodeJob {
                        codec,
                        settings: EncoderSettings::Quality { quality: q, effort },
                        normalized_png: crop_png,
                        original: crop,
                        output_path: &out_path,
                        timeout: Duration::from_secs(10),
                        has_alpha: false,
                        metadata,
                        threads: 2,
                    },
                    hints,
                )
                .ok()?;
            let decoded = self
                .decode_candidate(codec, &artifact.path, crop, false, false, 2)
                .ok()?;
            inprocess::score(crop_ref, &decoded.image).ok()
        };

        let q1 = prior_quality(codec, floor).clamp(1, q_max);
        let s1 = eval_crop(q1, "p1")?;
        if (s1 - floor).abs() <= 0.6 {
            return Some(q1);
        }
        let delta = ((floor - s1) / prior_slope(codec))
            .round()
            .clamp(-16.0, 16.0) as i16;
        let mut q2 = (i16::from(q1) + delta).clamp(1, i16::from(q_max)) as u8;
        if q2 == q1 {
            q2 = if s1 < floor {
                (q1 + 4).min(q_max)
            } else {
                q1.saturating_sub(4).max(1)
            };
        }
        if q2 == q1 {
            return Some(q1);
        }
        let Some(s2) = eval_crop(q2, "p2") else {
            return Some(q1);
        };
        let (lo_q, lo_s, hi_q, hi_s) = if q1 < q2 {
            (q1, s1, q2, s2)
        } else {
            (q2, s2, q1, s1)
        };
        let Some(t) = two_point_crossing_t(lo_s, hi_s, floor) else {
            return Some(q1);
        };
        let t = t.clamp(-0.6, 1.6);
        let est = f32::from(lo_q) + t * (f32::from(hi_q) - f32::from(lo_q));
        Some(est.round().clamp(1.0, f32::from(q_max)) as u8)
    }

    fn run_lossless_and_palette(
        &self,
        ctx: &SearchContext<'_>,
        mut items: Vec<(Codec, EncoderSettings)>,
        crop_gate_triggered: bool,
        state: &AdaptiveState,
    ) {
        let mut local_candidates: Vec<CandidateReport> = Vec::new();
        // If the crop gate did not skip lossless items on a gated JPEG source,
        // run WebP lossless first so the other lossless encoders can gate on it.
        let gate_on_full_webp = ctx.gated && !crop_gate_triggered;
        if gate_on_full_webp
            && let Some(pos) = items.iter().position(|(c, s)| is_lossless_probe(*c, s))
        {
            let (codec, settings) = items.remove(pos);
            if !state.should_stop(self, ctx) && state.reserve_attempt(self) {
                if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                    state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                    return;
                }
                let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
                let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
                let live = state.live_best_snapshot();
                if let Some(candidate) = self
                    .score_candidate_report(ctx.request(idx, codec, settings, peers), live.as_ref())
                {
                    local_candidates.push(candidate.clone());
                    state.record(ctx.policy, candidate);
                }
            }
        }

        for (codec, settings) in items {
            if state.should_stop(self, ctx) {
                break;
            }
            if gate_on_full_webp {
                let live = state.live_best_snapshot();
                if let Some(reason) = lossless_gate(
                    &local_candidates,
                    codec,
                    &settings,
                    ctx.policy,
                    live.as_ref(),
                ) {
                    state.record(
                        ctx.policy,
                        CandidateReport::unevaluated(codec, settings, reason),
                    );
                    continue;
                }
            }
            if !state.reserve_attempt(self) {
                break;
            }
            if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                break;
            }
            let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
            let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
            let live = state.live_best_snapshot();
            if let Some(candidate) =
                self.score_candidate_report(ctx.request(idx, codec, settings, peers), live.as_ref())
            {
                state.record(ctx.policy, candidate);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lossy_codec(
        &self,
        ctx: &SearchContext<'_>,
        codec: Codec,
        q0: u8,
        q_max: u8,
        max_probes: usize,
        floor: f32,
        tol: f32,
        state: &AdaptiveState,
    ) {
        let probe_effort = self.config.speed.probe_effort(codec);
        let final_effort = self.config.speed.effort(codec);
        let is_8bit =
            ctx.original.color().bytes_per_pixel() == ctx.original.color().channel_count();
        let wants_10bit_avif = codec == Codec::Avif
            && !ctx.has_alpha
            && ctx.is_photo
            && matches!(
                self.config.speed,
                SpeedPreset::Balanced | SpeedPreset::Exhaustive
            )
            && is_8bit
            && !self.config.gpu.required;
        let needs_polish = final_effort != probe_effort || wants_10bit_avif;
        let polish_factor =
            polish_competitiveness_factor(codec, self.config.speed, wants_10bit_avif);
        let mut points: Vec<(u8, f32)> = Vec::new();
        let mut seen: HashSet<u8> = HashSet::new();
        let mut low: Option<BracketEnd> = None;
        let mut high: Option<BracketEnd> = None;
        let mut dominated_above_low: u32 = 0;
        let mut best_pass: Option<(u8, u64, f32)> = None;
        let mut monotone_aborted = false;
        let mut non_monotonic = false;
        let mut q = q0.clamp(1, q_max);

        for _ in 0..max_probes {
            if state.should_stop(self, ctx) {
                return;
            }
            // Pre-encode lower-bound prune: higher q is unlikely to beat
            // live_best once even an optimistic margin on `low_size` loses.
            if let Some(low_end) = low
                && let Some(low_size) = low_end.size
                && let Some(best) = state.live_best_snapshot()
                && !ctx.policy.candidate_can_beat(
                    (low_size as f64 * NON_MONOTONE_SIZE_MARGIN) as u64,
                    Some(&best),
                    codec,
                )
            {
                let polish_can_beat = needs_polish && {
                    let optimistic = (low_size as f64 * polish_factor) as u64;
                    ctx.policy
                        .candidate_can_beat(optimistic, Some(&best), codec)
                };
                if !polish_can_beat {
                    monotone_aborted = true;
                }
                break;
            }
            if !seen.insert(q) || !state.reserve_attempt(self) {
                break;
            }
            if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                return;
            }
            let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
            let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
            let live = state.live_best_snapshot();
            let settings = EncoderSettings::Quality {
                quality: q,
                effort: probe_effort,
            };
            let Some(candidate) = self
                .score_candidate_report(ctx.request(idx, codec, settings, peers), live.as_ref())
            else {
                return;
            };
            let status = candidate.status.clone();
            let score = candidate.quality.map(|qual| qual.overall);
            let size = candidate.size_bytes;
            let failed_quality = candidate.failed_quality();
            state.record(ctx.policy, candidate);

            if let Some(s) = score {
                if points
                    .iter()
                    .any(|&(pq, ps)| (pq < q && s < ps - 0.1) || (pq > q && ps < s - 0.1))
                {
                    non_monotonic = true;
                }
                points.push((q, s));
            }
            match &status {
                CandidateStatus::Accepted => {
                    dominated_above_low = 0;
                    let end = BracketEnd {
                        quality: q,
                        score,
                        size,
                    };
                    if high.is_none_or(|h| q < h.quality) {
                        high = Some(end);
                    }
                    if low.is_some_and(|l| q <= l.quality) {
                        non_monotonic = true;
                        // Keep `low < high` valid instead of collapsing the bracket.
                        low = points
                            .iter()
                            .filter(|&&(pq, ps)| pq < q && ps < floor)
                            .max_by_key(|&&(pq, _)| pq)
                            .map(|&(pq, ps)| BracketEnd {
                                quality: pq,
                                score: Some(ps),
                                size: None,
                            });
                    }
                    if let (Some(sz), Some(s)) = (size, score)
                        && best_pass.is_none_or(|p| sz < p.1)
                    {
                        best_pass = Some((q, sz, s));
                    }
                }
                _ if failed_quality => {
                    let end = BracketEnd {
                        quality: q,
                        score,
                        size,
                    };
                    if high.is_some_and(|h| q >= h.quality) {
                        // Local non-monotonic dip above a passing/dominated quality:
                        // do not invert `low >= high` and terminate early.
                        non_monotonic = true;
                    } else if low.is_none_or(|l| q > l.quality) {
                        low = Some(end);
                        dominated_above_low = 0;
                    }
                    // Live monotonicity abort: if this failing q (with jitter/polish
                    // margin) is already too large to beat live_best, stop probing.
                    if high.is_none_or(|h| q < h.quality)
                        && let Some(sz) = size
                        && let Some(best) = state.live_best_snapshot()
                        && !ctx.policy.candidate_can_beat(
                            (sz as f64 * NON_MONOTONE_SIZE_MARGIN) as u64,
                            Some(&best),
                            codec,
                        )
                    {
                        let polish_can_beat = needs_polish && {
                            let optimistic = (sz as f64 * polish_factor) as u64;
                            ctx.policy
                                .candidate_can_beat(optimistic, Some(&best), codec)
                        };
                        if !polish_can_beat {
                            monotone_aborted = true;
                        }
                        break;
                    }
                }
                CandidateStatus::Rejected(_) => {
                    // Larger than original (unscored): narrows upper bracket.
                    if score.is_none()
                        && low.is_some_and(|l| q > l.quality)
                        && high.is_some_and(|h| q < h.quality)
                    {
                        dominated_above_low += 1;
                    }
                    let end = BracketEnd {
                        quality: q,
                        score: None,
                        size,
                    };
                    if high.is_none_or(|h| q < h.quality) {
                        high = Some(end);
                    }
                }
                CandidateStatus::Skipped(reason) if reason.starts_with("dominated") => {
                    // Dominated by live_best (unscored): proves q and higher cannot win.
                    if low.is_some_and(|l| q > l.quality) && high.is_some_and(|h| q < h.quality) {
                        dominated_above_low += 1;
                    }
                    let end = BracketEnd {
                        quality: q,
                        score: None,
                        size,
                    };
                    if high.is_none_or(|h| q < h.quality) {
                        high = Some(end);
                    }
                }
                CandidateStatus::Failed(_) | CandidateStatus::Skipped(_) => break,
            }

            // Convergence checks.
            if !non_monotonic
                && let Some((_, _, bp_score)) = best_pass
                && bp_score <= floor + tol
            {
                break;
            }
            if let (Some(l), Some(h)) = (low, high)
                && h.quality <= l.quality + 1
            {
                break;
            }
            if high.is_some_and(|h| h.quality <= 1) || low.is_some_and(|l| l.quality >= q_max) {
                break;
            }

            let next = match (low, high) {
                (Some(l), Some(h)) => {
                    if h.score.is_none()
                        && let Some(low_score) = l.score
                    {
                        let q_needed_unclamped =
                            f32::from(l.quality) + (floor - low_score) / prior_slope(codec);
                        if q_needed_unclamped >= f32::from(h.quality) {
                            if h.quality <= l.quality + 2 || dominated_above_low >= 2 {
                                break;
                            }
                            let mid = l.quality + (h.quality - l.quality) / 2;
                            nearest_unseen(mid, l.quality + 1, h.quality - 1, &seen)
                        } else {
                            let est = pchip_or_log_gap_crossing(&points, l, h, floor).round() as u8;
                            nearest_unseen(est, l.quality + 1, h.quality - 1, &seen)
                        }
                    } else {
                        let est = pchip_or_log_gap_crossing(&points, l, h, floor).round() as u8;
                        nearest_unseen(est, l.quality + 1, h.quality - 1, &seen)
                    }
                }
                (Some(l), None) => l.score.and_then(|s_lo| {
                    let step = ((floor - s_lo) / prior_slope(codec))
                        .round()
                        .clamp(4.0, 16.0) as u8;
                    let target = (l.quality + step).min(q_max);
                    nearest_unseen(target, (l.quality + 1).min(q_max), q_max, &seen)
                }),
                (None, Some(h)) => {
                    let target = if let Some(s_hi) = h.score {
                        let step = ((s_hi - floor) / prior_slope(codec))
                            .round()
                            .clamp(4.0, 18.0) as u8;
                        h.quality.saturating_sub(step).max(1)
                    } else {
                        h.quality.saturating_sub(14).max(1)
                    };
                    nearest_unseen(target, 1, h.quality.saturating_sub(1), &seen)
                }
                (None, None) => None,
            };
            let Some(next_q) = next else {
                break;
            };
            q = next_q;
        }

        if monotone_aborted || state.should_stop(self, ctx) {
            return;
        }

        // Targeted recovery probes when non-monotonicity occurred or when
        // cjpegli landed on q90 (4:4:4) without checking q89 (4:2:0).
        let mut recovery_qs: Vec<u8> = Vec::new();
        if let Some((bp_q, _, _)) = best_pass {
            if codec == Codec::Jpeg && ctx.is_photo && bp_q == 90 && !seen.contains(&89) {
                recovery_qs.push(89);
            }
            if non_monotonic {
                for delta in [1_u8, 2] {
                    let cand_q = bp_q.saturating_sub(delta);
                    if cand_q >= 1 && !seen.contains(&cand_q) && !recovery_qs.contains(&cand_q) {
                        recovery_qs.push(cand_q);
                    }
                }
            }
        }
        for rec_q in recovery_qs.into_iter().take(2) {
            if state.should_stop(self, ctx) || !seen.insert(rec_q) || !state.reserve_attempt(self) {
                break;
            }
            if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                return;
            }
            let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
            let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
            let live = state.live_best_snapshot();
            let settings = EncoderSettings::Quality {
                quality: rec_q,
                effort: probe_effort,
            };
            let Some(candidate) = self
                .score_candidate_report(ctx.request(idx, codec, settings, peers), live.as_ref())
            else {
                return;
            };
            let status = candidate.status.clone();
            let score = candidate.quality.map(|qual| qual.overall);
            let size = candidate.size_bytes;
            state.record(ctx.policy, candidate);
            if matches!(status, CandidateStatus::Accepted)
                && let (Some(sz), Some(s)) = (size, score)
                && best_pass.is_none_or(|p| sz < p.1)
            {
                best_pass = Some((rec_q, sz, s));
            }
        }

        if state.should_stop(self, ctx) {
            return;
        }

        // Step 3: Selective high-effort final polish (+ 10-bit AVIF polish).
        if !needs_polish {
            return;
        }
        let has_clue =
            best_pass.is_some() || high.is_some_and(|h| h.score.is_some()) || low.is_some();
        if !has_clue {
            return;
        }
        // Competitiveness gate: per-codec/speed/10-bit optimistic size margin.
        let probe_ref_size = best_pass.map(|p| p.1).or_else(|| low.and_then(|l| l.size));
        if let (Some(sz), Some(best)) = (probe_ref_size, state.live_best_snapshot()) {
            let optimistic = (sz as f64 * polish_factor) as u64;
            if !ctx
                .policy
                .candidate_can_beat(optimistic, Some(&best), codec)
            {
                return;
            }
        }

        let base_q = best_pass
            .map(|p| p.0)
            .or_else(|| high.filter(|h| h.score.is_some()).map(|h| h.quality))
            .or_else(|| low.map(|l| (l.quality + 1).min(q_max)))
            .unwrap_or(q0);
        let mut q_pol = if wants_10bit_avif {
            // 10-bit AVIF scores ~+1.4 SSIM2 higher at equal q, so -2 lands
            // right on the floor at ~8-10% smaller size.
            base_q.saturating_sub(2).max(1)
        } else {
            base_q
        };
        let mut polish_seen: HashSet<u8> = HashSet::new();
        let max_polish_evals = if self.config.speed == SpeedPreset::Exhaustive {
            3
        } else {
            2
        };

        for _ in 0..max_polish_evals {
            if state.should_stop(self, ctx)
                || !polish_seen.insert(q_pol)
                || !state.reserve_attempt(self)
            {
                break;
            }
            if let Err(ended) = self.wait_for_temp_room(ctx.image_deadline, ctx.waited) {
                state.set_stop(wait_stop_reason(ended, self.config.max_image_time));
                return;
            }
            let idx = state.next_index.fetch_add(1, Ordering::Relaxed);
            let peers = state.active_codecs.load(Ordering::Relaxed).max(1);
            let live = state.live_best_snapshot();
            let settings = EncoderSettings::Quality {
                quality: q_pol,
                effort: final_effort,
            };
            let Some(candidate) = self.score_candidate_report_with_10bit(
                ctx.request(idx, codec, settings, peers),
                live.as_ref(),
                wants_10bit_avif,
            ) else {
                return;
            };
            let status = candidate.status.clone();
            let score = candidate.quality.map(|qual| qual.overall);
            let size = candidate.size_bytes;
            let failed_quality = candidate.failed_quality();
            state.record(ctx.policy, candidate);

            if failed_quality && let Some(s) = score {
                if let Some(sz) = size
                    && let Some(best) = state.live_best_snapshot()
                    && !ctx.policy.candidate_can_beat(sz, Some(&best), codec)
                {
                    break;
                }
                let bump = ((floor - s) / 0.7).ceil().clamp(1.0, 4.0) as u8;
                let next = (q_pol + bump).min(q_max);
                if next > q_pol && !polish_seen.contains(&next) {
                    q_pol = next;
                    continue;
                }
                break;
            }
            if matches!(status, CandidateStatus::Accepted)
                && let Some(s) = score
                && s > floor + 1.2
            {
                let step = ((s - floor) / 0.9).floor().clamp(1.0, 3.0) as u8;
                let next = q_pol.saturating_sub(step).max(1);
                if next < q_pol && !polish_seen.contains(&next) {
                    q_pol = next;
                    continue;
                }
            }
            if score.is_none()
                && (matches!(status, CandidateStatus::Rejected(_))
                    || matches!(&status, CandidateStatus::Skipped(r) if r.starts_with("dominated")))
            {
                let step = if wants_10bit_avif { 4 } else { 2 };
                let next = q_pol.saturating_sub(step).max(1);
                if next < q_pol && !polish_seen.contains(&next) {
                    q_pol = next;
                    continue;
                }
            }
            break;
        }
    }
}
