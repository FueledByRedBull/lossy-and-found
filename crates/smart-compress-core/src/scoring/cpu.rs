use std::{
    ops::Deref,
    sync::{Arc, OnceLock},
};

use fast_ssim2::Ssimulacra2Reference;
use image::{DynamicImage, GenericImageView, RgbaImage};
use smart_compress_metrics::{MetricError, QualityScore, score_rgba};

use super::{
    GpuSsim2Reference, MetricTileRect, dimensions::bounded_metric_dimensions, select_metric_tiles,
};

#[derive(Debug, Default, Clone, Copy)]
pub struct CpuRayonBackend;

impl CpuRayonBackend {
    pub fn backend_id(&self) -> &'static str {
        "cpu-rayon"
    }

    pub fn score_candidate(
        &self,
        original: &DynamicImage,
        candidate: &DynamicImage,
        has_alpha: bool,
    ) -> Result<QualityScore, MetricError> {
        let dimensions = original.dimensions();
        score_rgba(
            &metric_level(original, dimensions),
            &metric_level(candidate, dimensions),
            has_alpha,
        )
    }

    /// Same score as `score_candidate`, against an original whose metric
    /// buffer is converted once and shared by every candidate.
    pub fn score_original(
        &self,
        original: &OriginalImage,
        candidate: &DynamicImage,
        has_alpha: bool,
    ) -> Result<QualityScore, MetricError> {
        score_rgba(
            original.metric_rgba(),
            &metric_level(candidate, original.dimensions()),
            has_alpha,
        )
    }
}

/// A decoded original plus its RGBA forms for the built-in metrics. Each is
/// converted on first use and shared by every candidate scored against it,
/// instead of being rebuilt, at full size, for each of them. The in-process
/// SSIMULACRA2 reference is built once, before the candidates, and kept here.
pub struct OriginalImage {
    image: DynamicImage,
    full: OnceLock<RgbaImage>,
    metric: OnceLock<RgbaImage>,
    metric_tiles: OnceLock<Vec<MetricTileRect>>,
    ssimulacra2: OnceLock<Vec<Ssimulacra2Reference>>,
    gpu_ssim2: OnceLock<Arc<GpuSsim2Reference>>,
}

impl From<DynamicImage> for OriginalImage {
    fn from(image: DynamicImage) -> Self {
        Self {
            image,
            full: OnceLock::new(),
            metric: OnceLock::new(),
            metric_tiles: OnceLock::new(),
            ssimulacra2: OnceLock::new(),
            gpu_ssim2: OnceLock::new(),
        }
    }
}

impl Deref for OriginalImage {
    type Target = DynamicImage;

    fn deref(&self) -> &DynamicImage {
        &self.image
    }
}

impl OriginalImage {
    pub fn full_rgba(&self) -> &RgbaImage {
        self.full.get_or_init(|| self.image.to_rgba8())
    }

    /// Deterministic metric tile plan for this image: a single full-frame rect
    /// at or below 16 MP, or up to 9 independent energy-stratified tiles above
    /// 16 MP.
    pub fn metric_tiles(&self) -> &[MetricTileRect] {
        self.metric_tiles
            .get_or_init(|| select_metric_tiles(&self.image))
    }

    pub fn is_tiled_metric(&self) -> bool {
        self.metric_tiles().len() > 1
    }

    pub fn ssimulacra2_references(&self) -> Option<&[Ssimulacra2Reference]> {
        self.ssimulacra2.get().map(Vec::as_slice)
    }

    pub fn set_ssimulacra2_references(&self, references: Vec<Ssimulacra2Reference>) {
        let _ = self.ssimulacra2.set(references);
    }

    pub fn gpu_ssim2_reference(&self) -> Option<&GpuSsim2Reference> {
        self.gpu_ssim2.get().map(Arc::as_ref)
    }

    pub fn set_gpu_ssim2_reference(&self, reference: Arc<GpuSsim2Reference>) {
        let _ = self.gpu_ssim2.set(reference);
    }

    /// The buffer candidates are compared against: the full one, or its
    /// reduction when the image is too large to score at full size.
    pub fn metric_rgba(&self) -> &RgbaImage {
        let dimensions = self.image.dimensions();
        if bounded_metric_dimensions(dimensions.0, dimensions.1) == dimensions {
            self.full_rgba()
        } else {
            self.metric
                .get_or_init(|| metric_level(&self.image, dimensions))
        }
    }
}

pub(super) fn check_dimensions(
    original: &DynamicImage,
    candidate: &DynamicImage,
) -> Result<(), MetricError> {
    if original.dimensions() != candidate.dimensions() {
        return Err(MetricError::DimensionMismatch {
            original: original.dimensions(),
            candidate: candidate.dimensions(),
        });
    }
    Ok(())
}

/// The RGBA buffer the built-in metrics compare for `image`: reduced to the
/// metric size of an original with `original_dimensions`, if that is smaller.
pub(super) fn metric_level(image: &DynamicImage, original_dimensions: (u32, u32)) -> RgbaImage {
    // Decoded channel values are taken as sRGB-relative ones, as they are;
    // `report::METRIC_COLOR_SPACE` names this policy.
    let (width, height) = original_dimensions;
    let (metric_width, metric_height) = bounded_metric_dimensions(width, height);
    if (metric_width, metric_height) == (width, height) {
        return image.to_rgba8();
    }
    // Downsample directly from native 8-bit layouts to avoid an ~800 MB
    // intermediate `to_rgba8()` allocation on 200 MP sources.
    match image {
        DynamicImage::ImageRgba8(rgba) => box_downsample(rgba, metric_width, metric_height),
        DynamicImage::ImageRgb8(rgb) => box_downsample_to_rgba::<3>(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            metric_width,
            metric_height,
        ),
        DynamicImage::ImageLuma8(luma) => box_downsample_to_rgba::<1>(
            luma.as_raw(),
            luma.width(),
            luma.height(),
            metric_width,
            metric_height,
        ),
        DynamicImage::ImageLumaA8(lumaa) => box_downsample_to_rgba::<2>(
            lumaa.as_raw(),
            lumaa.width(),
            lumaa.height(),
            metric_width,
            metric_height,
        ),
        _ => box_downsample(&image.to_rgba8(), metric_width, metric_height),
    }
}

/// The canonical metric downsample, shared by every backend: each output
/// pixel is the rounded mean of the source pixels in its footprint
/// `[floor(i * source / output), ceil((i + 1) * source / output))`, which is
/// never empty and never reaches past the image edge. The GPU transform
/// shader computes exactly this, so reduced levels match bit for bit.
pub(crate) fn box_downsample(source: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    let (source_width, source_height) = source.dimensions();
    if (source_width, source_height) == (width, height) || width == 0 || height == 0 {
        return source.clone();
    }
    box_downsample_to_rgba::<4>(source.as_raw(), source_width, source_height, width, height)
}

fn box_downsample_to_rgba<const CHANNELS: usize>(
    raw: &[u8],
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
) -> RgbaImage {
    use rayon::prelude::*;

    let span = |index: u32, source: u32, output: u32| {
        let start = (u64::from(index) * u64::from(source) / u64::from(output)) as usize;
        let end = ((u64::from(index) + 1) * u64::from(source)).div_ceil(u64::from(output)) as usize;
        (start, end.max(start + 1))
    };
    let columns = (0..width)
        .map(|x| span(x, source_width, width))
        .collect::<Vec<_>>();
    let stride = source_width as usize * CHANNELS;
    let mut reduced = vec![0_u8; width as usize * height as usize * 4];
    reduced
        .par_chunks_exact_mut(width as usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let (top, bottom) = span(y as u32, source_height, height);
            for (pixel, &(left, right)) in row.as_chunks_mut::<4>().0.iter_mut().zip(&columns) {
                let mut sums = [0_u64; CHANNELS];
                for line in raw[top * stride..bottom * stride].chunks_exact(stride) {
                    for source_pixel in line[left * CHANNELS..right * CHANNELS]
                        .as_chunks::<CHANNELS>()
                        .0
                    {
                        for (sum, &channel) in sums.iter_mut().zip(source_pixel) {
                            *sum += u64::from(channel);
                        }
                    }
                }
                let count = ((bottom - top) * (right - left)) as u64;
                let half = count / 2;
                let avg = |sum: u64| ((sum + half) / count) as u8;
                match CHANNELS {
                    4 => {
                        pixel[0] = avg(sums[0]);
                        pixel[1] = avg(sums[1]);
                        pixel[2] = avg(sums[2]);
                        pixel[3] = avg(sums[3]);
                    }
                    3 => {
                        pixel[0] = avg(sums[0]);
                        pixel[1] = avg(sums[1]);
                        pixel[2] = avg(sums[2]);
                        pixel[3] = 255;
                    }
                    2 => {
                        let l = avg(sums[0]);
                        pixel[0] = l;
                        pixel[1] = l;
                        pixel[2] = l;
                        pixel[3] = avg(sums[1]);
                    }
                    1 => {
                        let l = avg(sums[0]);
                        pixel[0] = l;
                        pixel[1] = l;
                        pixel[2] = l;
                        pixel[3] = 255;
                    }
                    _ => unreachable!(),
                }
            }
        });
    RgbaImage::from_raw(width, height, reduced).expect("reduced buffer matches its dimensions")
}
