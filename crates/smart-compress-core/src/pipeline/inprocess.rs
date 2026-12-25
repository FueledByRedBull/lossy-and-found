//! SSIMULACRA2 computed in this process, against a reference kept for the life
//! of an image, on the same full-frame or independent tile layout that GPU and
//! external SSIMULACRA2 evaluate.

use anyhow::{Context, Result, anyhow};
use fast_ssim2::{PixelDescriptor, PixelSlice, Ssimulacra2Reference};
use image::{DynamicImage, GenericImageView};
use rayon::prelude::*;

use crate::scoring::{MetricTileRect, aggregate_tile_scores, extract_tile_image};

/// Names the scorer in the quality-cache signature. The version is the one
/// pinned in the workspace manifest; change them together.
pub(super) const SIGNATURE: &str = "inprocess-fast-ssim2-0.9.0";

/// The samples of one image or tile as the metric PNG would hold them: 8 or 16
/// bits a channel, with an alpha channel when the image has one.
///
/// Borrows the pixel buffer directly when the image is already `Rgb8` or
/// `Rgba8`, avoiding a full-frame clone per scored candidate.
struct MetricPixels<'a> {
    source: &'a DynamicImage,
    converted: Option<Vec<u8>>,
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
    descriptor: PixelDescriptor,
}

impl<'a> MetricPixels<'a> {
    fn new(image: &'a DynamicImage) -> Self {
        let (width, height) = image.dimensions();
        let (converted, bytes_per_pixel, descriptor) = match image {
            DynamicImage::ImageRgb8(_) => (None, 3, PixelDescriptor::RGB8_SRGB),
            DynamicImage::ImageRgba8(_) => (None, 4, PixelDescriptor::RGBA8_SRGB),
            other => {
                let color = other.color();
                let sixteen = color.bytes_per_pixel() > color.channel_count();
                let wide = |samples: Vec<u16>| -> Vec<u8> {
                    samples.into_iter().flat_map(u16::to_ne_bytes).collect()
                };
                match (color.has_alpha(), sixteen) {
                    (false, false) => (
                        Some(other.to_rgb8().into_raw()),
                        3,
                        PixelDescriptor::RGB8_SRGB,
                    ),
                    (true, false) => (
                        Some(other.to_rgba8().into_raw()),
                        4,
                        PixelDescriptor::RGBA8_SRGB,
                    ),
                    (false, true) => (
                        Some(wide(other.to_rgb16().into_raw())),
                        6,
                        PixelDescriptor::RGB16_SRGB,
                    ),
                    (true, true) => (
                        Some(wide(other.to_rgba16().into_raw())),
                        8,
                        PixelDescriptor::RGBA16_SRGB,
                    ),
                }
            }
        };
        Self {
            source: image,
            converted,
            width,
            height,
            bytes_per_pixel,
            descriptor,
        }
    }

    fn bytes(&self) -> &[u8] {
        if let Some(buf) = &self.converted {
            return buf.as_slice();
        }
        match self.source {
            DynamicImage::ImageRgb8(img) => img.as_raw(),
            DynamicImage::ImageRgba8(img) => img.as_raw(),
            _ => unreachable!("converted buffer is set for non-RGB8/RGBA8 images"),
        }
    }

    fn slice(&self) -> Result<PixelSlice<'_>> {
        PixelSlice::new(
            self.bytes(),
            self.width,
            self.height,
            self.width as usize * self.bytes_per_pixel,
            self.descriptor,
        )
        .map_err(|error| anyhow!("SSIMULACRA2 input: {error}"))
    }
}

pub(super) fn build_reference(original: &DynamicImage) -> Result<Ssimulacra2Reference> {
    Ssimulacra2Reference::new(&MetricPixels::new(original).slice()?)
        .context("building the SSIMULACRA2 reference")
}

pub(super) fn score(reference: &Ssimulacra2Reference, candidate: &DynamicImage) -> Result<f32> {
    reference
        .compare(&MetricPixels::new(candidate).slice()?)
        .map(|score| score as f32)
        .context("scoring with SSIMULACRA2")
}

/// Builds one reference for `<= 16 MP` images (zero-copy borrow) or one
/// independent reference per tile for `> 16 MP` images (zero cross-tile seams).
pub(super) fn build_tile_references(
    original: &DynamicImage,
    tiles: &[MetricTileRect],
) -> Result<Vec<Ssimulacra2Reference>> {
    if tiles.len() <= 1 {
        return Ok(vec![build_reference(original)?]);
    }
    tiles
        .par_iter()
        .map(|&rect| {
            let tile = extract_tile_image(original, rect);
            build_reference(&tile)
        })
        .collect()
}

/// Scores `candidate` independently on each tile against `references` and
/// aggregates with [`aggregate_tile_scores`] (exact parity with GPU & external).
pub(super) fn score_tiles(
    references: &[Ssimulacra2Reference],
    tiles: &[MetricTileRect],
    candidate: &DynamicImage,
) -> Result<f32> {
    anyhow::ensure!(
        references.len() == tiles.len() && !tiles.is_empty(),
        "SSIMULACRA2 tile reference mismatch: {} refs for {} tiles",
        references.len(),
        tiles.len()
    );
    if tiles.len() == 1 {
        return score(&references[0], candidate);
    }
    let tile_scores: Result<Vec<f64>> = references
        .par_iter()
        .zip(tiles.par_iter())
        .map(|(reference, &rect)| {
            let tile = extract_tile_image(candidate, rect);
            reference
                .compare(&MetricPixels::new(&tile).slice()?)
                .context("scoring tile with SSIMULACRA2")
        })
        .collect();
    Ok(aggregate_tile_scores(&tile_scores?) as f32)
}

#[cfg(test)]
mod tests {
    use image::{Luma, Rgb, Rgba};

    use super::*;
    use crate::scoring::select_metric_tiles;

    #[test]
    fn the_metric_pixels_keep_the_layout_the_metric_png_would_have() {
        let layout = |image: DynamicImage| {
            let pixels = MetricPixels::new(&image);
            (pixels.bytes_per_pixel, pixels.bytes().len())
        };
        let grey = DynamicImage::ImageLuma8(image::GrayImage::from_pixel(8, 8, Luma([9])));
        let rgb16 = DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(8, 8, Rgb([9; 3])));
        let rgba = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(8, 8, Rgba([9; 4])));
        assert_eq!(layout(grey), (3, 8 * 8 * 3));
        assert_eq!(layout(rgb16), (6, 8 * 8 * 6));
        assert_eq!(layout(rgba), (4, 8 * 8 * 4));
    }

    #[test]
    fn a_large_image_builds_nine_independent_tiles_instead_of_stitched_mosaic() {
        let large = DynamicImage::ImageRgb8(image::RgbImage::new(5000, 4000));
        let tiles = select_metric_tiles(&large);
        assert_eq!(tiles.len(), 9);
        assert!(tiles.iter().all(|t| t.width == 1024 && t.height == 1024));
    }
}
