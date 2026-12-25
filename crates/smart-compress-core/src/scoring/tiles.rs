//! Energy-stratified independent tile planning and aggregation for >16 MP images.
//!
//! Images up to [`FULL_SIZE_METRIC_PIXELS`] (16 MP) are scored as a single full
//! tile. Larger images (up to 250 MP) are partitioned into an equal-sized grid
//! of cells (normally 3x3) and one full-resolution tile (up to 1024x1024) is
//! placed inside each cell at its highest-detail window (tie-breaking to cell
//! centre). Each tile is scored *independently*—never stitched into a single
//! buffer—so multi-scale pyramids and recursive Gaussian blurs never bleed
//! across artificial tile seams, while smooth regions in smooth cells remain
//! represented and busy regions in mixed cells are not missed.

use image::{DynamicImage, GenericImageView, GrayAlphaImage, GrayImage, RgbImage, RgbaImage};
use rayon::prelude::*;

use super::FULL_SIZE_METRIC_PIXELS;

/// Standard side length of an independent metric tile on >16 MP images.
pub const METRIC_TILE_SIDE: u32 = 1024;
/// Default spatial grid per axis on >16 MP images (3x3 = 9 tiles).
pub const METRIC_TILE_GRID: u32 = 3;
/// Stride in pixels for fast luminance gradient energy estimation.
const ENERGY_STRIDE: u32 = 16;

/// Full-resolution axis-aligned tile rectangle inside a source image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricTileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes deterministic, equal-sized metric tile rectangles for `image`.
///
/// - Images `<= 16 MP` (or smaller than 8 px on either side) return a single
///   rectangle covering the whole image.
/// - Images `> 16 MP` return up to 9 equal-sized full-resolution tiles (up to
///   `1024x1024` each, `<= 9.44 MP` total), placed inside each grid cell at the
///   candidate sub-window with maximum luminance gradient energy (tie-breaking
///   to the exact cell centre).
pub fn select_metric_tiles(image: &DynamicImage) -> Vec<MetricTileRect> {
    let (width, height) = image.dimensions();
    if width == 0
        || height == 0
        || width < 8
        || height < 8
        || u64::from(width) * u64::from(height) <= FULL_SIZE_METRIC_PIXELS
    {
        return vec![MetricTileRect {
            x: 0,
            y: 0,
            width,
            height,
        }];
    }

    let (grid_x, grid_y) = if width >= METRIC_TILE_GRID * 8 && height >= METRIC_TILE_GRID * 8 {
        (METRIC_TILE_GRID, METRIC_TILE_GRID)
    } else if height < METRIC_TILE_GRID * 8 && width >= 9 * 8 {
        (9, 1)
    } else if width < METRIC_TILE_GRID * 8 && height >= 9 * 8 {
        (1, 9)
    } else {
        let max_side = ((crate::memory::MOSAIC_METRIC_PIXELS as f64 / f64::from(height.min(width)))
            as u32)
            .max(8);
        let tw = width.min(max_side);
        let th = height.min(max_side);
        return vec![MetricTileRect {
            x: (width - tw) / 2,
            y: (height - th) / 2,
            width: tw,
            height: th,
        }];
    };

    let mut tile_w = METRIC_TILE_SIDE.min(width / grid_x).max(8);
    let mut tile_h = METRIC_TILE_SIDE.min(height / grid_y).max(8);
    let tile_count = u64::from(grid_x) * u64::from(grid_y);
    let max_tile_pixels = crate::memory::MOSAIC_METRIC_PIXELS / tile_count.max(1);
    while u64::from(tile_w) * u64::from(tile_h) > max_tile_pixels {
        if tile_w >= tile_h && tile_w > 8 {
            tile_w -= 1;
        } else if tile_h > 8 {
            tile_h -= 1;
        } else {
            break;
        }
    }

    let mut rects = Vec::with_capacity(tile_count as usize);
    for gy in 0..grid_y {
        let cell_y0 = (u64::from(gy) * u64::from(height) / u64::from(grid_y)) as u32;
        let cell_y1 = (u64::from(gy + 1) * u64::from(height) / u64::from(grid_y)) as u32;
        let max_y = cell_y1.saturating_sub(tile_h).max(cell_y0);
        let center_y = cell_y0 + (max_y - cell_y0) / 2;
        let cand_ys = candidate_offsets(cell_y0, center_y, max_y);

        for gx in 0..grid_x {
            let cell_x0 = (u64::from(gx) * u64::from(width) / u64::from(grid_x)) as u32;
            let cell_x1 = (u64::from(gx + 1) * u64::from(width) / u64::from(grid_x)) as u32;
            let max_x = cell_x1.saturating_sub(tile_w).max(cell_x0);
            let center_x = cell_x0 + (max_x - cell_x0) / 2;
            let cand_xs = candidate_offsets(cell_x0, center_x, max_x);

            let mut best_x = center_x;
            let mut best_y = center_y;
            let mut best_energy = window_gradient_energy(image, center_x, center_y, tile_w, tile_h);

            for &oy in &cand_ys {
                for &ox in &cand_xs {
                    if ox == center_x && oy == center_y {
                        continue;
                    }
                    let energy = window_gradient_energy(image, ox, oy, tile_w, tile_h);
                    if energy > best_energy {
                        best_energy = energy;
                        best_x = ox;
                        best_y = oy;
                    }
                }
            }

            rects.push(MetricTileRect {
                x: best_x,
                y: best_y,
                width: tile_w,
                height: tile_h,
            });
        }
    }

    rects
}

/// Up to 3 distinct candidate offsets inside `[lo, hi]`, starting with `center`.
fn candidate_offsets(lo: u32, center: u32, hi: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(3);
    out.push(center);
    if lo != center {
        out.push(lo);
    }
    if hi != center && hi != lo {
        out.push(hi);
    }
    out
}

/// Fast stride-sampled luminance gradient energy inside `(x0, y0, w, h)`.
fn window_gradient_energy(image: &DynamicImage, x0: u32, y0: u32, w: u32, h: u32) -> u64 {
    let stride = ENERGY_STRIDE.min(w.min(h).saturating_sub(1)).max(1);
    let y_end = y0 + h.saturating_sub(stride);
    let x_end = x0 + w.saturating_sub(stride);
    let img_w = image.width() as usize;

    match image {
        DynamicImage::ImageRgb8(rgb) => {
            let raw = rgb.as_raw();
            let row_bytes = img_w * 3;
            let mut sum = 0_u64;
            let mut y = y0 as usize;
            while y < y_end as usize {
                let row0 = y * row_bytes;
                let row1 = (y + stride as usize) * row_bytes;
                let mut x = x0 as usize;
                while x < x_end as usize {
                    let i0 = row0 + x * 3;
                    let ix = row0 + (x + stride as usize) * 3;
                    let iy = row1 + x * 3;
                    let l0 = rgb_luma(raw[i0], raw[i0 + 1], raw[i0 + 2]);
                    let lx = rgb_luma(raw[ix], raw[ix + 1], raw[ix + 2]);
                    let ly = rgb_luma(raw[iy], raw[iy + 1], raw[iy + 2]);
                    sum += u64::from(l0.abs_diff(lx)) + u64::from(l0.abs_diff(ly));
                    x += stride as usize;
                }
                y += stride as usize;
            }
            sum
        }
        DynamicImage::ImageRgba8(rgba) => {
            let raw = rgba.as_raw();
            let row_bytes = img_w * 4;
            let mut sum = 0_u64;
            let mut y = y0 as usize;
            while y < y_end as usize {
                let row0 = y * row_bytes;
                let row1 = (y + stride as usize) * row_bytes;
                let mut x = x0 as usize;
                while x < x_end as usize {
                    let i0 = row0 + x * 4;
                    let ix = row0 + (x + stride as usize) * 4;
                    let iy = row1 + x * 4;
                    let l0 = rgb_luma(raw[i0], raw[i0 + 1], raw[i0 + 2]);
                    let lx = rgb_luma(raw[ix], raw[ix + 1], raw[ix + 2]);
                    let ly = rgb_luma(raw[iy], raw[iy + 1], raw[iy + 2]);
                    let a0 = raw[i0 + 3];
                    let ax = raw[ix + 3];
                    let ay = raw[iy + 3];
                    sum += u64::from(l0.abs_diff(lx))
                        + u64::from(l0.abs_diff(ly))
                        + u64::from(a0.abs_diff(ax))
                        + u64::from(a0.abs_diff(ay));
                    x += stride as usize;
                }
                y += stride as usize;
            }
            sum
        }
        DynamicImage::ImageLuma8(luma) => {
            let raw = luma.as_raw();
            let mut sum = 0_u64;
            let mut y = y0 as usize;
            while y < y_end as usize {
                let row0 = y * img_w;
                let row1 = (y + stride as usize) * img_w;
                let mut x = x0 as usize;
                while x < x_end as usize {
                    let l0 = raw[row0 + x];
                    let lx = raw[row0 + x + stride as usize];
                    let ly = raw[row1 + x];
                    sum += u64::from(l0.abs_diff(lx)) + u64::from(l0.abs_diff(ly));
                    x += stride as usize;
                }
                y += stride as usize;
            }
            sum
        }
        DynamicImage::ImageLumaA8(lumaa) => {
            let raw = lumaa.as_raw();
            let row_bytes = img_w * 2;
            let mut sum = 0_u64;
            let mut y = y0 as usize;
            while y < y_end as usize {
                let row0 = y * row_bytes;
                let row1 = (y + stride as usize) * row_bytes;
                let mut x = x0 as usize;
                while x < x_end as usize {
                    let i0 = row0 + x * 2;
                    let ix = row0 + (x + stride as usize) * 2;
                    let iy = row1 + x * 2;
                    sum += u64::from(raw[i0].abs_diff(raw[ix]))
                        + u64::from(raw[i0].abs_diff(raw[iy]))
                        + u64::from(raw[i0 + 1].abs_diff(raw[ix + 1]))
                        + u64::from(raw[i0 + 1].abs_diff(raw[iy + 1]));
                    x += stride as usize;
                }
                y += stride as usize;
            }
            sum
        }
        other => {
            let mut sum = 0_u64;
            let mut y = y0;
            while y < y_end {
                let mut x = x0;
                while x < x_end {
                    let p0 = other.get_pixel(x, y);
                    let px = other.get_pixel(x + stride, y);
                    let py = other.get_pixel(x, y + stride);
                    let l0 = rgb_luma(p0[0], p0[1], p0[2]);
                    let lx = rgb_luma(px[0], px[1], px[2]);
                    let ly = rgb_luma(py[0], py[1], py[2]);
                    sum += u64::from(l0.abs_diff(lx)) + u64::from(l0.abs_diff(ly));
                    x += stride;
                }
                y += stride;
            }
            sum
        }
    }
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> u16 {
    // Rec. 709 integer approximation scaled by 256.
    54 * u16::from(r) + 183 * u16::from(g) + 19 * u16::from(b)
}

/// Extracts a single tile from `image`, preserving native 8-bit layouts without
/// converting the full frame.
pub fn extract_tile_image(image: &DynamicImage, rect: MetricTileRect) -> DynamicImage {
    let (img_w, img_h) = image.dimensions();
    if rect.x == 0 && rect.y == 0 && rect.width == img_w && rect.height == img_h {
        return image.clone();
    }
    let tw = rect.width as usize;
    let th = rect.height as usize;
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let full_w = img_w as usize;

    match image {
        DynamicImage::ImageRgb8(rgb) => {
            let src = rgb.as_raw();
            let mut dst = vec![0_u8; tw * th * 3];
            let src_stride = full_w * 3;
            let dst_stride = tw * 3;
            let x_off = x0 * 3;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                dst[d..d + dst_stride].copy_from_slice(&src[s..s + dst_stride]);
            }
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(rect.width, rect.height, dst).expect("tile RGB8 size"),
            )
        }
        DynamicImage::ImageRgba8(rgba) => {
            let src = rgba.as_raw();
            let mut dst = vec![0_u8; tw * th * 4];
            let src_stride = full_w * 4;
            let dst_stride = tw * 4;
            let x_off = x0 * 4;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                dst[d..d + dst_stride].copy_from_slice(&src[s..s + dst_stride]);
            }
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(rect.width, rect.height, dst).expect("tile RGBA8 size"),
            )
        }
        DynamicImage::ImageLuma8(luma) => {
            let src = luma.as_raw();
            let mut dst = vec![0_u8; tw * th];
            for dy in 0..th {
                let s = (y0 + dy) * full_w + x0;
                let d = dy * tw;
                dst[d..d + tw].copy_from_slice(&src[s..s + tw]);
            }
            DynamicImage::ImageLuma8(
                GrayImage::from_raw(rect.width, rect.height, dst).expect("tile Luma8 size"),
            )
        }
        DynamicImage::ImageLumaA8(lumaa) => {
            let src = lumaa.as_raw();
            let mut dst = vec![0_u8; tw * th * 2];
            let src_stride = full_w * 2;
            let dst_stride = tw * 2;
            let x_off = x0 * 2;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                dst[d..d + dst_stride].copy_from_slice(&src[s..s + dst_stride]);
            }
            DynamicImage::ImageLumaA8(
                GrayAlphaImage::from_raw(rect.width, rect.height, dst).expect("tile LumaA8 size"),
            )
        }
        other => other.crop_imm(rect.x, rect.y, rect.width, rect.height),
    }
}

/// Extracts a single tile directly as an [`RgbaImage`] without allocating a
/// full-frame RGBA conversion of `image`.
pub fn extract_tile_rgba_image(image: &DynamicImage, rect: MetricTileRect) -> RgbaImage {
    let mut buf = Vec::new();
    extract_single_tile_rgba(image, rect, &mut buf);
    RgbaImage::from_raw(rect.width, rect.height, buf).expect("tile RGBA8 buffer matches dimensions")
}

/// Packs all `tiles` contiguously as RGBA8 bytes (`tiles.len() * tile_w * tile_h * 4`)
/// for single-transfer GPU upload. Must be called outside any GPU lock because
/// multi-tile packing uses Rayon.
pub fn extract_tiles_rgba_into(image: &DynamicImage, tiles: &[MetricTileRect], out: &mut Vec<u8>) {
    if tiles.is_empty() {
        out.clear();
        return;
    }
    let tile_bytes = tiles[0].width as usize * tiles[0].height as usize * 4;
    let total_bytes = tile_bytes * tiles.len();
    if out.len() != total_bytes {
        out.resize(total_bytes, 255);
    }
    if tiles.len() == 1 {
        write_tile_rgba(image, tiles[0], &mut out[..tile_bytes]);
    } else {
        out.par_chunks_exact_mut(tile_bytes)
            .zip(tiles.par_iter())
            .for_each(|(dst, &rect)| write_tile_rgba(image, rect, dst));
    }
}

fn extract_single_tile_rgba(image: &DynamicImage, rect: MetricTileRect, dst: &mut Vec<u8>) {
    let len = rect.width as usize * rect.height as usize * 4;
    dst.resize(len, 255);
    write_tile_rgba(image, rect, dst);
}

fn write_tile_rgba(image: &DynamicImage, rect: MetricTileRect, dst: &mut [u8]) {
    let tw = rect.width as usize;
    let th = rect.height as usize;
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let full_w = image.width() as usize;

    match image {
        DynamicImage::ImageRgba8(rgba) => {
            let src = rgba.as_raw();
            let src_stride = full_w * 4;
            let dst_stride = tw * 4;
            let x_off = x0 * 4;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                dst[d..d + dst_stride].copy_from_slice(&src[s..s + dst_stride]);
            }
        }
        DynamicImage::ImageRgb8(rgb) => {
            let src = rgb.as_raw();
            let src_stride = full_w * 3;
            let dst_stride = tw * 4;
            let x_off = x0 * 3;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                let src_row = &src[s..s + tw * 3];
                let dst_row = &mut dst[d..d + dst_stride];
                for (dst_px, src_px) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_row.as_chunks::<3>().0)
                {
                    *dst_px = [src_px[0], src_px[1], src_px[2], 255];
                }
            }
        }
        DynamicImage::ImageLuma8(luma) => {
            let src = luma.as_raw();
            let dst_stride = tw * 4;
            for dy in 0..th {
                let s = (y0 + dy) * full_w + x0;
                let d = dy * dst_stride;
                let src_row = &src[s..s + tw];
                let dst_row = &mut dst[d..d + dst_stride];
                for (dst_px, &l) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row) {
                    *dst_px = [l, l, l, 255];
                }
            }
        }
        DynamicImage::ImageLumaA8(lumaa) => {
            let src = lumaa.as_raw();
            let src_stride = full_w * 2;
            let dst_stride = tw * 4;
            let x_off = x0 * 2;
            for dy in 0..th {
                let s = (y0 + dy) * src_stride + x_off;
                let d = dy * dst_stride;
                let src_row = &src[s..s + tw * 2];
                let dst_row = &mut dst[d..d + dst_stride];
                for (dst_px, src_px) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_row.as_chunks::<2>().0)
                {
                    let l = src_px[0];
                    *dst_px = [l, l, l, src_px[1]];
                }
            }
        }
        other => {
            let rgba = other
                .crop_imm(rect.x, rect.y, rect.width, rect.height)
                .to_rgba8();
            dst.copy_from_slice(rgba.as_raw());
        }
    }
}

/// Aggregates independent per-tile SSIMULACRA2 scores using a 50/50 blend of
/// mean error ($L_1$) and fourth-power error norm ($L_4$) on $(100 - s)_+$.
///
/// Properties:
/// - Exact identity for single-tile images (`scores.len() == 1`) and uniform
///   tile scores (`all(s == c) -> c`).
/// - Strictly monotone in every tile score, finite even when a tile scores
///   below zero, and penalizes localized degradation on busy tiles instead of
///   letting smooth sky/bokeh tiles mask it.
pub fn aggregate_tile_scores(scores: &[f64]) -> f64 {
    match scores {
        [] => 100.0,
        [single] => *single,
        many => {
            let n = many.len() as f64;
            let mut sum_e1 = 0.0_f64;
            let mut sum_e4 = 0.0_f64;
            for &s in many {
                let e = (100.0 - s).max(0.0);
                sum_e1 += e;
                let e2 = e * e;
                sum_e4 += e2 * e2;
            }
            let e1 = sum_e1 / n;
            let e4 = (sum_e4 / n).sqrt().sqrt();
            100.0 - 0.5 * (e1 + e4)
        }
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, Rgba};

    use super::*;

    #[test]
    fn small_images_use_single_full_frame_tile() {
        let small = DynamicImage::ImageRgb8(RgbImage::new(64, 48));
        let tiles = select_metric_tiles(&small);
        assert_eq!(
            tiles,
            vec![MetricTileRect {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
            }]
        );
    }

    #[test]
    fn flat_large_image_tie_breaks_to_centered_3x3_tiles() {
        let flat = DynamicImage::ImageRgb8(RgbImage::from_pixel(5000, 4000, Rgb([120, 130, 140])));
        let tiles = select_metric_tiles(&flat);
        assert_eq!(tiles.len(), 9);
        assert!(tiles.iter().all(|t| t.width == 1024 && t.height == 1024));
        // Top-left cell [0..1666, 0..1333] centered window:
        let expected_x = (5000 / 3 - 1024) / 2;
        let expected_y = (4000 / 3 - 1024) / 2;
        assert_eq!(tiles[0].x, expected_x);
        assert_eq!(tiles[0].y, expected_y);
    }

    #[test]
    fn energy_stratified_selection_snaps_onto_busy_patch_in_mixed_cell() {
        // 5100 x 3900 (> 16 MP): cell 0 spans [0..1700, 0..1300].
        // Paint high-frequency checkerboard in the top-left corner [0..600, 0..600]
        // while keeping the cell centre completely flat.
        let mut img = RgbImage::from_pixel(5100, 3900, Rgb([128, 128, 128]));
        for y in 0..600_u32 {
            for x in 0..600_u32 {
                let v = if ((x / 16) + (y / 16)) % 2 == 0 {
                    240
                } else {
                    16
                };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let tiles = select_metric_tiles(&DynamicImage::ImageRgb8(img));
        assert_eq!(tiles.len(), 9);
        assert_eq!(tiles[0].x, 0, "tile 0 should snap left onto busy corner");
        assert_eq!(tiles[0].y, 0, "tile 0 should snap up onto busy corner");
        // Smooth cells remain centered (full spatial coverage preserved).
        let cell_w = 5100 / 3;
        let cell_h = 3900 / 3;
        assert_eq!(tiles[4].x, cell_w + (cell_w - 1024) / 2);
        assert_eq!(tiles[4].y, cell_h + (cell_h - 1024) / 2);
    }

    #[test]
    fn aggregate_tile_scores_preserves_identity_and_penalizes_localized_damage() {
        assert_eq!(aggregate_tile_scores(&[84.5]), 84.5);
        assert!((aggregate_tile_scores(&[82.3; 9]) - 82.3).abs() < 1e-12);
        assert!((aggregate_tile_scores(&[100.0; 9]) - 100.0).abs() < 1e-12);

        // 8 clean sky tiles (92) + 1 degraded detail tile (74):
        // Arithmetic mean would be 90.0; L1+L4 blend must pull well below 90.0
        // without collapsing all the way to min (74.0).
        let mixed = aggregate_tile_scores(&[92.0, 92.0, 92.0, 92.0, 92.0, 92.0, 92.0, 92.0, 74.0]);
        assert!(mixed > 80.0 && mixed < 88.0, "unexpected aggregate {mixed}");

        // Handles negative SSIMULACRA2 scores smoothly and stays strictly monotone.
        let worse = aggregate_tile_scores(&[92.0, 92.0, 92.0, 92.0, 92.0, 92.0, 92.0, 92.0, -5.0]);
        assert!(worse.is_finite() && worse < mixed);
    }

    #[test]
    fn extract_tile_rgba_matches_source_pixels_without_full_conversion() {
        let img = DynamicImage::ImageRgba8(RgbaImage::from_fn(64, 64, |x, y| {
            Rgba([(x * 3) as u8, (y * 5) as u8, 42, ((x + y) % 256) as u8])
        }));
        let rect = MetricTileRect {
            x: 10,
            y: 12,
            width: 16,
            height: 20,
        };
        let tile = extract_tile_rgba_image(&img, rect);
        assert_eq!(tile.dimensions(), (16, 20));
        assert_eq!(*tile.get_pixel(0, 0), Rgba([30, 60, 42, 22]));
        assert_eq!(*tile.get_pixel(15, 19), Rgba([75, 155, 42, 56]));
    }
}
