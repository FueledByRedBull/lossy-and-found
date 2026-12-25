use std::{ffi::OsString, fs, path::Path};

use anyhow::{Context, Result, anyhow};
use rayon::prelude::*;
use smart_compress_codecs::run_process_threads;

use super::{Optimizer, work};
use crate::{
    candidate_probe::{probe_avif, read_prefix},
    config::AlphaPolicy,
    image_probe::{
        DecodedSource, ImageDecodeLimits, decode_source_with_limits, header_dimensions,
        validate_decoder_dimensions,
    },
    scoring::FULL_SIZE_METRIC_PIXELS,
};

impl Optimizer {
    pub(super) fn should_use_gpu_preprocess(&self, image: &image::DynamicImage) -> bool {
        self.config.gpu.enabled
            && self.config.gpu.prefer_gpu_preprocess
            && self.compute.as_ref().as_gpu().is_some()
            && image.width() as u64 * image.height() as u64 > FULL_SIZE_METRIC_PIXELS
    }

    /// Pixels in the source from its header alone, so memory can be reserved
    /// before the image is decoded. An unreadable header falls back to a guess
    /// from the file size; the decode will report what is wrong with the file.
    pub(super) fn source_pixels(&self, input: &Path, file_bytes: u64) -> u64 {
        let from_header = if input
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("avif"))
        {
            read_prefix(input)
                .and_then(|header| probe_avif(&header))
                .and_then(|header| header.dimensions)
        } else {
            header_dimensions(input, self.image_decode_limits())
        };
        from_header
            .map_or(file_bytes.saturating_mul(4), |(width, height)| {
                u64::from(width) * u64::from(height)
            })
            // Larger images are refused when they are decoded.
            .min(self.config.max_pixels)
    }

    pub(super) fn image_decode_limits(&self) -> ImageDecodeLimits {
        ImageDecodeLimits {
            max_input_bytes: self.config.max_input_bytes,
            max_pixels: self.config.max_pixels,
            max_width: self.config.max_width,
            max_height: self.config.max_height,
            max_decoded_bytes: self.config.max_decoded_bytes,
            max_metadata_bytes: self.config.max_metadata_bytes,
            max_bits_per_pixel: self.config.max_bits_per_pixel,
        }
    }

    /// Limits for files the pipeline wrote itself, such as a decoded candidate.
    /// The limit on input bytes is about the user's files, not these.
    pub(super) fn pipeline_decode_limits(&self) -> ImageDecodeLimits {
        ImageDecodeLimits {
            max_input_bytes: u64::MAX,
            ..self.image_decode_limits()
        }
    }

    pub(super) fn decode_input(&self, input: &Path) -> Result<DecodedSource> {
        if input
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("avif"))
        {
            let source_size = fs::metadata(input)
                .with_context(|| format!("reading AVIF source metadata {}", input.display()))?
                .len();
            anyhow::ensure!(
                source_size <= self.config.max_input_bytes,
                "input is {source_size} bytes, exceeding the configured {} byte limit",
                self.config.max_input_bytes
            );
            let header = read_prefix(input)
                .with_context(|| format!("reading AVIF header {}", input.display()))?;
            let probe = probe_avif(&header);
            anyhow::ensure!(
                !probe.as_ref().is_some_and(|probe| probe.animated),
                "animated AVIF is not supported; only still images are optimized"
            );
            // The header's size is checked before the decoder tool allocates it.
            let limits = self.image_decode_limits();
            if let Some((width, height)) = probe.as_ref().and_then(|probe| probe.dimensions) {
                validate_decoder_dimensions(width, height, limits)?;
                // At most 8 bits a sample unless the header says more, four samples a pixel.
                let wide = probe
                    .as_ref()
                    .and_then(|probe| probe.bit_depth)
                    .is_some_and(|bits| bits > 8);
                let decoded_bytes = u64::from(width) * u64::from(height) * if wide { 8 } else { 4 };
                anyhow::ensure!(
                    decoded_bytes <= limits.max_decoded_bytes,
                    "decoded image requires {decoded_bytes} bytes, exceeding the configured {} byte limit",
                    limits.max_decoded_bytes
                );
            }
            let tool = self
                .backend
                .tools()
                .avifdec
                .path
                .as_ref()
                .ok_or_else(|| anyhow!("avifdec is not available"))?;
            let temp = tempfile::tempdir().context("creating AVIF decode directory")?;
            let decoded_path = temp.path().join("source.png");
            let threads = self.config.workers.clamp(1, 4);
            let decode_pixels = probe
                .as_ref()
                .and_then(|probe| probe.dimensions)
                .map(|(width, height)| u64::from(width) * u64::from(height))
                .unwrap_or(0);
            let timeout = if decode_pixels > 0 {
                self.config.candidate_timeout_for_pixels(decode_pixels)
            } else {
                self.config.candidate_timeout()
            };
            run_process_threads(
                tool,
                &[
                    OsString::from("-j"),
                    OsString::from(threads.to_string()),
                    OsString::from("--png-compress"),
                    OsString::from("0"),
                    // The tool refuses what the configured limits refuse, not only its own.
                    OsString::from("--size-limit"),
                    OsString::from(self.config.max_pixels.min(u64::from(u32::MAX)).to_string()),
                    OsString::from("--dimension-limit"),
                    OsString::from(
                        self.config
                            .max_width
                            .max(self.config.max_height)
                            .to_string(),
                    ),
                    std::path::absolute(input)?.into_os_string(),
                    decoded_path.as_os_str().to_os_string(),
                ],
                timeout,
                threads,
            )?;
            let _unit = work(1)?;
            let mut decoded =
                decode_source_with_limits(&decoded_path, self.pipeline_decode_limits())
                    .context("decoding AVIF source through avifdec")?;
            decoded.metadata.format = Some("Avif".to_string());
            Ok(decoded)
        } else {
            let _unit = work(1)?;
            decode_source_with_limits(input, self.image_decode_limits())
        }
    }

    /// Returns the replacement image when the alpha policy changes the pixels.
    pub(super) fn apply_alpha_policy(
        &self,
        image: &image::DynamicImage,
    ) -> Result<Option<image::DynamicImage>> {
        if !image.color().has_alpha() {
            return Ok(None);
        }
        let deep = matches!(
            image.color(),
            image::ColorType::Rgba16 | image::ColorType::La16
        );
        match &self.config.alpha {
            AlphaPolicy::Preserve => Ok(None),
            AlphaPolicy::Auto => {
                let opaque = is_all_opaque(image);
                Ok(opaque.then(|| {
                    if deep {
                        image::DynamicImage::ImageRgb16(image.to_rgb16())
                    } else {
                        image::DynamicImage::ImageRgb8(image.to_rgb8())
                    }
                }))
            }
            AlphaPolicy::Flatten { background } => {
                let background = parse_hex_color(background)?;
                let blend = |channel: u64, background: u64, alpha: u64, max: u64| {
                    (channel * alpha + background * (max - alpha) + max / 2) / max
                };
                Ok(Some(if deep {
                    let mut flat = image.to_rgb16();
                    for (out, source) in flat.pixels_mut().zip(image.to_rgba16().pixels()) {
                        for channel in 0..3 {
                            out[channel] = blend(
                                u64::from(source[channel]),
                                u64::from(background[channel]) * 257,
                                u64::from(source[3]),
                                65_535,
                            ) as u16;
                        }
                    }
                    image::DynamicImage::ImageRgb16(flat)
                } else {
                    let mut flat = image.to_rgb8();
                    for (out, source) in flat.pixels_mut().zip(image.to_rgba8().pixels()) {
                        for channel in 0..3 {
                            out[channel] = blend(
                                u64::from(source[channel]),
                                u64::from(background[channel]),
                                u64::from(source[3]),
                                255,
                            ) as u8;
                        }
                    }
                    image::DynamicImage::ImageRgb8(flat)
                }))
            }
        }
    }
}

pub(super) fn external_tools_accept_input(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "jpg" | "jpeg" | "png"
            )
        })
        .unwrap_or(false)
}

fn channel_all_max<T: Copy + Eq + Sync>(
    raw: &[T],
    channels: usize,
    alpha_idx: usize,
    max: T,
) -> bool {
    const PIXELS_PER_CHUNK: usize = 16_384;
    let chunk_len = channels * PIXELS_PER_CHUNK;
    let chunks = raw.chunks_exact(chunk_len);
    let remainder = chunks.remainder();
    remainder
        .chunks_exact(channels)
        .all(|pixel| pixel[alpha_idx] == max)
        && raw.par_chunks_exact(chunk_len).all(|chunk| {
            chunk
                .chunks_exact(channels)
                .all(|pixel| pixel[alpha_idx] == max)
        })
}

fn is_all_opaque(image: &image::DynamicImage) -> bool {
    match image {
        image::DynamicImage::ImageRgba8(buf) => channel_all_max(buf.as_raw(), 4, 3, u8::MAX),
        image::DynamicImage::ImageLumaA8(buf) => channel_all_max(buf.as_raw(), 2, 1, u8::MAX),
        image::DynamicImage::ImageRgba16(buf) => channel_all_max(buf.as_raw(), 4, 3, u16::MAX),
        image::DynamicImage::ImageLumaA16(buf) => channel_all_max(buf.as_raw(), 2, 1, u16::MAX),
        _ => true,
    }
}

fn parse_hex_color(value: &str) -> Result<[u8; 3]> {
    let hex = value.trim().trim_start_matches('#');
    anyhow::ensure!(
        hex.len() == 6 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "background colour '{value}' is not in #rrggbb form"
    );
    let channel = |index: usize| u8::from_str_radix(&hex[index..index + 2], 16);
    Ok([channel(0)?, channel(2)?, channel(4)?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageBuffer, LumaA, Rgba};

    #[test]
    fn is_all_opaque_handles_8bit_and_16bit_without_widening() {
        let opaque_rgba8 = DynamicImage::ImageRgba8(ImageBuffer::from_pixel(
            200,
            100,
            Rgba([10, 20, 30, u8::MAX]),
        ));
        assert!(is_all_opaque(&opaque_rgba8));

        let mut trans_buf = ImageBuffer::from_pixel(200, 100, Rgba([10, 20, 30, u8::MAX]));
        trans_buf.put_pixel(199, 99, Rgba([10, 20, 30, 254]));
        assert!(!is_all_opaque(&DynamicImage::ImageRgba8(trans_buf)));

        let opaque_la8 =
            DynamicImage::ImageLumaA8(ImageBuffer::from_pixel(16, 16, LumaA([128, u8::MAX])));
        assert!(is_all_opaque(&opaque_la8));

        let mut trans_la8 = ImageBuffer::from_pixel(16, 16, LumaA([128, u8::MAX]));
        trans_la8.put_pixel(0, 0, LumaA([128, 0]));
        assert!(!is_all_opaque(&DynamicImage::ImageLumaA8(trans_la8)));

        let opaque_rgba16 = DynamicImage::ImageRgba16(ImageBuffer::from_pixel(
            16,
            16,
            Rgba([1000, 2000, 3000, u16::MAX]),
        ));
        assert!(is_all_opaque(&opaque_rgba16));

        let mut trans_rgba16 = ImageBuffer::from_pixel(16, 16, Rgba([1000, 2000, 3000, u16::MAX]));
        trans_rgba16.put_pixel(15, 15, Rgba([1000, 2000, 3000, u16::MAX - 1]));
        assert!(!is_all_opaque(&DynamicImage::ImageRgba16(trans_rgba16)));

        let opaque_la16 =
            DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(16, 16, LumaA([500, u16::MAX])));
        assert!(is_all_opaque(&opaque_la16));

        let mut trans_la16 = ImageBuffer::from_pixel(16, 16, LumaA([500, u16::MAX]));
        trans_la16.put_pixel(8, 8, LumaA([500, 123]));
        assert!(!is_all_opaque(&DynamicImage::ImageLumaA16(trans_la16)));
    }
}
