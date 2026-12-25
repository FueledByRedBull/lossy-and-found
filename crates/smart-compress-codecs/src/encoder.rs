use std::{
    ffi::OsString,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow};
use image::{
    DynamicImage, ImageEncoder,
    codecs::{
        jpeg::JpegEncoder,
        png::{CompressionType, FilterType, PngEncoder},
    },
};
use tempfile::TempDir;

use crate::{
    budget::cancellation_requested,
    icc::{icc_color_space, icc_is_plain_srgb},
    process::{ProcessFailure, ProcessFailureKind, run_command, work_unit},
    tools::ToolInventory,
    types::{
        Codec, EncodeError, EncodeHints, EncodeJob, EncodedArtifact, EncoderSettings,
        MetadataPayload,
    },
};

pub struct EncoderBackend {
    tools: ToolInventory,
}

impl EncoderBackend {
    pub fn new(tools: ToolInventory) -> Self {
        Self { tools }
    }

    pub fn tools(&self) -> &ToolInventory {
        &self.tools
    }

    pub fn encode(&self, job: EncodeJob<'_>) -> Result<EncodedArtifact> {
        self.encode_with_hints(job, &EncodeHints::default())
    }

    pub fn encode_with_hints(
        &self,
        job: EncodeJob<'_>,
        hints: &EncodeHints,
    ) -> Result<EncodedArtifact> {
        if job.has_alpha && !job.codec.supports_alpha() {
            return Err(anyhow!(EncodeError::Failed {
                codec: job.codec,
                message: "codec cannot preserve alpha".to_string(),
            }));
        }

        match job.codec {
            Codec::Png => self.encode_png(job),
            Codec::Jpeg => self.encode_jpeg(job, hints),
            Codec::Webp => self.encode_webp(job),
            Codec::Avif => self.encode_avif(job, hints),
            Codec::Jxl => self.encode_jxl(job, hints),
        }
    }

    fn encode_png(&self, job: EncodeJob<'_>) -> Result<EncodedArtifact> {
        let start = Instant::now();
        if let EncoderSettings::Palette { colors } = job.settings {
            if !job.metadata.is_empty() {
                return Err(anyhow!(EncodeError::Declined(
                    "pngquant palette mode is skipped when metadata must be preserved".to_string()
                )));
            }
            let Some(path) = &self.tools.pngquant.path else {
                return Err(anyhow!(EncodeError::Unavailable(Codec::Png)));
            };
            let run = run_command(
                path,
                &[
                    OsString::from("--force"),
                    OsString::from("--skip-if-larger"),
                    OsString::from("--output"),
                    job.output_path.as_os_str().to_os_string(),
                    OsString::from(colors.to_string()),
                    job.normalized_png.as_os_str().to_os_string(),
                ],
                job.timeout,
                1,
            );
            // pngquant exits with 98 when the palette file would be larger than
            // the input (`--skip-if-larger`) and with 99 when it cannot reach
            // the quality asked for: it made no file, and that is its answer.
            if let Err(error) = run {
                return Err(match error.downcast_ref::<ProcessFailure>() {
                    Some(failure)
                        if failure.kind == ProcessFailureKind::Exit
                            && matches!(failure.exit_code, Some(98 | 99)) =>
                    {
                        anyhow!(EncodeError::Declined(format!(
                            "pngquant made no {colors}-colour file: {failure}"
                        )))
                    }
                    _ => error,
                });
            }
            return artifact(job, "pngquant", start.elapsed(), Vec::new());
        }

        let will_run_oxipng = job.metadata.is_empty()
            && self.tools.oxipng.enabled
            && self.tools.oxipng.path.is_some();
        {
            let _unit = work_unit(job.timeout)?;
            if will_run_oxipng {
                write_fast_png(job.original, job.output_path, job.metadata)?;
            } else {
                write_png(job.output_path, job.original, job.metadata)?;
            }
        }

        let mut warnings = Vec::new();
        if !job.metadata.is_empty() {
            warnings.push("oxipng skipped to preserve embedded metadata".to_string());
        } else if will_run_oxipng && let Some(path) = &self.tools.oxipng.path {
            let result = run_command(
                path,
                &[
                    OsString::from("-o"),
                    OsString::from("2"),
                    OsString::from("--strip"),
                    OsString::from("safe"),
                    OsString::from("--threads"),
                    OsString::from(job.threads.max(1).to_string()),
                    job.output_path.as_os_str().to_os_string(),
                ],
                job.timeout,
                job.threads,
            );
            if let Err(error) = result {
                warnings.push(format!("oxipng skipped: {error}"));
            }
        }

        artifact(job, "native-png+optional-oxipng", start.elapsed(), warnings)
    }

    fn encode_jpeg(&self, job: EncodeJob<'_>, hints: &EncodeHints) -> Result<EncodedArtifact> {
        check_max_dimension(job.codec, job.original)?;
        let EncoderSettings::Quality { quality, .. } = job.settings else {
            return Err(anyhow!("JPEG requires quality settings"));
        };

        let start = Instant::now();
        // cjpegli carries the ICC profile over from the normalized PNG (or via
        // `-x icc_pathname` for PNM input) but cannot attach EXIF, so retained
        // EXIF needs the native encoder.
        let mut warnings = Vec::new();
        if job.metadata.exif_metadata.is_none()
            && let Some(path) = &self.tools.cjpegli.path
        {
            let mut temp_meta: Option<TempDir> = None;
            let input_path = hints.pnm_source.as_deref().unwrap_or(job.normalized_png);
            let mut args = vec![
                input_path.as_os_str().to_os_string(),
                job.output_path.as_os_str().to_os_string(),
                OsString::from(format!("--quality={quality}")),
                OsString::from("--progressive_level=2"),
            ];
            if hints.is_photo && quality < 90 && job.original.color().has_color() {
                args.push(OsString::from("--chroma_subsampling=420"));
            }
            if hints.pnm_source.is_some()
                && let Some(icc_profile) = job.metadata.icc_profile.as_deref()
            {
                let dir = tempfile::tempdir()?;
                let icc_path = dir.path().join("profile.icc");
                fs::write(&icc_path, icc_profile)
                    .with_context(|| format!("writing {}", icc_path.display()))?;
                args.push(OsString::from("-x"));
                let mut hint = OsString::from("icc_pathname=");
                hint.push(icc_path.as_os_str());
                args.push(hint);
                temp_meta = Some(dir);
            }
            let run = run_command(path, &args, job.timeout, 1);
            drop(temp_meta);
            match run {
                Ok(()) => return artifact(job, "cjpegli", start.elapsed(), Vec::new()),
                Err(error) if cancellation_requested() => return Err(error),
                // cjpegli refuses inputs it cannot interpret, such as a
                // damaged colour profile; the built-in encoder still can.
                Err(error) => warnings.push(format!(
                    "cjpegli failed, used the built-in JPEG encoder: {error}"
                )),
            }
        }

        // The JPEG encoder emits tiny writes; unbuffered they dominate encode time.
        let unit = work_unit(job.timeout)?;
        let mut file = BufWriter::new(
            fs::File::create(job.output_path)
                .with_context(|| format!("creating {}", job.output_path.display()))?,
        );
        let mut encoder = JpegEncoder::new_with_quality(&mut file, quality);
        apply_metadata(&mut encoder, job.metadata)?;
        // A grey source stays single-channel so a grey ICC profile still fits
        // it. The buffers are passed concretely: through `DynamicImage` the
        // encoder always sees RGBA and writes three components.
        if job.original.color().has_color() {
            encoder.encode_image(&job.original.to_rgb8())
        } else {
            encoder.encode_image(&job.original.to_luma8())
        }
        .with_context(|| format!("encoding JPEG {}", job.output_path.display()))?;
        file.flush()
            .with_context(|| format!("flushing JPEG {}", job.output_path.display()))?;
        drop(file);
        drop(unit);
        let backend = if job.metadata.is_empty() {
            "native-jpeg"
        } else {
            "native-jpeg+metadata"
        };
        artifact(job, backend, start.elapsed(), warnings)
    }

    fn encode_webp(&self, job: EncodeJob<'_>) -> Result<EncodedArtifact> {
        check_max_dimension(job.codec, job.original)?;
        let Some(path) = &self.tools.cwebp.path else {
            return Err(anyhow!(EncodeError::Unavailable(Codec::Webp)));
        };

        let mut args = Vec::new();
        match job.settings {
            EncoderSettings::Lossless => {
                args.push(OsString::from("-z"));
                args.push(OsString::from("3"));
            }
            EncoderSettings::Quality { quality, effort } => {
                args.push(OsString::from("-q"));
                args.push(OsString::from(quality.to_string()));
                args.push(OsString::from("-m"));
                args.push(OsString::from(effort.to_string()));
                if effort >= 6 {
                    args.push(OsString::from("-af"));
                }
            }
            EncoderSettings::Palette { .. } => {
                return Err(anyhow!("WebP does not use palette settings"));
            }
        }
        if job.threads >= 2 {
            // Multithreading does not change the bitstream.
            args.push(OsString::from("-mt"));
        }
        args.push(job.normalized_png.as_os_str().to_os_string());
        args.push(OsString::from("-o"));
        args.push(job.output_path.as_os_str().to_os_string());

        let mut metadata = job.metadata.clone();
        let mut warnings = Vec::new();
        // WebP always stores colour, so a grey profile would no longer match.
        // Without it a viewer assumes sRGB, which is only the same picture when
        // the profile is plain sRGB.
        if let Some(profile) = metadata
            .icc_profile
            .as_deref()
            .filter(|profile| icc_color_space(profile).as_ref() == Some(b"GRAY"))
        {
            anyhow::ensure!(
                icc_is_plain_srgb(profile),
                "WebP stores colour only and cannot carry this grey ICC profile, which is not plain sRGB"
            );
            metadata.icc_profile = None;
            warnings.push("grey ICC profile not attached: WebP stores colour only".to_string());
        }
        let start = Instant::now();
        run_command(path, &args, job.timeout, job.threads.clamp(1, 2))?;
        if !metadata.is_empty() {
            self.attach_webp_metadata(job.output_path, &metadata, job.timeout)?;
        }
        artifact(job, "cwebp", start.elapsed(), warnings)
    }

    fn encode_avif(&self, job: EncodeJob<'_>, hints: &EncodeHints) -> Result<EncodedArtifact> {
        let Some(path) = &self.tools.avifenc.path else {
            return Err(anyhow!(EncodeError::Unavailable(Codec::Avif)));
        };

        let mut args = Vec::new();
        let is_lossless = matches!(job.settings, EncoderSettings::Lossless);
        match job.settings {
            EncoderSettings::Lossless => args.push(OsString::from("--lossless")),
            EncoderSettings::Quality { quality, effort } => {
                args.push(OsString::from("-q"));
                args.push(OsString::from(quality.to_string()));
                args.push(OsString::from("--speed"));
                args.push(OsString::from(effort.to_string()));
                // avifenc silently encodes PNG inputs as YUV 4:4:4 by default,
                // which is much slower and larger than 4:2:0 for photos.
                if !job.has_alpha {
                    if !job.original.color().has_color() {
                        args.push(OsString::from("-y"));
                        args.push(OsString::from("400"));
                    } else if hints.is_photo {
                        args.push(OsString::from("-y"));
                        args.push(OsString::from("420"));
                    }
                    let is_8bit = job.original.color().bytes_per_pixel()
                        == job.original.color().channel_count();
                    if hints.avif_10bit && is_8bit {
                        args.push(OsString::from("-d"));
                        args.push(OsString::from("10"));
                    }
                }
            }
            EncoderSettings::Palette { .. } => {
                return Err(anyhow!("AVIF does not use palette settings"));
            }
        }
        if hints.strip_exif_in_tool {
            args.push(OsString::from("--ignore-exif"));
            args.push(OsString::from("--ignore-xmp"));
        }
        if hints.strip_icc_in_tool {
            args.push(OsString::from("--ignore-icc"));
        }
        // One job produces a different bitstream than two or more, so stay
        // at two or above to keep results independent of the thread budget.
        args.push(OsString::from("-j"));
        args.push(OsString::from(job.threads.max(2).to_string()));
        let input_path = if !is_lossless && let Some(raw_jpg) = hints.raw_jpeg_source.as_deref() {
            raw_jpg
        } else {
            job.normalized_png
        };
        args.push(input_path.as_os_str().to_os_string());
        args.push(job.output_path.as_os_str().to_os_string());

        let start = Instant::now();
        run_command(path, &args, job.timeout, job.threads.max(2))?;
        artifact(job, "avifenc", start.elapsed(), Vec::new())
    }

    fn encode_jxl(&self, job: EncodeJob<'_>, hints: &EncodeHints) -> Result<EncodedArtifact> {
        let Some(path) = &self.tools.cjxl.path else {
            return Err(anyhow!(EncodeError::Unavailable(Codec::Jxl)));
        };

        let mut args = Vec::new();
        let mut temp_meta: Option<TempDir> = None;
        let input_path = match job.settings {
            EncoderSettings::Lossless => {
                // Without an explicit distance cjxl encodes lossily at d=1.
                args.push(OsString::from("-d"));
                args.push(OsString::from("0"));
                if let Some(raw_jpg) = hints.raw_jpeg_source.as_deref() {
                    args.push(OsString::from("--lossless_jpeg=1"));
                    if hints.strip_exif_in_tool {
                        args.push(OsString::from("--allow_jpeg_reconstruction=0"));
                        args.push(OsString::from("-x"));
                        args.push(OsString::from("strip=exif"));
                        args.push(OsString::from("-x"));
                        args.push(OsString::from("strip=xmp"));
                        args.push(OsString::from("-x"));
                        args.push(OsString::from("strip=jumbf"));
                    }
                    raw_jpg
                } else {
                    args.push(OsString::from("--lossless_jpeg=0"));
                    hints.pnm_source.as_deref().unwrap_or(job.normalized_png)
                }
            }
            EncoderSettings::Quality { quality, effort } => {
                args.push(OsString::from("-q"));
                args.push(OsString::from(quality.to_string()));
                args.push(OsString::from("-e"));
                args.push(OsString::from(effort.to_string()));
                args.push(OsString::from("--lossless_jpeg=0"));
                args.push(OsString::from("-m"));
                args.push(OsString::from("0"));
                hints.pnm_source.as_deref().unwrap_or(job.normalized_png)
            }
            EncoderSettings::Palette { .. } => {
                return Err(anyhow!("JXL does not use palette settings"));
            }
        };

        let using_pnm = hints
            .pnm_source
            .as_deref()
            .is_some_and(|pnm| pnm == input_path);
        if using_pnm && !job.metadata.is_empty() {
            let dir = tempfile::tempdir()?;
            if let Some(icc_profile) = job.metadata.icc_profile.as_deref() {
                let icc_path = dir.path().join("profile.icc");
                fs::write(&icc_path, icc_profile)
                    .with_context(|| format!("writing {}", icc_path.display()))?;
                args.push(OsString::from("-x"));
                let mut hint = OsString::from("icc_pathname=");
                hint.push(icc_path.as_os_str());
                args.push(hint);
            }
            if let Some(exif_metadata) = job.metadata.exif_metadata.as_deref() {
                let exif_path = dir.path().join("metadata.exif");
                fs::write(&exif_path, exif_metadata)
                    .with_context(|| format!("writing {}", exif_path.display()))?;
                args.push(OsString::from("-x"));
                let mut hint = OsString::from("exif=");
                hint.push(exif_path.as_os_str());
                args.push(hint);
            }
            temp_meta = Some(dir);
        }

        args.push(OsString::from(format!(
            "--num_threads={}",
            job.threads.max(1)
        )));
        args.push(input_path.as_os_str().to_os_string());
        args.push(job.output_path.as_os_str().to_os_string());

        let start = Instant::now();
        let run = run_command(path, &args, job.timeout, job.threads);
        drop(temp_meta);
        run?;
        artifact(job, "cjxl", start.elapsed(), Vec::new())
    }

    fn attach_webp_metadata(
        &self,
        output_path: &Path,
        metadata: &MetadataPayload,
        timeout: Duration,
    ) -> Result<()> {
        let Some(webpmux) = self.tools.webpmux.path.clone() else {
            anyhow::bail!("webpmux not found; cannot preserve WebP metadata safely");
        };

        let temp = tempfile::tempdir()?;
        let mut current = output_path.to_path_buf();
        let mut stage_index = 0_u8;

        if let Some(icc_profile) = &metadata.icc_profile {
            let icc_path = temp.path().join("profile.icc");
            fs::write(&icc_path, icc_profile)
                .with_context(|| format!("writing {}", icc_path.display()))?;
            stage_index += 1;
            let staged = temp.path().join(format!("stage-{stage_index}.webp"));
            run_command(
                &webpmux,
                &[
                    OsString::from("-set"),
                    OsString::from("icc"),
                    icc_path.as_os_str().to_os_string(),
                    current.as_os_str().to_os_string(),
                    OsString::from("-o"),
                    staged.as_os_str().to_os_string(),
                ],
                timeout,
                1,
            )?;
            current = staged;
        }

        if let Some(exif_metadata) = &metadata.exif_metadata {
            let exif_path = temp.path().join("metadata.exif");
            fs::write(&exif_path, exif_metadata)
                .with_context(|| format!("writing {}", exif_path.display()))?;
            stage_index += 1;
            let staged = temp.path().join(format!("stage-{stage_index}.webp"));
            run_command(
                &webpmux,
                &[
                    OsString::from("-set"),
                    OsString::from("exif"),
                    exif_path.as_os_str().to_os_string(),
                    current.as_os_str().to_os_string(),
                    OsString::from("-o"),
                    staged.as_os_str().to_os_string(),
                ],
                timeout,
                1,
            )?;
            current = staged;
        }

        // webpmux rejects multiple `-set` flags in one invocation, so ICC and
        // EXIF are applied in separate passes.
        if current != output_path && fs::rename(&current, output_path).is_err() {
            fs::copy(&current, output_path).with_context(|| {
                format!("copying WebP metadata output to {}", output_path.display())
            })?;
            let _ = fs::remove_file(&current);
        }
        Ok(())
    }
}

fn check_max_dimension(codec: Codec, image: &DynamicImage) -> Result<()> {
    if let Some(max) = codec.max_dimension() {
        let (width, height) = (image.width(), image.height());
        if width > max || height > max {
            return Err(anyhow!(EncodeError::Declined(format!(
                "{} supports at most {max} px per side; image is {width}x{height}",
                codec.name()
            ))));
        }
    }
    Ok(())
}

pub fn normalized_png(
    image: &DynamicImage,
    metadata: &MetadataPayload,
) -> Result<(TempDir, PathBuf)> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("normalized-input.png");
    write_png(&path, image, metadata)?;
    Ok((dir, path))
}

fn write_png(path: &Path, image: &DynamicImage, metadata: &MetadataPayload) -> Result<()> {
    let mut writer = BufWriter::new(
        fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    let mut encoder = PngEncoder::new(&mut writer);
    apply_metadata(&mut encoder, metadata)?;
    image
        .write_with_encoder(encoder)
        .with_context(|| format!("writing PNG {}", path.display()))?;
    writer
        .flush()
        .with_context(|| format!("flushing PNG {}", path.display()))
}

/// Writes a PNG with fast compression and no row filtering for short-lived
/// normalized inputs or files that `oxipng` will immediately recompress.
pub fn write_fast_png(image: &DynamicImage, path: &Path, metadata: &MetadataPayload) -> Result<()> {
    let mut writer = BufWriter::new(
        fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    let mut encoder =
        PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::NoFilter);
    apply_metadata(&mut encoder, metadata)?;
    image
        .write_with_encoder(encoder)
        .with_context(|| format!("writing fast PNG {}", path.display()))?;
    writer
        .flush()
        .with_context(|| format!("flushing fast PNG {}", path.display()))
}

/// Writes an uncompressed binary PNM/PAM file (`P5` for `Luma8`, `P6` for
/// `Rgb8`, and `P7` PAM for alpha or 16-bit formats) for fast tool input.
pub fn write_pnm(image: &DynamicImage, path: &Path) -> Result<()> {
    let mut writer = BufWriter::new(
        fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    let write_pam_header = |writer: &mut BufWriter<fs::File>,
                            width: u32,
                            height: u32,
                            depth: u8,
                            maxval: u32,
                            tupltype: &str|
     -> Result<()> {
        write!(
            writer,
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH {depth}\nMAXVAL {maxval}\nTUPLTYPE {tupltype}\nENDHDR\n"
        )
        .with_context(|| format!("writing PAM header {}", path.display()))
    };
    let write_u16_be =
        |writer: &mut BufWriter<fs::File>, width: u32, depth: u8, raw: &[u16]| -> Result<()> {
            let row_samples = width as usize * depth as usize;
            let mut row_bytes = vec![0_u8; row_samples * 2];
            for row in raw.chunks_exact(row_samples) {
                for (dst, &sample) in row_bytes.as_chunks_mut::<2>().0.iter_mut().zip(row.iter()) {
                    *dst = sample.to_be_bytes();
                }
                writer
                    .write_all(&row_bytes)
                    .with_context(|| format!("writing PAM row {}", path.display()))?;
            }
            Ok(())
        };

    match image {
        DynamicImage::ImageLuma8(buf) => {
            write!(writer, "P5\n{} {}\n255\n", buf.width(), buf.height())
                .with_context(|| format!("writing PGM header {}", path.display()))?;
            writer
                .write_all(buf.as_raw())
                .with_context(|| format!("writing PGM data {}", path.display()))?;
        }
        DynamicImage::ImageRgb8(buf) => {
            write!(writer, "P6\n{} {}\n255\n", buf.width(), buf.height())
                .with_context(|| format!("writing PPM header {}", path.display()))?;
            writer
                .write_all(buf.as_raw())
                .with_context(|| format!("writing PPM data {}", path.display()))?;
        }
        DynamicImage::ImageLumaA8(buf) => {
            write_pam_header(
                &mut writer,
                buf.width(),
                buf.height(),
                2,
                255,
                "GRAYSCALE_ALPHA",
            )?;
            writer
                .write_all(buf.as_raw())
                .with_context(|| format!("writing PAM data {}", path.display()))?;
        }
        DynamicImage::ImageRgba8(buf) => {
            write_pam_header(&mut writer, buf.width(), buf.height(), 4, 255, "RGB_ALPHA")?;
            writer
                .write_all(buf.as_raw())
                .with_context(|| format!("writing PAM data {}", path.display()))?;
        }
        DynamicImage::ImageLuma16(buf) => {
            write_pam_header(
                &mut writer,
                buf.width(),
                buf.height(),
                1,
                65_535,
                "GRAYSCALE",
            )?;
            write_u16_be(&mut writer, buf.width(), 1, buf.as_raw())?;
        }
        DynamicImage::ImageLumaA16(buf) => {
            write_pam_header(
                &mut writer,
                buf.width(),
                buf.height(),
                2,
                65_535,
                "GRAYSCALE_ALPHA",
            )?;
            write_u16_be(&mut writer, buf.width(), 2, buf.as_raw())?;
        }
        DynamicImage::ImageRgb16(buf) => {
            write_pam_header(&mut writer, buf.width(), buf.height(), 3, 65_535, "RGB")?;
            write_u16_be(&mut writer, buf.width(), 3, buf.as_raw())?;
        }
        DynamicImage::ImageRgba16(buf) => {
            write_pam_header(
                &mut writer,
                buf.width(),
                buf.height(),
                4,
                65_535,
                "RGB_ALPHA",
            )?;
            write_u16_be(&mut writer, buf.width(), 4, buf.as_raw())?;
        }
        other => {
            let buf = other.to_rgba16();
            write_pam_header(
                &mut writer,
                buf.width(),
                buf.height(),
                4,
                65_535,
                "RGB_ALPHA",
            )?;
            write_u16_be(&mut writer, buf.width(), 4, buf.as_raw())?;
        }
    }
    writer
        .flush()
        .with_context(|| format!("flushing PNM/PAM {}", path.display()))
}

fn apply_metadata<E: ImageEncoder>(encoder: &mut E, metadata: &MetadataPayload) -> Result<()> {
    if let Some(icc_profile) = &metadata.icc_profile {
        encoder
            .set_icc_profile(icc_profile.clone())
            .map_err(anyhow::Error::from)?;
    }
    if let Some(exif_metadata) = &metadata.exif_metadata {
        encoder
            .set_exif_metadata(exif_metadata.clone())
            .map_err(anyhow::Error::from)?;
    }
    Ok(())
}

fn artifact(
    job: EncodeJob<'_>,
    backend: &str,
    elapsed: Duration,
    warnings: Vec<String>,
) -> Result<EncodedArtifact> {
    let size_bytes = fs::metadata(job.output_path)
        .with_context(|| format!("reading metadata for {}", job.output_path.display()))?
        .len();
    Ok(EncodedArtifact {
        codec: job.codec,
        settings: job.settings,
        path: job.output_path.to_path_buf(),
        size_bytes,
        encode_ms: elapsed.as_millis() as u64,
        backend: backend.to_string(),
        warnings,
    })
}
