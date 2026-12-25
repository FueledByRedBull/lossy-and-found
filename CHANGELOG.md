# Changelog

All notable changes to `smart-compress` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-25

### Added

- GPU-accelerated SSIMULACRA2 scoring through `wgpu` compute shaders, with automatic fallback to in-process CPU scoring via `fast-ssim2`.
- Continuous adaptive multi-format search (`--search adaptive`, now the default), running formats concurrently against a shared best result without waiting on round barriers.
- Support for images up to 250 megapixels by default (`--max-pixels 250000000`), including per-codec dimension checks that skip formats whose format limits are smaller than the image (such as WebP above 16,383 px).
- Optional 10-bit AVIF polish on 8-bit opaque photographs in `balanced` and `exhaustive` speed modes.
- Lossless JPEG transcoding for JPEG XL candidates (`cjxl --lossless_jpeg=1`) when the source pixels are unmodified.
- Fast uncompressed PNM input for `cjpegli` and Y4M decoding for lossy opaque AVIF candidates.
- Streaming uploads, chunked file serving, downscaled thumbnail previews, keepalive pings, and controls for `--search`, `--metric`, and `--max-memory-bytes` in the local control panel.
- Prebuilt Windows x64 release archives (`smart-compress-v0.2.0-windows-x64.zip` with `SHA256SUMS.txt`), plus `-SkipBuild`, `-Clean`, and `-ExcludePngquant` flags in `tools/package-release.ps1`.
- Physical memory detection on Linux (`/proc/meminfo`) and macOS (`sysctl`).

### Changed

- `--metric auto` now selects GPU SSIMULACRA2 first and falls back to in-process CPU SSIMULACRA2, removing the need for the external `ssimulacra2` binary in normal runs. `--metric ssimulacra2` keeps using the external tool.
- `--search adaptive` replaces `staged` as the default search mode. `--search staged` and `--search predicted` remain available.
- Lossy colour AVIF encodes now use 4:2:0 chroma subsampling (`-y 420`) and greyscale encodes use `-y 400`, instead of defaulting to 4:4:4 from PNG inputs.
- Lossy JPEG encodes with `cjpegli` below quality 90 use 4:2:0 chroma subsampling for photographs.
- JPEG photos larger than 2 MP use a fast 768x768 lossless WebP crop gate instead of encoding a full-frame lossless WebP probe.
- Images larger than 16 MP are scored on up to nine independent full-resolution 1024 px tiles chosen by gradient energy inside each cell of a 3x3 grid (eliminating cross-tile pyramid and blur seam distortion), combined with a mean plus fourth-power error norm across GPU, CPU, and external SSIMULACRA2 (`score-v11`), and warm-started on those same tile locations before full-resolution encoding.
- Memory accounting above 16 MP separates full-resolution buffers from tile-resolution metric buffers (including alpha and alpha-edge checks), and per-candidate timeouts scale with pixel count.
- `gui.cmd` now prefers a prebuilt `dist\smart-compress-app.exe` before checking `target\release` or compiling from source.
- Tool discovery at startup runs in parallel alongside GPU adapter detection, and the candidate cache hashes artifacts in a single pass.

### Fixed

- Prevented a multi-image GPU deadlock caused by Rayon work-stealing re-entering a shared GPU scoring lock.
- Stopped plain sRGB ICC profiles and JUMBF metadata from carrying over into AVIF or JPEG XL outputs when `--metadata strip` is set.
- Fixed nested GPU and CPU memory reservations when scoring falls back from GPU to CPU.
- Fixed 10-bit AVIF polish failing under `--gpu-required` or logging misleading CPU fallback warnings.
- Fixed cache hash mismatches leaving stale files at the destination path.
- Fixed `NaN%` display on zero-byte files and outdated default quality floor hints in the control panel.
- Fixed `tools/package-release.ps1` nesting `docs/` when run into an existing output directory.
- Fixed near-100 log-gap interpolation skew, adaptive bracket collapse on non-monotonic quality curves (including the `cjpegli` q89/q90 4:2:0 switch), and overly aggressive polish pruning for 10-bit AVIF and JPEG XL effort jumps.

## [0.1.0] - 2026-10-13

### Added

- Initial pre-release command-line optimizer (`smart-compress`), Windows control panel (`smart-compress-app`), and end-to-end benchmark harness (`smart-compress-benchmark`).
- Multi-format search across JPEG (`cjpegli` or built-in), PNG (built-in, optional `oxipng`, optional `pngquant`), WebP (`cwebp`/`webpmux`), AVIF (`avifenc`/`avifdec`), and JPEG XL (`cjxl`/`djxl`).
- Perceptual SSIMULACRA2 gating, alpha and alpha-edge checks, colour-profile preservation, metadata policies (`keep`, `safe`, `strip`), atomic output writing, JSON/Markdown/text reports, resumable runs, and BLAKE3-verified caching.
