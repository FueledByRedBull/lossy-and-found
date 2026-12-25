# Roadmap

What is still open in `smart-compress`, and what has been decided against. The
measurements behind these items are in [docs/benchmarking.md](docs/benchmarking.md);
behaviour that already exists is described in [docs/usage.md](docs/usage.md).
Nothing here is a commitment or a schedule.

## Design rules

The optimizer minimises output bytes subject to a quality floor, an alpha and
dimension policy, a colour and metadata policy, a compatibility preference, and
budgets for time, memory, temporary disk and CPU. These rules change only for a
reason that is measured:

- Never overwrite an original by default.
- Never generate a lossy candidate from another lossy candidate; every candidate
  is encoded from the decoded original pixels.
- Never silently strip required metadata, flatten transparency, ignore
  animation or change colour interpretation. Refuse with a reason instead.
- Use mature external encoders where they beat or are easier to maintain than a
  native integration. Do not write a new image codec.
- Promote a path to the default only when an end-to-end benchmark shows at least
  a 10% median gain with no material p95 regression and equivalent or better
  decisions.

## Open work

### Speed and scoring

- 10-bit GPU SSIMULACRA2 scoring: 10-bit AVIF polish candidates currently fall
  back to in-process CPU `fast-ssim2` (and are skipped under `--gpu-required`).
  Adding 10-bit upload support to the `wgpu` SSIMULACRA2 compute shaders would
  keep the entire pipeline on the GPU.
- Continuous floating-point distance (`-d`) search for `cjxl` and `cjpegli`
  instead of integer quality steps, to tighten rate-distortion convergence on
  high-detail photos.
- Hardware AV1 encoding (for example AMF or NVENC through ffmpeg) has not been
  evaluated against software `libaom`, so no hardware encoder is used.
- Images above 16 MP are scored on a 3x3 mosaic of full-resolution 1024 px
  samples; a small high-detail region between the sampled tiles can still be
  missed.

### Quality of results

- An opt-in mode that clears RGB values hidden under fully transparent pixels.
  Today those values are ignored by the built-in score but still reach the
  encoders unchanged, where they can cost bytes.

### Colour

- Not covered: EXIF colour-space flags in untagged JPEGs, HDR gain maps, and
  rendering intent. Profile carriage is pinned by tests against the tool
  versions that `tools/fetch-tools.ps1` installs and is not re-checked at run
  time.
- No colour conversion and no wide-gamut or HDR output. Sources that cannot be
  carried unchanged are refused with a reason.

### Code

- Add a keyed check to the score cache. Cached files are verified by BLAKE3
  hash, but someone who can write to the cache folder and recompute hashes
  could alter a stored score.

### Platforms and distribution

- Windows is the only tested and packaged platform. Process-tree termination,
  the Ctrl+C handler, the control-panel window, and native file dialogs are
  Windows-only, and `tools/fetch-tools.ps1` downloads Windows builds. Linux and
  macOS have physical-memory detection implemented, but have no CI or prebuilt
  packages yet. See [Platform notes](docs/usage.md#platform-notes).

## Not pursued

- Built-in PSNR GPU micro-tuning (extra buffer pools or async queues for the
  non-perceptual metric): GPU SSIMULACRA2 now handles perceptual scoring
  directly on the GPU, leaving external encoders as the dominant runtime cost.
  The experimental prepared-GPU preprocessing path stays in the code, off by
  default.
- Reduced-resolution decoding to speed up scoring: reduced scores read 4 to 22
  points high on photos and cannot gate acceptance.
- Passing PNM files to Windows `cwebp.exe`: libwebp 1.6.0 on Windows routes
  unknown inputs through WIC and fails on PPM/PAM, so `cwebp` keeps fast PNG
  input.
- Enabling `cwebp -sharp_yuv`: measured slower and slightly larger on stock
  photos.
- In-process JPEG XL and AVIF decoding: `djxl` PAM output and `avifdec` Y4M
  output already cut decode overhead sharply. `jxl-oxide` (pure Rust,
  MIT/Apache) remains an option if decode time grows back into a bottleneck.

## Deferred ideas

Considered, not started:

- Saliency-weighted or protected-region scoring; face and text detection;
  perceptual difference heat maps.
- Multi-output bundles (AVIF with WebP and JPEG fallbacks); crop and resize
  suggestions.
- Watch-folder mode; a CI image-budget checker; a plugin system for codecs and
  metrics.
- Native or FFI replacements for the encoder programs.
