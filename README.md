# lossy-and-found

`smart-compress` is a Windows CLI and desktop image optimizer that tests JPEG,
PNG, WebP, AVIF, and JPEG XL on each image and keeps the smallest file that
meets a SSIMULACRA2 perceptual quality floor.

[![ci](https://github.com/FueledByRedBull/lossy-and-found/actions/workflows/ci.yml/badge.svg)](https://github.com/FueledByRedBull/lossy-and-found/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/FueledByRedBull/lossy-and-found)](https://github.com/FueledByRedBull/lossy-and-found/releases)
[![licence: MIT or Apache-2.0](https://img.shields.io/badge/licence-MIT%20OR%20Apache--2.0-blue)](#licence)
[![rust 1.94+](https://img.shields.io/badge/rust-1.94%2B-orange)](Cargo.toml)

<img src="docs/panel.png" alt="The smart-compress control panel: a drop area for images on the left, quality and format settings on the right" width="820">

You pick a quality floor and the program searches each format concurrently to
find the smallest passing file. Candidates are decoded and scored in-process
against the original using GPU-accelerated SSIMULACRA2 (falling back to CPU
automatically), and originals are never overwritten. On a 16-thread Windows
machine with a discrete GPU, a 7.7 MP photo finishes in about 4.3 seconds and a
12 MP photo in 8 to 9 seconds.

Pre-1.0 and packaged for Windows x64 only: flags and report fields can still
change. The repository is `lossy-and-found`; the binaries it builds are
`smart-compress` and `smart-compress-app`.

## What it saves

The ten stock photos in [`samples/photos/`](samples/photos/SOURCES.md), balanced
preset (SSIMULACRA2 floor 80, no visible difference side by side), `--target
smallest`:

| Photo | Original | Result | Smaller by |
|---|---:|---|---:|
| `picsum-1015`, 12 MP | 1,690,868 | 1,377,253, JPEG XL | 18.5% |
| `picsum-1043`, 16.7 MP | 2,676,881 | 1,974,378, JPEG XL | 26.2% |
| `picsum-433`, 7.7 MP | 633,331 | 421,086, AVIF | 33.5% |
| `picsum-237`, 6 MP | 446,804 | 248,056, AVIF | 44.5% |
| `picsum-63`, 1.7 MP | 41,441 | 14,594, AVIF | 64.8% |
| All ten | 8,036,175 | 5,934,104 | 26.2% |

Sizes are in bytes. These photos start as lossy JPEGs, which limits the gain;
at the `strict` preset (visually lossless, floor 90) the six larger ones cannot
be shrunk further and are left untouched. All ten results, hardware details,
and timings are in [docs/benchmarking.md](docs/benchmarking.md).

## Install

Requires Windows 10 or 11 (x64). A hardware GPU (Vulkan or Direct3D 12) speeds
up SSIMULACRA2 scoring; without one, scoring runs on the CPU automatically.

Download the latest Windows x64 archive from
[GitHub Releases](https://github.com/FueledByRedBull/lossy-and-found/releases),
verify its SHA-256 against `SHA256SUMS.txt`, and unzip it anywhere:

```powershell
# Verify checksum and unzip (adjust the archive filename for the downloaded tag)
Get-FileHash smart-compress-*-windows-x64.zip -Algorithm SHA256
Expand-Archive smart-compress-*-windows-x64.zip -DestinationPath smart-compress
```

The release archive includes `smart-compress.exe`, `smart-compress-app.exe`,
`smart-compress-benchmark.exe`, and the external encoders (`libjxl`, `libavif`,
`libwebp`) with their licence files. `pngquant` (palette PNGs, GPL-3.0) and
`oxipng` (optional PNG re-packing) are omitted from the archive; if either is
placed on `PATH`, the optimizer picks it up automatically. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<details>
<summary>Build from source</summary>

Requires Windows 11 (x64), Rust 1.94 or newer, and Git:

```powershell
git clone https://github.com/FueledByRedBull/lossy-and-found
cd lossy-and-found
powershell -File tools\fetch-tools.ps1
cargo build --release --bins
```

`tools\fetch-tools.ps1` downloads the pinned Windows encoder releases (`libjxl`,
`libavif`, `libwebp`, and optional `pngquant`), verifies every archive by
SHA-256, and keeps only the executables and licence files. Without external
tools, native PNG and JPEG encoders plus in-process GPU/CPU SSIMULACRA2 still
work, and missing formats are skipped and listed in the report. See
[External tools](docs/usage.md#external-tools).

</details>

## Quick start

```powershell
.\smart-compress.exe samples\photos\picsum-433-3200x2400.jpg
```

Abbreviated output:

```text
Original: 633331 bytes, 3200x2400, Photo, decoded Rgb8, source Rgb8
Winner: Avif q65/e6 -> 421086 bytes
Output: samples\photos\optimized\picsum-433-3200x2400.avif
Failures: 0
Summary: 1 improved, 0 kept as they were, 0 skipped, 0 failed
```

The 633,331-byte JPEG becomes a 421,086-byte AVIF (33.5% smaller, SSIMULACRA2
80.3 against a floor of 80) in an `optimized` folder next to the original, in
about 4.3 seconds on 16 logical cores with a discrete GPU (about 5 seconds with
`--workers 6`).

## Usage

```powershell
# Optimize one image
.\smart-compress.exe photo.jpg

# Optimize a folder recursively with a JSON report
.\smart-compress.exe .\photos --recursive --out-dir out --report json --report-out report.json

# Allow JPEG XL and pick the smallest file regardless of browser support
.\smart-compress.exe .\photos --recursive --target smallest

# Check inputs and classification without encoding anything
.\smart-compress.exe photo.jpg --dry-run
```

Two flags cover most workflows:

| `--preset` | SSIMULACRA2 floor | Meaning |
|---|---:|---|
| `strict` | 90 | Visually lossless |
| `balanced` (default) | 80 | No visible difference side by side at full size |
| `aggressive` | 70 | High quality |

| `--target` | Formats tried | How the winner is picked |
|---|---|---|
| `web` (default) | JPEG, PNG, WebP, AVIF | Smallest, preferring a wider-supported format within 5% (balanced) or 10% (strict) |
| `archive` | PNG, WebP, AVIF, JPEG XL | Smallest, replacing JPEG with JPEG XL |
| `smallest` | JPEG, PNG, WebP, AVIF, JPEG XL | Strictly smallest |
| `max-compat` | JPEG, PNG | Smallest |

When no candidate beats the original above the floor, the outcome is `kept` and
nothing is written; exit status is `1` only when an image fails. Existing
outputs are skipped on reruns unless `--overwrite` is passed. Reports are
available as `text`, `json`, or `markdown`.

<details>
<summary>Candidate table from the quick-start run</summary>

`samples/photos/picsum-433-3200x2400.jpg`, default settings with `--workers 6` (5.85 s total):

| Codec | Settings | Size (bytes) | SSIMULACRA2 | Backend | Status |
|---|---|---:|---:|---|---|
| Jpeg | q70/e0 | 471231 | 78.3 | gpu | rejected: quality below 80.0 |
| Jpeg | q72/e0 | 488818 | 79.8 | gpu | rejected: quality below 80.0 |
| Jpeg | q73/e0 | 502594 | 80.6 | gpu | accepted |
| Jpeg | q74/e0 | 517620 | 81.4 | gpu | accepted |
| Webp | lossless | - | - | - | skipped: lossless crop exceeds ceiling |
| Webp | q84/e4 | 522620 | 76.0 | gpu | rejected: quality below 80.0 |
| Webp | q88/e4 | 624718 | 78.2 | gpu | rejected: quality below 80.0 |
| Avif | lossless | - | - | - | skipped: lossless crop exceeds ceiling |
| Avif | q65/e6 | 421086 | 80.3 | cpu | accepted (winner, 10-bit polish) |
| Avif | q66/e8 | 441546 | 79.7 | gpu | rejected: quality below 80.0 |
| Avif | q67/e8 | 465412 | 80.5 | gpu | accepted |
| Avif | q70/e8 | 492894 | 81.7 | gpu | accepted |
| Png | lossless | - | - | - | skipped: lossless crop exceeds ceiling |

Lossless re-encodes on JPEG photos over 2 MP are gated by a fast 768x768 crop
probe, and lossy formats stop early once monotonicity rules out beating the
current best file.

</details>

Every option, default, configuration file key, and JSON report field is
documented in [docs/usage.md](docs/usage.md).

## The desktop app

Unzip a release and double-click `smart-compress-app.exe` (in a source clone,
`gui.cmd` launches `dist\smart-compress-app.exe` if present, then
`target\release`, building only if needed). Drop files or folders onto the
window, adjust settings, monitor progress, cancel in-flight encodes, and
compare original and optimized results side by side.

The UI is compiled into `smart-compress.exe`, served locally on `127.0.0.1`
behind a per-session token, and opened in Microsoft Edge app mode (with the
default browser as fallback). Keep `smart-compress-app.exe` next to
`smart-compress.exe`. Run `smart-compress.exe --gui` to open it in a browser
tab instead.

## How it decides

1. Decodes the image, checks content against its extension, applies EXIF
   orientation to the pixels, and classifies the image for the report. Accepts
   images up to 250 MP by default.
2. Runs all planned formats concurrently without round barriers (`--search
   adaptive`), always encoding from the original pixels. Formats bracket the
   quality floor with log-gap and monotone cubic (PCHIP) interpolation, abort
   early when they can no longer beat the live best, and apply selective
   high-effort polish (including 10-bit AVIF on opaque 8-bit photos).
3. Decodes each candidate directly (PAM for JPEG XL, Y4M for lossy opaque AVIF)
   and scores it against the original with GPU SSIMULACRA2 (`wgpu`) or
   in-process CPU `fast-ssim2`. Transparent images also pass whole-alpha and
   local alpha-edge checks.
4. Replays winner selection deterministically, writes the winning file
   atomically, and enforces thread, memory, temporary-disk, and time budgets.

The older round-based search (`--search staged`), predicted-start search
(`--search predicted`), external `ssimulacra2` tool (`--metric ssimulacra2`),
and built-in PSNR/edge score (`--metric builtin`) remain selectable; see
[docs/usage.md](docs/usage.md).

## Known limits

- Windows is the only tested and packaged platform. Process-tree termination,
  Ctrl+C handling, window launch, and native file dialogs are Windows-only;
  Linux and macOS have physical-memory detection only. See
  [Platform notes](docs/usage.md#platform-notes).
- No colour conversion and no HDR output. Outputs carry the source profile
  unchanged, and sources whose colour cannot be carried (non-sRGB PNGs without
  an ICC profile, CMYK JPEGs with a CMYK ICC profile) are refused with a
  reason.
- Animation (GIF, animated WebP, APNG, animated AVIF) and SVG, BMP, TIFF, and
  JPEG XL inputs are rejected. Image dimensions never change.
- Hardware video/image encoders are not used; the GPU accelerates scoring only,
  and 10-bit AVIF polish scores on the CPU (skipped under `--gpu-required`).
- Images above 16 MP are scored on a 3x3 mosaic of 1024 px full-resolution
  tiles, so a small busy patch between sampled tiles can be missed.
- Formats are skipped when an image exceeds codec dimension caps (16,383 px per
  side for WebP; 65,535 px for JPEG).

## Documentation

- [CHANGELOG.md](CHANGELOG.md): release history.
- [docs/usage.md](docs/usage.md): full CLI reference, scoring, colour and
  metadata rules, JSON schema, config file, and troubleshooting.
- [docs/benchmarking.md](docs/benchmarking.md): method, measured results, and
  reproduction commands.
- [docs/maintainers.md](docs/maintainers.md) and
  [docs/release.md](docs/release.md): CI, machine-dependent tests, and Windows
  packaging.
- [ROADMAP.md](ROADMAP.md): open work and decisions against rejected ideas.

## Contributing

Bug reports and measured improvements are welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) lists the build steps and CI checks.
To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Licence

`smart-compress` is licensed under either [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option.

External encoders are third-party software under their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) alongside the BSD-2-Clause
notice for `fast-ssim2`. Sample photos in `samples/photos/` come from Unsplash
under the Unsplash License (see
[samples/photos/SOURCES.md](samples/photos/SOURCES.md)) and are outside the
project licence.

Built with [libjxl](https://github.com/libjxl/libjxl) (JPEG XL, `cjpegli`, and
SSIMULACRA2), [libavif](https://github.com/AOMediaCodec/libavif) (`libaom` and
`dav1d`), [libwebp](https://developers.google.com/speed/webp),
[fast-ssim2](https://github.com/imazen/fast-ssim2), `pngquant`,
[oxipng](https://github.com/oxipng/oxipng), and the Rust crates in `Cargo.lock`.
