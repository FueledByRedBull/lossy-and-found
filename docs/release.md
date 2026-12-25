# Windows release packaging

Windows x64 releases are published on the GitHub Releases page as
`smart-compress-vX.Y.Z-windows-x64.zip` alongside a `SHA256SUMS.txt` checksum
file. `tools/package-release.ps1` stages the folder that goes into that archive
so someone without a Rust toolchain can unzip and run the optimizer or desktop
panel directly.

## Steps

1. Start from a clean checkout of the release commit, and run
   `powershell -File tools\fetch-tools.ps1` to install the external encoders.
2. Run the checks that CI runs:
   `cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets -- -D warnings`,
   `cargo test --workspace --lib --tests -- --skip gpu_prepared_scores_match_known_large_image`,
   and `cargo test -p smart-compress --bin smart-compress --bin smart-compress-benchmark`.
3. Stage the folder from the workspace root:

```powershell
powershell -File tools\package-release.ps1 -Output target\release-package -Clean -ExcludePngquant
```

   Options:
   - `-Output <folder>`: destination folder (default `target/release-package`).
   - `-SkipBuild`: reuse existing binaries in `target/release` instead of running
     `cargo build --release --bins`.
   - `-Clean`: remove an existing staging folder before copying. Re-runs always
     replace `docs/` and `tools/` cleanly so nested folders cannot accumulate.
   - `-ExcludePngquant`: omit `tools/pngquant` from the archive (used for
     published GitHub releases to avoid the GPL-3.0 source-offer obligation).
4. Smoke-test the staged folder from another directory:
   `smart-compress.exe --version`, `smart-compress.exe <image> --dry-run`, a
   real run with `--out-dir`, and `smart-compress-app.exe`.
5. Compress the staged folder into `smart-compress-vX.Y.Z-windows-x64.zip` and
   record its SHA-256 hash in `SHA256SUMS.txt`.

## What the script stages

Unless `-SkipBuild` is passed, the script runs `cargo build --release --bins`
and copies into the staging folder:

- `smart-compress.exe`, `smart-compress-app.exe` (the windowed launcher, which
  must stay next to `smart-compress.exe`), and `smart-compress-benchmark.exe`
- `README.md`, `CHANGELOG.md`, `ROADMAP.md`, `THIRD_PARTY_NOTICES.md`,
  `LICENSE-MIT`, and `LICENSE-APACHE`
- the `docs` folder
- allow-listed runtime binaries and licence files from `tools/libjxl`,
  `tools/libavif`, `tools/libwebp`, and (unless `-ExcludePngquant` is set)
  `tools/pngquant`

## Tool discovery in a package

Discovery checks `PATH` first, then the `tools` folder next to the executable
(see [usage.md](usage.md#external-tools)), so the staged `tools` folder works
without extra configuration. Missing optional tools are listed in the report.
`oxipng` is not bundled and is used automatically if it is on `PATH`.

The bundled encoders carry their own licences alongside their binaries, and
`THIRD_PARTY_NOTICES.md` travels with the package (including the BSD-2-Clause
notice for `fast-ssim2`). `pngquant` is GPL-3.0-or-later, so published release
archives pass `-ExcludePngquant`; PNG output still works without it, and users
who want palette PNG candidates can install `pngquant` via
`tools/fetch-tools.ps1` or place it on `PATH`.

## Before publishing

Do not publish a staging folder that contains test reports, cache directories,
or generated candidate artifacts. Verify the downloaded release archive against
`SHA256SUMS.txt` after upload.
