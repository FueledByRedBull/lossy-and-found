param(
    [string]$Output = "target/release-package",
    [switch]$SkipBuild,
    [switch]$Clean,
    [switch]$ExcludePngquant
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$stage = if ([IO.Path]::IsPathRooted($Output)) { $Output } else { Join-Path $root $Output }

if ($Clean -and (Test-Path -LiteralPath $stage)) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null

# Always replace docs/ and tools/ cleanly so re-running never nests docs\docs.
foreach ($sub in "docs", "tools") {
    $target = Join-Path $stage $sub
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

function Copy-AllowListed {
    param(
        [string]$SourceDir,
        [string]$DestDir,
        [string[]]$ExactFiles,
        [string[]]$Patterns = @()
    )
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        return
    }
    $copied = $false
    foreach ($name in $ExactFiles) {
        $src = Join-Path $SourceDir $name
        if (Test-Path -LiteralPath $src) {
            if (-not $copied) {
                New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
                $copied = $true
            }
            Copy-Item -LiteralPath $src -Destination (Join-Path $DestDir $name) -Force
        }
    }
    foreach ($pattern in $Patterns) {
        foreach ($item in Get-ChildItem -LiteralPath $SourceDir -Filter $pattern -File -ErrorAction SilentlyContinue) {
            if (-not $copied) {
                New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
                $copied = $true
            }
            Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $DestDir $item.Name) -Force
        }
    }
}

Push-Location $root
try {
    if (-not $SkipBuild) {
        cargo build --release --bins
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    }
    foreach ($bin in "smart-compress.exe", "smart-compress-benchmark.exe", "smart-compress-app.exe") {
        $src = Join-Path $root "target/release/$bin"
        if (-not (Test-Path -LiteralPath $src)) {
            throw "Missing release binary: $src"
        }
        Copy-Item -LiteralPath $src -Destination $stage -Force
    }
    $rootDocs = @("README.md", "ROADMAP.md", "THIRD_PARTY_NOTICES.md", "LICENSE-MIT", "LICENSE-APACHE")
    if (Test-Path -LiteralPath (Join-Path $root "CHANGELOG.md")) {
        $rootDocs += "CHANGELOG.md"
    }
    Copy-Item $rootDocs $stage -Force
    Copy-Item "docs" (Join-Path $stage "docs") -Recurse -Force

    # Copy only the runtime binaries and licence files that tools/fetch-tools.ps1 installs,
    # keeping the exact subfolder layout searched by smart-compress-codecs/src/tools.rs.
    $toolsStage = Join-Path $stage "tools"
    New-Item -ItemType Directory -Force -Path $toolsStage | Out-Null

    Copy-AllowListed `
        -SourceDir (Join-Path $root "tools/libjxl/bin") `
        -DestDir (Join-Path $toolsStage "libjxl/bin") `
        -ExactFiles @("cjxl.exe", "djxl.exe", "cjpegli.exe", "ssimulacra2.exe", "jxlinfo.exe") `
        -Patterns @("LICENSE.*")

    Copy-AllowListed `
        -SourceDir (Join-Path $root "tools/libavif") `
        -DestDir (Join-Path $toolsStage "libavif") `
        -ExactFiles @("avifenc.exe", "avifdec.exe") `
        -Patterns @("LICENSE*")

    $webpRel = "libwebp/libwebp-1.6.0-windows-x64"
    $webpSrc = Join-Path $root "tools/$webpRel"
    $webpBinSrc = Join-Path $webpSrc "bin"
    $webpBinDest = Join-Path $toolsStage "$webpRel/bin"
    Copy-AllowListed `
        -SourceDir $webpBinSrc `
        -DestDir $webpBinDest `
        -ExactFiles @("cwebp.exe", "webpmux.exe") `
        -Patterns @("LICENSE*", "PATENTS*")
    Copy-AllowListed `
        -SourceDir $webpSrc `
        -DestDir $webpBinDest `
        -ExactFiles @() `
        -Patterns @("LICENSE*", "PATENTS*")

    if (-not $ExcludePngquant) {
        Copy-AllowListed `
            -SourceDir (Join-Path $root "tools/pngquant/pngquant") `
            -DestDir (Join-Path $toolsStage "pngquant/pngquant") `
            -ExactFiles @("pngquant.exe", "COPYRIGHT")
    }

    Write-Output "Release staging directory: $stage"
}
finally {
    Pop-Location
}
