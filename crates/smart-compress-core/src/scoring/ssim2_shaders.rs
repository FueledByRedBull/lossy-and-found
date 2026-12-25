//! WGSL compute shaders for the GPU SSIMULACRA2 pipeline.
//!
//! Every constant, transfer curve, XYB matrix coefficient, `CubeRootAndAdd`
//! iteration sequence, Charalampidis IIR Gaussian boundary rule (zero-padded,
//! sigma = 1.5), ceil-halved 2x2 box downsample, and SSIM/EdgeDiff formula
//! matches `fast-ssim2` 0.9.0 / `libjxl` SSIMULACRA2.1.

/// Linearize packed RGBA8 pixels (`u32`) into 3 planar `f32` buffers `[R | G | B]`.
///
/// Uses the exact 256-entry `LINEAR_LUT_U8` captured from `ssimulacra2` for
/// opaque pixels (or `alpha == 255`), and blends in encoded space over `bg`
/// followed by the sRGB EOTF for translucent pixels.
pub(super) const LINEARIZE_SHADER: &str = r#"
struct LinearizeParams {
    width: u32,
    height: u32,
    npix: u32,
    use_alpha: u32,
    bg: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(1) var<storage, read> lut: array<f32, 256>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: LinearizeParams;

fn srgb_to_linear(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    if (c <= 0.04045) {
        return c * (1.0 / 12.92);
    }
    return pow((c + 0.055) * (1.0 / 1.055), 2.4);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= params.npix) {
        return;
    }
    let px = src_rgba[i];
    let r_u8 = px & 0xffu;
    let g_u8 = (px >> 8u) & 0xffu;
    let b_u8 = (px >> 16u) & 0xffu;
    let a_u8 = (px >> 24u) & 0xffu;

    let npix = params.npix;
    if (params.use_alpha != 0u && a_u8 < 255u) {
        let inv255 = 1.0 / 255.0;
        let af = f32(a_u8) * inv255;
        let bg_term = (1.0 - af) * params.bg;
        dst[i] = srgb_to_linear(af * (f32(r_u8) * inv255) + bg_term);
        dst[npix + i] = srgb_to_linear(af * (f32(g_u8) * inv255) + bg_term);
        dst[2u * npix + i] = srgb_to_linear(af * (f32(b_u8) * inv255) + bg_term);
    } else {
        dst[i] = lut[r_u8];
        dst[npix + i] = lut[g_u8];
        dst[2u * npix + i] = lut[b_u8];
    }
}
"#;

/// 2x2 box downsample in linear RGB with ceil output dimensions and clamped edge taps.
/// Dispatched as `(ceil(dst_w / 16), ceil(dst_h / 16), 3)`.
pub(super) const DOWNSAMPLE_SHADER: &str = r#"
struct DownsampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    src_npix: u32,
    dst_npix: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: DownsampleParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let ox = global_id.x;
    let oy = global_id.y;
    let c = global_id.z;
    if (ox >= params.dst_w || oy >= params.dst_h || c >= 3u) {
        return;
    }

    let max_x = params.src_w - 1u;
    let max_y = params.src_h - 1u;
    let x0 = min(2u * ox, max_x);
    let x1 = min(2u * ox + 1u, max_x);
    let y0 = min(2u * oy, max_y);
    let y1 = min(2u * oy + 1u, max_y);

    let src_base = c * params.src_npix;
    let row0 = src_base + y0 * params.src_w;
    let row1 = src_base + y1 * params.src_w;
    let sum = src[row0 + x0] + src[row0 + x1] + src[row1 + x0] + src[row1 + x1];
    dst[c * params.dst_npix + oy * params.dst_w + ox] = sum * 0.25;
}
"#;

/// In-place linear RGB -> positive XYB conversion matching `fast-ssim2/src/pipeline/xyb.rs`.
pub(super) const XYB_SHADER: &str = r#"
struct XybParams {
    npix: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> planes: array<f32>;
@group(0) @binding(1) var<uniform> params: XybParams;

const M00: f32 = 0.30;
const M01: f32 = 0.622; // 1.0 - 0.078 - 0.30 (verified bit-exact in unit test)
const M02: f32 = 0.078;
const M10: f32 = 0.23;
const M11: f32 = 0.692; // 1.0 - 0.078 - 0.23
const M12: f32 = 0.078;
const M20: f32 = 0.24342269;
const M21: f32 = 0.20476745;
const M22: f32 = 0.55180986; // 1.0 - M20 - M21
const BIAS: f32 = 0.0037930734;

// Port of hwy's CubeRootAndAdd (~6 ulp), matching fast-ssim2's exact op sequence.
fn cube_root_and_add(x_in: f32, add: f32) -> f32 {
    let xa = max(x_in, 0.0);
    let k1_3: f32 = 1.0 / 3.0;
    let k4_3: f32 = 4.0 / 3.0;
    let xa_3 = k1_3 * xa;

    let m1 = bitcast<u32>(xa);
    var m2: u32 = 0u;
    if (m1 != 0u) {
        m2 = 0x54800000u - ((m1 >> 23u) * 0x002aaaaau);
    }
    var r = bitcast<f32>(m2);

    for (var iter: u32 = 0u; iter < 3u; iter = iter + 1u) {
        let r2 = r * r;
        r = fma(-xa_3, r2 * r2, k4_3 * r);
    }
    let r2a = r * r;
    r = fma(k1_3, fma(-xa, r2a * r2a, r), r);
    let r2b = r * r;
    return fma(r2b, xa, add);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= params.npix) {
        return;
    }
    let npix = params.npix;
    let r = planes[i];
    let g = planes[npix + i];
    let b = planes[2u * npix + i];

    let neg_cbrt_bias = bitcast<f32>(0xbe1fb275u);
    let mixed0 = fma(M00, r, fma(M01, g, fma(M02, b, BIAS)));
    let mixed1 = fma(M10, r, fma(M11, g, fma(M12, b, BIAS)));
    let mixed2 = fma(M20, r, fma(M21, g, fma(M22, b, BIAS)));

    let m0 = cube_root_and_add(mixed0, neg_cbrt_bias);
    let m1 = cube_root_and_add(mixed1, neg_cbrt_bias);
    let m2 = cube_root_and_add(mixed2, neg_cbrt_bias);

    let x = 0.5 * (m0 - m1);
    let y = 0.5 * (m0 + m1);

    planes[i] = x * 14.0 + 0.42;
    planes[npix + i] = y + 0.01;
    planes[2u * npix + i] = (m2 - y) + 0.55;
}
"#;

/// Coalesced vertical Charalampidis IIR Gaussian filter (zero-padded boundaries).
/// Dispatched as `(ceil(width / 64), 3, 1)`.
///
/// Mirrors `fast-ssim2`'s `FastGaussianVertical` bit-for-bit.
pub(super) const BLUR_VERT_SHADER: &str = r#"
struct BlurParams {
    width: u32,
    height: u32,
    npix: u32,
    mode: u32,
    radius: i32,
    n2_0: f32,
    n2_1: f32,
    n2_2: f32,
    d1_0: f32,
    d1_1: f32,
    d1_2: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> src_a: array<f32>;
@group(0) @binding(1) var<storage, read> src_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: BlurParams;

fn load_val(idx: u32) -> f32 {
    let a = src_a[idx];
    if (params.mode == 0u) {
        return a;
    }
    if (params.mode == 1u) {
        return a * a;
    }
    return a * src_b[idx];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = global_id.x;
    let c = global_id.y;
    if (x >= params.width || c >= 3u) {
        return;
    }

    let r = params.radius;
    let h = i32(params.height);
    let w = params.width;
    let base = c * params.npix + x;

    let n2_0 = params.n2_0;
    let n2_1 = params.n2_1;
    let n2_2 = params.n2_2;
    let neg_d1_0 = -params.d1_0;
    let neg_d1_1 = -params.d1_1;
    let neg_d1_2 = -params.d1_2;

    var y1_1: f32 = 0.0;
    var y1_2: f32 = 0.0;
    var y3_1: f32 = 0.0;
    var y3_2: f32 = 0.0;
    var y5_1: f32 = 0.0;
    var y5_2: f32 = 0.0;

    let p1_end = min(r + 1, h);
    let p2_end = h - r + 1;

    // Warmup + top border: top < 0 contributes 0.
    for (var n: i32 = -r + 1; n < p1_end; n = n + 1) {
        let bottom = n + r - 1;
        var sum: f32 = 0.0;
        if (bottom < h) {
            sum = load_val(base + u32(bottom) * w);
        }
        let y1 = fma(n2_0, sum, fma(neg_d1_0, y1_1, -y1_2));
        let y3 = fma(n2_1, sum, fma(neg_d1_1, y3_1, -y3_2));
        let y5 = fma(n2_2, sum, fma(neg_d1_2, y5_1, -y5_2));
        y1_2 = y1_1; y1_1 = y1;
        y3_2 = y3_1; y3_1 = y3;
        y5_2 = y5_1; y5_1 = y5;
        if (n >= 0) {
            dst[base + u32(n) * w] = y1 + (y3 + y5);
        }
    }

    // Interior: both top and bottom are strictly in bounds.
    for (var n: i32 = r + 1; n < p2_end; n = n + 1) {
        let top = n - r - 1;
        let bottom = n + r - 1;
        let sum = load_val(base + u32(top) * w) + load_val(base + u32(bottom) * w);
        let y1 = fma(n2_0, sum, fma(neg_d1_0, y1_1, -y1_2));
        let y3 = fma(n2_1, sum, fma(neg_d1_1, y3_1, -y3_2));
        let y5 = fma(n2_2, sum, fma(neg_d1_2, y5_1, -y5_2));
        y1_2 = y1_1; y1_1 = y1;
        y3_2 = y3_1; y3_1 = y3;
        y5_2 = y5_1; y5_1 = y5;
        dst[base + u32(n) * w] = y1 + (y3 + y5);
    }

    // Bottom border: bottom >= h contributes 0; top is strictly in bounds.
    let p3_start = max(r + 1, p2_end);
    for (var n: i32 = p3_start; n < h; n = n + 1) {
        let top = n - r - 1;
        let sum = load_val(base + u32(top) * w);
        let y1 = fma(n2_0, sum, fma(neg_d1_0, y1_1, -y1_2));
        let y3 = fma(n2_1, sum, fma(neg_d1_1, y3_1, -y3_2));
        let y5 = fma(n2_2, sum, fma(neg_d1_2, y5_1, -y5_2));
        y1_2 = y1_1; y1_1 = y1;
        y3_2 = y3_1; y3_1 = y3;
        y5_2 = y5_1; y5_1 = y5;
        dst[base + u32(n) * w] = y1 + (y3 + y5);
    }
}
"#;

/// Coalesced column-wise port of `fast-ssim2`'s 4-lane unrolled `FastGaussian1D`
/// run on a transposed `(h, w)` buffer so GPU memory accesses stay coalesced while
/// reproducing the reference binary's exact horizontal FMA rounding order.
/// Dispatched as `(ceil(col_count / 64), 3, 1)`.
pub(super) const BLUR_HORIZ_4LANE_SHADER: &str = r#"
struct HorizBlurParams {
    col_count: u32,
    length: u32,
    npix: u32,
    radius: i32,
    mul_in_0: vec4<f32>,
    mul_in_1: vec4<f32>,
    mul_in_2: vec4<f32>,
    mul_prev_0: vec4<f32>,
    mul_prev_1: vec4<f32>,
    mul_prev_2: vec4<f32>,
    mul_prev2_0: vec4<f32>,
    mul_prev2_1: vec4<f32>,
    mul_prev2_2: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: HorizBlurParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let col = global_id.x;
    let c = global_id.y;
    if (col >= params.col_count || c >= 3u) {
        return;
    }

    let stride = params.col_count;
    let length = i32(params.length);
    let r = params.radius;
    let base = c * params.npix + col;

    let mi0 = params.mul_in_0;
    let mi1 = params.mul_in_1;
    let mi2 = params.mul_in_2;
    let mp0 = params.mul_prev_0;
    let mp1 = params.mul_prev_1;
    let mp2 = params.mul_prev_2;
    let mp20 = params.mul_prev2_0;
    let mp21 = params.mul_prev2_1;
    let mp22 = params.mul_prev2_2;

    var prev0: f32 = 0.0; var prev1: f32 = 0.0; var prev2: f32 = 0.0;
    var prev2_0: f32 = 0.0; var prev2_1: f32 = 0.0; var prev2_2: f32 = 0.0;

    let first_aligned = ((r + 1 + 3) / 4) * 4;
    let prolog_end = min(first_aligned, length);
    var n: i32 = -r + 1;

    // Scalar prologue.
    loop {
        if (n >= prolog_end) { break; }
        let left = n - r - 1;
        let right = n + r - 1;
        var left_val: f32 = 0.0;
        var right_val: f32 = 0.0;
        if (left >= 0) { left_val = src[base + u32(left) * stride]; }
        if (right < length) { right_val = src[base + u32(right) * stride]; }
        let sum = left_val + right_val;

        var o0 = fma(mp20.x, prev2_0, sum * mi0.x);
        prev2_0 = prev0;
        o0 = fma(mp0.x, prev0, o0);
        prev0 = o0;

        var o1 = fma(mp21.x, prev2_1, sum * mi1.x);
        prev2_1 = prev1;
        o1 = fma(mp1.x, prev1, o1);
        prev1 = o1;

        var o2 = fma(mp22.x, prev2_2, sum * mi2.x);
        prev2_2 = prev2;
        o2 = fma(mp2.x, prev2, o2);
        prev2 = o2;

        if (n >= 0) {
            dst[base + u32(n) * stride] = o0 + (o1 + o2);
        }
        n = n + 1;
    }

    // 4-lane unrolled interior (exact match to HWY_CAPPED(float, 4) order).
    let mid_end = length - r + 1 - 3;
    loop {
        if (n >= mid_end) { break; }
        let nb = u32(n);
        let off = u32(r);
        let s0 = src[base + (nb - off - 1u) * stride] + src[base + (nb + off - 1u) * stride];
        let s1 = src[base + (nb - off) * stride] + src[base + (nb + off) * stride];
        let s2 = src[base + (nb - off + 1u) * stride] + src[base + (nb + off + 1u) * stride];
        let s3 = src[base + (nb - off + 2u) * stride] + src[base + (nb + off + 2u) * stride];

        // j = 0
        let o00 = fma(mp0.x, prev0, fma(mp20.x, prev2_0, s0 * mi0.x));
        let o01 = fma(mp1.x, prev1, fma(mp21.x, prev2_1, s0 * mi1.x));
        let o02 = fma(mp2.x, prev2, fma(mp22.x, prev2_2, s0 * mi2.x));
        // j = 1
        let o10 = fma(mp0.y, prev0, fma(mp20.y, prev2_0, fma(mi0.x, s1, s0 * mi0.y)));
        let o11 = fma(mp1.y, prev1, fma(mp21.y, prev2_1, fma(mi1.x, s1, s0 * mi1.y)));
        let o12 = fma(mp2.y, prev2, fma(mp22.y, prev2_2, fma(mi2.x, s1, s0 * mi2.y)));
        // j = 2
        let o20 = fma(mp0.z, prev0, fma(mp20.z, prev2_0, fma(mi0.x, s2, fma(mi0.y, s1, s0 * mi0.z))));
        let o21 = fma(mp1.z, prev1, fma(mp21.z, prev2_1, fma(mi1.x, s2, fma(mi1.y, s1, s0 * mi1.z))));
        let o22 = fma(mp2.z, prev2, fma(mp22.z, prev2_2, fma(mi2.x, s2, fma(mi2.y, s1, s0 * mi2.z))));
        // j = 3
        let o30 = fma(mp0.w, prev0, fma(mp20.w, prev2_0, fma(mi0.x, s3, fma(mi0.y, s2, fma(mi0.z, s1, s0 * mi0.w)))));
        let o31 = fma(mp1.w, prev1, fma(mp21.w, prev2_1, fma(mi1.x, s3, fma(mi1.y, s2, fma(mi1.z, s1, s0 * mi1.w)))));
        let o32 = fma(mp2.w, prev2, fma(mp22.w, prev2_2, fma(mi2.x, s3, fma(mi2.y, s2, fma(mi2.z, s1, s0 * mi2.w)))));

        prev2_0 = o20; prev0 = o30;
        prev2_1 = o21; prev1 = o31;
        prev2_2 = o22; prev2 = o32;

        dst[base + nb * stride] = o00 + (o01 + o02);
        dst[base + (nb + 1u) * stride] = o10 + (o11 + o12);
        dst[base + (nb + 2u) * stride] = o20 + (o21 + o22);
        dst[base + (nb + 3u) * stride] = o30 + (o31 + o32);
        n = n + 4;
    }

    // Scalar epilogue.
    loop {
        if (n >= length) { break; }
        let left = n - r - 1;
        let right = n + r - 1;
        var left_val: f32 = 0.0;
        var right_val: f32 = 0.0;
        if (left >= 0) { left_val = src[base + u32(left) * stride]; }
        if (right < length) { right_val = src[base + u32(right) * stride]; }
        let sum = left_val + right_val;

        var o0 = fma(mp20.x, prev2_0, sum * mi0.x);
        prev2_0 = prev0;
        o0 = fma(mp0.x, prev0, o0);
        prev0 = o0;

        var o1 = fma(mp21.x, prev2_1, sum * mi1.x);
        prev2_1 = prev1;
        o1 = fma(mp1.x, prev1, o1);
        prev1 = o1;

        var o2 = fma(mp22.x, prev2_2, sum * mi2.x);
        prev2_2 = prev2;
        o2 = fma(mp2.x, prev2, o2);
        prev2 = o2;

        if (n >= 0) {
            dst[base + u32(n) * stride] = o0 + (o1 + o2);
        }
        n = n + 1;
    }
}
"#;

/// 16x16 bank-conflict-free shared-memory tiled transpose `(src_w, src_h) -> (src_h, src_w)`.
/// Dispatched as `(ceil(src_w / 16), ceil(src_h / 16), 3)`.
///
/// `mode`:
/// - `0`: `src_a`
/// - `1`: `src_a * src_a`
/// - `2`: `src_a * src_b`
pub(super) const TRANSPOSE_SHADER: &str = r#"
struct TransposeParams {
    src_w: u32,
    src_h: u32,
    npix: u32,
    mode: u32,
}

@group(0) @binding(0) var<storage, read> src_a: array<f32>;
@group(0) @binding(1) var<storage, read> src_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: TransposeParams;

var<workgroup> tile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let c = group_id.z;
    if (c >= 3u) {
        return;
    }
    let plane_base = c * params.npix;

    let src_x = group_id.x * 16u + local_id.x;
    let src_y = group_id.y * 16u + local_id.y;
    if (src_x < params.src_w && src_y < params.src_h) {
        let idx = plane_base + src_y * params.src_w + src_x;
        let a = src_a[idx];
        var v = a;
        if (params.mode == 1u) {
            v = a * a;
        } else if (params.mode == 2u) {
            v = a * src_b[idx];
        }
        tile[local_id.y][local_id.x] = v;
    }
    workgroupBarrier();

    let dst_w = params.src_h;
    let dst_h = params.src_w;
    let dst_x = group_id.y * 16u + local_id.x;
    let dst_y = group_id.x * 16u + local_id.y;
    if (dst_x < dst_w && dst_y < dst_h) {
        dst[plane_base + dst_y * dst_w + dst_x] = tile[local_id.x][local_id.y];
    }
}
"#;

/// Fused SSIMMap + EdgeDiffMap + grid-stride workgroup reduction.
/// Dispatched as `(num_workgroups, 3, 1)` where `workgroup_id.y` is channel `c`.
///
/// Writes 6 `f32` partial sums per `(channel, workgroup)`:
/// `[ssim_l1, ssim_l4, artifact_l1, artifact_l4, detail_lost_l1, detail_lost_l4]`.
pub(super) const MAPS_REDUCE_SHADER: &str = r#"
struct MapsParams {
    npix: u32,
    num_workgroups: u32,
    out_base_f32: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> mu1_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mu2_buf: array<f32>;
@group(0) @binding(2) var<storage, read> s11_buf: array<f32>;
@group(0) @binding(3) var<storage, read> s22_buf: array<f32>;
@group(0) @binding(4) var<storage, read> s12_buf: array<f32>;
@group(0) @binding(5) var<storage, read> xyb1_buf: array<f32>;
@group(0) @binding(6) var<storage, read> xyb2_buf: array<f32>;
@group(0) @binding(7) var<storage, read_write> partials: array<f32>;
@group(0) @binding(8) var<uniform> params: MapsParams;

var<workgroup> sh_s0: array<f32, 256>;
var<workgroup> sh_s1: array<f32, 256>;
var<workgroup> sh_e0: array<f32, 256>;
var<workgroup> sh_e1: array<f32, 256>;
var<workgroup> sh_e2: array<f32, 256>;
var<workgroup> sh_e3: array<f32, 256>;

const K_C2: f32 = 0.0009;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let c = group_id.y;
    let npix = params.npix;
    let base = c * npix;
    let tid = local_id.x;
    let stride = params.num_workgroups * 256u;

    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var e0: f32 = 0.0;
    var e1: f32 = 0.0;
    var e2: f32 = 0.0;
    var e3: f32 = 0.0;

    for (var i: u32 = group_id.x * 256u + tid; i < npix; i = i + stride) {
        let idx = base + i;
        let m1 = mu1_buf[idx];
        let m2 = mu2_buf[idx];
        let m11 = m1 * m1;
        let m22 = m2 * m2;
        let m12 = m1 * m2;
        let dm = m1 - m2;
        let v1 = s11_buf[idx] - m11;
        let v2 = s22_buf[idx] - m22;
        let v12 = s12_buf[idx] - m12;
        let num_s = 2.0 * v12 + K_C2;
        let denom_s = (v1 + v2) + K_C2;
        // Algebraic form of `1.0 - ((1.0 - dm^2) * num_s) / denom_s` that cancels
        // identically to 0.0 when images match and avoids near-1.0 cancellation.
        let diff_s = (v1 + v2) - 2.0 * v12;
        let dm2 = dm * dm;
        let d_raw = select(0.0, (diff_s + dm2 * num_s) / denom_s, denom_s != 0.0);
        let d = max(d_raw, 0.0);
        let d2 = d * d;
        s0 = s0 + d;
        s1 = s1 + d2 * d2;

        // Rewritten from `(1.0 + a2) / (1.0 + a1) - 1.0` to avoid cancellation near 0.0.
        let a1 = abs(xyb1_buf[idx] - m1);
        let a2 = abs(xyb2_buf[idx] - m2);
        let d1 = (a2 - a1) / (1.0 + a1);
        let art = max(d1, 0.0);
        let art2 = art * art;
        e0 = e0 + art;
        e1 = e1 + art2 * art2;
        let lost = max(-d1, 0.0);
        let lost2 = lost * lost;
        e2 = e2 + lost;
        e3 = e3 + lost2 * lost2;
    }

    sh_s0[tid] = s0;
    sh_s1[tid] = s1;
    sh_e0[tid] = e0;
    sh_e1[tid] = e1;
    sh_e2[tid] = e2;
    sh_e3[tid] = e3;
    workgroupBarrier();

    var step: u32 = 128u;
    loop {
        if (tid < step) {
            sh_s0[tid] = sh_s0[tid] + sh_s0[tid + step];
            sh_s1[tid] = sh_s1[tid] + sh_s1[tid + step];
            sh_e0[tid] = sh_e0[tid] + sh_e0[tid + step];
            sh_e1[tid] = sh_e1[tid] + sh_e1[tid + step];
            sh_e2[tid] = sh_e2[tid] + sh_e2[tid + step];
            sh_e3[tid] = sh_e3[tid] + sh_e3[tid + step];
        }
        workgroupBarrier();
        if (step == 1u) {
            break;
        }
        step = step / 2u;
    }

    if (tid == 0u) {
        let out_idx = params.out_base_f32 + (c * params.num_workgroups + group_id.x) * 6u;
        partials[out_idx] = sh_s0[0];
        partials[out_idx + 1u] = sh_s1[0];
        partials[out_idx + 2u] = sh_e0[0];
        partials[out_idx + 3u] = sh_e1[0];
        partials[out_idx + 4u] = sh_e2[0];
        partials[out_idx + 5u] = sh_e3[0];
    }
}
"#;
