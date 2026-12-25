//! GPU (`wgpu`) SSIMULACRA2.1 compute engine matching `fast-ssim2` 0.9.0.
//!
//! Architecture:
//! - [`GpuSsim2Reference`] caches the reference pyramid (`xyb1`, `mu1`,
//!   `sigma1_sq` across up to 6 scales; 1 stack opaque, 2 stacks for alpha at
//!   `bg = 0.1` and `bg = 0.9`) resident in VRAM.
//! - Separable Charalampidis IIR Gaussian blur (`sigma = 1.5`) runs as a
//!   coalesced vertical pass -> 16x16 bank-conflict-free tiled transpose ->
//!   coalesced vertical pass -> tiled transpose back.
//! - Reusable scratch buffers and pre-built bind groups live in
//!   `Mutex<Ssim2Scratch>` inside [`GpuSsim2Reference`], so scoring each
//!   candidate performs zero VRAM allocations, one `queue.write_buffer`, one
//!   command submission, and one tiny partial-sums readback (`<= ~216 KB` per
//!   stack) reduced in `f64` on the CPU.

use std::sync::{Mutex, mpsc};
use std::time::Instant;

use image::{DynamicImage, GenericImageView};
use rayon::prelude::*;
use smart_compress_metrics::MetricError;
use wgpu::util::DeviceExt;

use super::{
    GpuPassTimer, GpuTimingBreakdown, GpuWgpuBackend, aggregate_tile_scores,
    device::bind_entry,
    ssim2_shaders::{
        BLUR_HORIZ_4LANE_SHADER, BLUR_VERT_SHADER, DOWNSAMPLE_SHADER, LINEARIZE_SHADER,
        MAPS_REDUCE_SHADER, TRANSPOSE_SHADER, XYB_SHADER,
    },
};

const NUM_SCALES: usize = 6;
/// Max workgroups launched per channel in `MAPS_REDUCE_SHADER`.
/// 512 * 256 = 131,072 threads saturates modern GPUs while bounding readback
/// to 512 * 3 * 6 * 4 = 36 KB per scale.
const MAX_REDUCE_WORKGROUPS: u32 = 512;
const REDUCE_WORKGROUP_SIZE: u32 = 256;
const STATS_PER_CHANNEL: usize = 6;
const CHANNELS: usize = 3;

/// Captured sRGB u8 -> linear f32 LUT from `fast-ssim2` 0.9.0 (`pipeline/lut8.rs`).
#[rustfmt::skip]
const LINEAR_LUT_U8: [f32; 256] = [
    f32::from_bits(0x00000000), f32::from_bits(0x399f22b4), f32::from_bits(0x3a1f22b4), f32::from_bits(0x3a6eb40f),
    f32::from_bits(0x3a9f22b4), f32::from_bits(0x3ac6eb61), f32::from_bits(0x3aeeb40f), f32::from_bits(0x3b0b3e5e),
    f32::from_bits(0x3b1f22b4), f32::from_bits(0x3b33070b), f32::from_bits(0x3b46eb61), f32::from_bits(0x3b5b51a9),
    f32::from_bits(0x3b70f162), f32::from_bits(0x3b83e19c), f32::from_bits(0x3b8fe5e5), f32::from_bits(0x3b9c87ce),
    f32::from_bits(0x3ba9c98d), f32::from_bits(0x3bb7ad51), f32::from_bits(0x3bc6353a), f32::from_bits(0x3bd5635b),
    f32::from_bits(0x3be539ca), f32::from_bits(0x3bf5ba84), f32::from_bits(0x3c0373c5), f32::from_bits(0x3c0c6165),
    f32::from_bits(0x3c15a71b), f32::from_bits(0x3c1f45d7), f32::from_bits(0x3c293e86), f32::from_bits(0x3c339212),
    f32::from_bits(0x3c3e4163), f32::from_bits(0x3c494d5d), f32::from_bits(0x3c54b6de), f32::from_bits(0x3c607ec9),
    f32::from_bits(0x3c6ca5f0), f32::from_bits(0x3c792d30), f32::from_bits(0x3c830aae), f32::from_bits(0x3c89afa2),
    f32::from_bits(0x3c9085de), f32::from_bits(0x3c978dc6), f32::from_bits(0x3c9ec7c0), f32::from_bits(0x3ca63430),
    f32::from_bits(0x3cadd379), f32::from_bits(0x3cb5a5fb), f32::from_bits(0x3cbdac1a), f32::from_bits(0x3cc5e632),
    f32::from_bits(0x3cce54a3), f32::from_bits(0x3cd6f7ca), f32::from_bits(0x3cdfd005), f32::from_bits(0x3ce8ddae),
    f32::from_bits(0x3cf22123), f32::from_bits(0x3cfb9ab9), f32::from_bits(0x3d02a565), f32::from_bits(0x3d0798d8),
    f32::from_bits(0x3d0ca7e2), f32::from_bits(0x3d11d2aa), f32::from_bits(0x3d171961), f32::from_bits(0x3d1c7c2d),
    f32::from_bits(0x3d21fb38), f32::from_bits(0x3d2796af), f32::from_bits(0x3d2d4eb9), f32::from_bits(0x3d332380),
    f32::from_bits(0x3d39152a), f32::from_bits(0x3d3f23e4), f32::from_bits(0x3d454fd2), f32::from_bits(0x3d4b991e),
    f32::from_bits(0x3d51ffee), f32::from_bits(0x3d588469), f32::from_bits(0x3d5f26b9), f32::from_bits(0x3d65e702),
    f32::from_bits(0x3d6cc567), f32::from_bits(0x3d73c212), f32::from_bits(0x3d7add2a), f32::from_bits(0x3d810b69),
    f32::from_bits(0x3d84b795), f32::from_bits(0x3d887331), f32::from_bits(0x3d8c3e4b), f32::from_bits(0x3d9018f8),
    f32::from_bits(0x3d940347), f32::from_bits(0x3d97fd4c), f32::from_bits(0x3d9c0719), f32::from_bits(0x3da020be),
    f32::from_bits(0x3da44a4f), f32::from_bits(0x3da883da), f32::from_bits(0x3daccd74), f32::from_bits(0x3db1272b),
    f32::from_bits(0x3db59114), f32::from_bits(0x3dba0b3d), f32::from_bits(0x3dbe95b6), f32::from_bits(0x3dc33093),
    f32::from_bits(0x3dc7dbe5), f32::from_bits(0x3dcc97b9), f32::from_bits(0x3dd1641f), f32::from_bits(0x3dd6412d),
    f32::from_bits(0x3ddb2ef2), f32::from_bits(0x3de02d79), f32::from_bits(0x3de53cd6), f32::from_bits(0x3dea5d19),
    f32::from_bits(0x3def8e55), f32::from_bits(0x3df4d095), f32::from_bits(0x3dfa23ea), f32::from_bits(0x3dff8863),
    f32::from_bits(0x3e027f08), f32::from_bits(0x3e054281), f32::from_bits(0x3e080ea4), f32::from_bits(0x3e0ae378),
    f32::from_bits(0x3e0dc106), f32::from_bits(0x3e10a754), f32::from_bits(0x3e13966c), f32::from_bits(0x3e168e52),
    f32::from_bits(0x3e198f11), f32::from_bits(0x3e1c98ad), f32::from_bits(0x3e1fab31), f32::from_bits(0x3e22c6a2),
    f32::from_bits(0x3e25eb08), f32::from_bits(0x3e29186a), f32::from_bits(0x3e2c4ed0), f32::from_bits(0x3e2f8e42),
    f32::from_bits(0x3e32d6c6), f32::from_bits(0x3e362861), f32::from_bits(0x3e39831f), f32::from_bits(0x3e3ce704),
    f32::from_bits(0x3e405417), f32::from_bits(0x3e43ca61), f32::from_bits(0x3e4749e5), f32::from_bits(0x3e4ad2b0),
    f32::from_bits(0x3e4e64c3), f32::from_bits(0x3e52002b), f32::from_bits(0x3e55a4e8), f32::from_bits(0x3e595306),
    f32::from_bits(0x3e5d0a89), f32::from_bits(0x3e60cb7c), f32::from_bits(0x3e6495df), f32::from_bits(0x3e6869be),
    f32::from_bits(0x3e6c471e), f32::from_bits(0x3e702e08), f32::from_bits(0x3e741e7e), f32::from_bits(0x3e78188b),
    f32::from_bits(0x3e7c1c34), f32::from_bits(0x3e8014bf), f32::from_bits(0x3e82203a), f32::from_bits(0x3e84308c),
    f32::from_bits(0x3e8645b9), f32::from_bits(0x3e885fc3), f32::from_bits(0x3e8a7eb0), f32::from_bits(0x3e8ca282),
    f32::from_bits(0x3e8ecb3d), f32::from_bits(0x3e90f8e0), f32::from_bits(0x3e932b73), f32::from_bits(0x3e9562f8),
    f32::from_bits(0x3e979f70), f32::from_bits(0x3e99e0e0), f32::from_bits(0x3e9c274d), f32::from_bits(0x3e9e72b8),
    f32::from_bits(0x3ea0c321), f32::from_bits(0x3ea31892), f32::from_bits(0x3ea57308), f32::from_bits(0x3ea7d28a),
    f32::from_bits(0x3eaa3718), f32::from_bits(0x3eaca0b8), f32::from_bits(0x3eaf0f6a), f32::from_bits(0x3eb18333),
    f32::from_bits(0x3eb3fc16), f32::from_bits(0x3eb67a17), f32::from_bits(0x3eb8fd34), f32::from_bits(0x3ebb8578),
    f32::from_bits(0x3ebe12df), f32::from_bits(0x3ec0a570), f32::from_bits(0x3ec33d2b), f32::from_bits(0x3ec5da15),
    f32::from_bits(0x3ec87c30), f32::from_bits(0x3ecb2383), f32::from_bits(0x3ecdd009), f32::from_bits(0x3ed081cb),
    f32::from_bits(0x3ed338cc), f32::from_bits(0x3ed5f50a), f32::from_bits(0x3ed8b68a), f32::from_bits(0x3edb7d53),
    f32::from_bits(0x3ede4964), f32::from_bits(0x3ee11ac1), f32::from_bits(0x3ee3f16b), f32::from_bits(0x3ee6cd67),
    f32::from_bits(0x3ee9aeb5), f32::from_bits(0x3eec955d), f32::from_bits(0x3eef815d), f32::from_bits(0x3ef272bb),
    f32::from_bits(0x3ef56976), f32::from_bits(0x3ef86593), f32::from_bits(0x3efb6716), f32::from_bits(0x3efe6e01),
    f32::from_bits(0x3f00bd2c), f32::from_bits(0x3f02460d), f32::from_bits(0x3f03d1a5), f32::from_bits(0x3f055ff8),
    f32::from_bits(0x3f06f106), f32::from_bits(0x3f0884d0), f32::from_bits(0x3f0a1b56), f32::from_bits(0x3f0bb49b),
    f32::from_bits(0x3f0d50a0), f32::from_bits(0x3f0eef68), f32::from_bits(0x3f1090f1), f32::from_bits(0x3f12353e),
    f32::from_bits(0x3f13dc52), f32::from_bits(0x3f15862b), f32::from_bits(0x3f1732ce), f32::from_bits(0x3f18e238),
    f32::from_bits(0x3f1a9470), f32::from_bits(0x3f1c4972), f32::from_bits(0x3f1e0142), f32::from_bits(0x3f1fbbe0),
    f32::from_bits(0x3f21794f), f32::from_bits(0x3f23398f), f32::from_bits(0x3f24fca0), f32::from_bits(0x3f26c288),
    f32::from_bits(0x3f288b42), f32::from_bits(0x3f2a56d4), f32::from_bits(0x3f2c253d), f32::from_bits(0x3f2df680),
    f32::from_bits(0x3f2fca9d), f32::from_bits(0x3f31a197), f32::from_bits(0x3f337b6c), f32::from_bits(0x3f355820),
    f32::from_bits(0x3f3737b2), f32::from_bits(0x3f391a26), f32::from_bits(0x3f3aff7c), f32::from_bits(0x3f3ce7b3),
    f32::from_bits(0x3f3ed2d1), f32::from_bits(0x3f40c0d4), f32::from_bits(0x3f42b1be), f32::from_bits(0x3f44a58f),
    f32::from_bits(0x3f469c4c), f32::from_bits(0x3f4895f1), f32::from_bits(0x3f4a9283), f32::from_bits(0x3f4c9202),
    f32::from_bits(0x3f4e946f), f32::from_bits(0x3f5099cc), f32::from_bits(0x3f52a21a), f32::from_bits(0x3f54ad59),
    f32::from_bits(0x3f56bb8a), f32::from_bits(0x3f58ccb2), f32::from_bits(0x3f5ae0ce), f32::from_bits(0x3f5cf7e1),
    f32::from_bits(0x3f5f11ed), f32::from_bits(0x3f612eef), f32::from_bits(0x3f634ef2), f32::from_bits(0x3f6571ec),
    f32::from_bits(0x3f6797e2), f32::from_bits(0x3f69c0d7), f32::from_bits(0x3f6beccc), f32::from_bits(0x3f6e1bc1),
    f32::from_bits(0x3f704db8), f32::from_bits(0x3f7282b1), f32::from_bits(0x3f74baad), f32::from_bits(0x3f76f5b0),
    f32::from_bits(0x3f7933b7), f32::from_bits(0x3f7b74c7), f32::from_bits(0x3f7db8df), f32::from_bits(0x3f800000),
];

/// Exact 108-element final-score weight table from `fast-ssim2` 0.9.0 (`weights.rs`).
#[rustfmt::skip]
const WEIGHT: [f64; 108] = [
    0.0,
    0.000_737_660_670_740_658_6,
    0.0,
    0.0,
    0.000_779_348_168_286_730_9,
    0.0,
    0.0,
    0.000_437_115_573_010_737_9,
    0.0,
    1.104_172_642_665_734_6,
    0.000_662_848_341_292_71,
    0.000_152_316_327_837_187_52,
    0.0,
    0.001_640_643_745_659_975_4,
    0.0,
    1.842_245_552_053_929_8,
    11.441_172_603_757_666,
    0.0,
    0.000_798_910_943_601_516_3,
    0.000_176_816_438_078_653,
    0.0,
    1.878_759_497_954_638_7,
    10.949_069_906_051_42,
    0.0,
    0.000_728_934_699_150_807_2,
    0.967_793_708_062_683_3,
    0.0,
    0.000_140_034_242_854_358_84,
    0.998_176_697_785_496_7,
    0.000_319_497_559_344_350_53,
    0.000_455_099_211_379_206_3,
    0.0,
    0.0,
    0.001_364_876_616_324_339_8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    7.466_890_328_078_848,
    0.0,
    17.445_833_984_131_262,
    0.000_623_560_163_404_146_6,
    0.0,
    0.0,
    6.683_678_146_179_332,
    0.000_377_244_079_796_112_96,
    1.027_889_937_768_264,
    225.205_153_008_492_74,
    0.0,
    0.0,
    19.213_238_186_143_016,
    0.001_140_152_458_661_836_1,
    0.001_237_755_635_509_985,
    176.393_175_984_506_94,
    0.0,
    0.0,
    24.433_009_998_704_76,
    0.285_208_026_121_177_57,
    0.000_448_543_692_383_340_8,
    0.0,
    0.0,
    0.0,
    34.779_063_444_837_72,
    44.835_625_328_877_896,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_868_055_657_329_169_8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_531_319_187_435_874_7,
    0.0,
    0.000_165_338_141_613_791_12,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_417_917_180_325_133_6,
    0.001_729_082_823_472_283_3,
    0.0,
    0.002_082_700_584_663_643_7,
    0.0,
    0.0,
    8.826_982_764_996_862,
    23.192_433_439_989_26,
    0.0,
    95.108_049_881_108_6,
    0.986_397_803_440_068_2,
    0.983_438_279_246_535_3,
    0.001_228_640_504_827_849_3,
    171.266_725_589_730_7,
    0.980_785_887_243_537_9,
    0.0,
    0.0,
    0.0,
    0.000_513_006_458_899_067_9,
    0.0,
    0.000_108_540_578_584_115_37,
];

#[derive(Clone, Copy)]
struct GaussianCoeffs {
    radius: i32,
    n2: [f32; 3],
    d1: [f32; 3],
    mul_in: [[f32; 4]; 3],
    mul_prev: [[f32; 4]; 3],
    mul_prev2: [[f32; 4]; 3],
}

/// Port of `CreateRecursiveGaussian` from `fast-ssim2` 0.9.0 (`pipeline/gauss.rs`).
fn create_recursive_gaussian(sigma: f64) -> GaussianCoeffs {
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    const K_PI: f64 = 3.141592653589793238;

    let radius = (3.2795 * sigma + 0.2546).round();
    let pi_div_2r = K_PI / (2.0 * radius);
    let omega = [pi_div_2r, 3.0 * pi_div_2r, 5.0 * pi_div_2r];

    let p_1 = 1.0 / (0.5 * omega[0]).tan();
    let p_3 = -1.0 / (0.5 * omega[1]).tan();
    let p_5 = 1.0 / (0.5 * omega[2]).tan();

    let r_1 = p_1 * p_1 / omega[0].sin();
    let r_3 = -p_3 * p_3 / omega[1].sin();
    let r_5 = p_5 * p_5 / omega[2].sin();

    let neg_half_sigma2 = -0.5 * sigma * sigma;
    let recip_radius = 1.0 / radius;
    let rho = [
        (neg_half_sigma2 * omega[0] * omega[0]).exp() * recip_radius,
        (neg_half_sigma2 * omega[1] * omega[1]).exp() * recip_radius,
        (neg_half_sigma2 * omega[2] * omega[2]).exp() * recip_radius,
    ];

    let d_13 = p_1 * r_3 - r_1 * p_3;
    let d_35 = p_3 * r_5 - r_3 * p_5;
    let d_51 = p_5 * r_1 - r_5 * p_1;

    let recip_d13 = 1.0 / d_13;
    let zeta_15 = d_35 * recip_d13;
    let zeta_35 = d_51 * recip_d13;

    let a = [p_1, p_3, p_5, r_1, r_3, r_5, zeta_15, zeta_35, 1.0];
    let t = [
        a[4] * a[8] - a[5] * a[7],
        a[2] * a[7] - a[1] * a[8],
        a[1] * a[5] - a[2] * a[4],
        a[5] * a[6] - a[3] * a[8],
        a[0] * a[8] - a[2] * a[6],
        a[2] * a[3] - a[0] * a[5],
        a[3] * a[7] - a[4] * a[6],
        a[1] * a[6] - a[0] * a[7],
        a[0] * a[4] - a[1] * a[3],
    ];
    let det = a[0] * t[0] + a[1] * t[3] + a[2] * t[6];
    let idet = 1.0 / det;
    let a_inv: [f64; 9] = std::array::from_fn(|i| t[i] * idet);

    let gamma = [
        1.0,
        radius * radius - sigma * sigma,
        zeta_15 * rho[0] + zeta_35 * rho[1] + rho[2],
    ];
    let mut beta = [0.0f64; 3];
    for (y, b) in beta.iter_mut().enumerate() {
        *b = a_inv[y * 3] * gamma[0] + a_inv[y * 3 + 1] * gamma[1] + a_inv[y * 3 + 2] * gamma[2];
    }

    let mut n2 = [0.0f32; 3];
    let mut d1 = [0.0f32; 3];
    let mut mul_in = [[0.0f32; 4]; 3];
    let mut mul_prev = [[0.0f32; 4]; 3];
    let mut mul_prev2 = [[0.0f32; 4]; 3];
    for i in 0..3 {
        let n2_i = -beta[i] * (omega[i] * (radius + 1.0)).cos();
        let d1_i = -2.0 * omega[i].cos();
        let d_2 = d1_i * d1_i;
        n2[i] = n2_i as f32;
        d1[i] = d1_i as f32;
        mul_prev[i] = [
            (-d1_i) as f32,
            (d_2 - 1.0) as f32,
            (-d_2 * d1_i + 2.0 * d1_i) as f32,
            (d_2 * d_2 - 3.0 * d_2 + 1.0) as f32,
        ];
        mul_prev2[i] = [
            -1.0,
            d1_i as f32,
            (-d_2 + 1.0) as f32,
            (d_2 * d1_i - 2.0 * d1_i) as f32,
        ];
        mul_in[i] = [
            n2_i as f32,
            (-d1_i * n2_i) as f32,
            (d_2 * n2_i - n2_i) as f32,
            (-d_2 * d1_i * n2_i + 2.0 * d1_i * n2_i) as f32,
        ];
    }

    GaussianCoeffs {
        radius: radius as i32,
        n2,
        d1,
        mul_in,
        mul_prev,
        mul_prev2,
    }
}

/// Lazily compiled WGSL pipelines for SSIMULACRA2.
pub(super) struct Ssim2GpuPipelines {
    linearize: wgpu::ComputePipeline,
    linearize_layout: wgpu::BindGroupLayout,
    downsample: wgpu::ComputePipeline,
    downsample_layout: wgpu::BindGroupLayout,
    xyb: wgpu::ComputePipeline,
    xyb_layout: wgpu::BindGroupLayout,
    blur_vert: wgpu::ComputePipeline,
    blur_vert_layout: wgpu::BindGroupLayout,
    blur_horiz: wgpu::ComputePipeline,
    blur_horiz_layout: wgpu::BindGroupLayout,
    transpose: wgpu::ComputePipeline,
    transpose_layout: wgpu::BindGroupLayout,
    maps_reduce: wgpu::ComputePipeline,
    maps_reduce_layout: wgpu::BindGroupLayout,
    lut_buffer: wgpu::Buffer,
    gauss: GaussianCoeffs,
}

impl Ssim2GpuPipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let make_pipeline = |label: &str,
                             source: &str,
                             entries: &[wgpu::BindGroupLayoutEntry]|
         -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (pipeline, layout)
        };

        let (linearize, linearize_layout) = make_pipeline(
            "smart-compress-ssim2-linearize",
            LINEARIZE_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        );
        let (downsample, downsample_layout) = make_pipeline(
            "smart-compress-ssim2-downsample",
            DOWNSAMPLE_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
            ],
        );
        let (xyb, xyb_layout) = make_pipeline(
            "smart-compress-ssim2-xyb",
            XYB_SHADER,
            &[storage_entry(0, false), uniform_entry(1)],
        );
        let (blur_vert, blur_vert_layout) = make_pipeline(
            "smart-compress-ssim2-blur-vert",
            BLUR_VERT_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        );
        let (blur_horiz, blur_horiz_layout) = make_pipeline(
            "smart-compress-ssim2-blur-horiz-4lane",
            BLUR_HORIZ_4LANE_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
            ],
        );
        let (transpose, transpose_layout) = make_pipeline(
            "smart-compress-ssim2-transpose",
            TRANSPOSE_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        );
        let (maps_reduce, maps_reduce_layout) = make_pipeline(
            "smart-compress-ssim2-maps-reduce",
            MAPS_REDUCE_SHADER,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
                uniform_entry(8),
            ],
        );

        let lut_bytes: Vec<u8> = LINEAR_LUT_U8.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lut_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smart-compress-ssim2-lut8"),
            contents: &lut_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            linearize,
            linearize_layout,
            downsample,
            downsample_layout,
            xyb,
            xyb_layout,
            blur_vert,
            blur_vert_layout,
            blur_horiz,
            blur_horiz_layout,
            transpose,
            transpose_layout,
            maps_reduce,
            maps_reduce_layout,
            lut_buffer,
            gauss: create_recursive_gaussian(1.5),
        }
    }

    fn pipeline(&self, kind: PassKind) -> &wgpu::ComputePipeline {
        match kind {
            PassKind::Linearize => &self.linearize,
            PassKind::Downsample => &self.downsample,
            PassKind::Xyb => &self.xyb,
            PassKind::BlurVert => &self.blur_vert,
            PassKind::BlurHoriz => &self.blur_horiz,
            PassKind::Transpose => &self.transpose,
            PassKind::MapsReduce => &self.maps_reduce,
        }
    }
}

#[derive(Clone, Copy)]
enum PassKind {
    Linearize,
    Downsample,
    Xyb,
    BlurVert,
    BlurHoriz,
    Transpose,
    MapsReduce,
}

struct PassStep {
    kind: PassKind,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32, u32),
}

struct RefScaleBuffers {
    xyb1: wgpu::Buffer,
    mu1: wgpu::Buffer,
    sigma1_sq: wgpu::Buffer,
}

struct ScaleMeta {
    width: u32,
    height: u32,
    num_workgroups: u32,
    out_base_f32: usize,
}

struct Ssim2Scratch {
    /// Holds all packed tiles when `num_tiles > 1` so a single host write feeds
    /// every tile via on-GPU DMA into `tile_upload`. `None` for single-tile.
    tiles_upload_buf: Option<wgpu::Buffer>,
    tile_upload: wgpu::Buffer,
    tile_bytes: u64,
    partials: wgpu::Buffer,
    readback: wgpu::Buffer,
    total_partials_bytes: u64,
    total_partials_f32: usize,
    /// Pre-recorded candidate scoring passes per tile (length = `num_tiles`).
    tile_steps: Vec<Vec<PassStep>>,
    /// Keep transient GPU scratch buffers alive for cached bind groups.
    _buffers: Vec<wgpu::Buffer>,
}

/// Reusable CPU staging buffer borrowed from [`GpuSsim2Reference::pack_pool`]
/// without holding any lock during pixel packing or GPU execution.
pub struct Ssim2PackBuf<'a> {
    pool: &'a Mutex<Vec<Vec<u8>>>,
    buf: Option<Vec<u8>>,
}

impl std::ops::Deref for Ssim2PackBuf<'_> {
    type Target = Vec<u8>;

    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("pack buffer present")
    }
}

impl std::ops::DerefMut for Ssim2PackBuf<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("pack buffer present")
    }
}

impl Drop for Ssim2PackBuf<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(buf);
        }
    }
}

/// Resident GPU SSIMULACRA2 reference pyramid(s) for a single source image.
///
/// Holds 1 tile for `<= 16 MP` images or up to 9 independent tiles for `> 16 MP`
/// images, sharing a single tile-sized scratch working set in VRAM so each tile
/// is scored independently without cross-tile pyramid or blur seams.
pub struct GpuSsim2Reference {
    width: u32,
    height: u32,
    num_tiles: usize,
    has_alpha: bool,
    /// `[tile][stack][scale]` reduction metadata.
    tile_scale_meta: Vec<Vec<Vec<ScaleMeta>>>,
    /// Kept alive for the cached bind groups in `scratch`.
    _ref_tiles: Vec<Vec<Vec<RefScaleBuffers>>>,
    scratch: Mutex<Ssim2Scratch>,
    /// Free-list of reusable RGBA8 staging buffers. Locked only to pop/push so
    /// parallel Rayon pixel packing never runs while holding `scratch` or
    /// `gpu_submit_lock`.
    pack_pool: Mutex<Vec<Vec<u8>>>,
}

impl GpuSsim2Reference {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn num_tiles(&self) -> usize {
        self.num_tiles
    }

    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// Borrows a reusable RGBA8 staging buffer for packing a candidate outside
    /// any GPU mutex.
    pub fn take_pack_buf(&self) -> Ssim2PackBuf<'_> {
        let buf = self
            .pack_pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop()
            .unwrap_or_default();
        Ssim2PackBuf {
            pool: &self.pack_pool,
            buf: Some(buf),
        }
    }
}

fn compute_scales(width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut scales = Vec::with_capacity(NUM_SCALES);
    let (mut w, mut h) = (width, height);
    let (mut gw, mut gh) = (width, height);
    for _ in 0..NUM_SCALES {
        if gw < 8 || gh < 8 {
            break;
        }
        scales.push((w, h));
        gw = w;
        gh = h;
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    scales
}

fn linearize_params(w: u32, h: u32, use_alpha: bool, bg: f32) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[0..4].copy_from_slice(&w.to_le_bytes());
    b[4..8].copy_from_slice(&h.to_le_bytes());
    b[8..12].copy_from_slice(&(w * h).to_le_bytes());
    b[12..16].copy_from_slice(&(u32::from(use_alpha)).to_le_bytes());
    b[16..20].copy_from_slice(&bg.to_le_bytes());
    b
}

fn downsample_params(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[0..4].copy_from_slice(&src_w.to_le_bytes());
    b[4..8].copy_from_slice(&src_h.to_le_bytes());
    b[8..12].copy_from_slice(&dst_w.to_le_bytes());
    b[12..16].copy_from_slice(&dst_h.to_le_bytes());
    b[16..20].copy_from_slice(&(src_w * src_h).to_le_bytes());
    b[20..24].copy_from_slice(&(dst_w * dst_h).to_le_bytes());
    b
}

fn xyb_params(npix: u32) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&npix.to_le_bytes());
    b
}

fn blur_params(w: u32, h: u32, mode: u32, g: GaussianCoeffs) -> [u8; 48] {
    let mut b = [0u8; 48];
    b[0..4].copy_from_slice(&w.to_le_bytes());
    b[4..8].copy_from_slice(&h.to_le_bytes());
    b[8..12].copy_from_slice(&(w * h).to_le_bytes());
    b[12..16].copy_from_slice(&mode.to_le_bytes());
    b[16..20].copy_from_slice(&g.radius.to_le_bytes());
    b[20..24].copy_from_slice(&g.n2[0].to_le_bytes());
    b[24..28].copy_from_slice(&g.n2[1].to_le_bytes());
    b[28..32].copy_from_slice(&g.n2[2].to_le_bytes());
    b[32..36].copy_from_slice(&g.d1[0].to_le_bytes());
    b[36..40].copy_from_slice(&g.d1[1].to_le_bytes());
    b[40..44].copy_from_slice(&g.d1[2].to_le_bytes());
    b
}

fn transpose_params(src_w: u32, src_h: u32, mode: u32) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&src_w.to_le_bytes());
    b[4..8].copy_from_slice(&src_h.to_le_bytes());
    b[8..12].copy_from_slice(&(src_w * src_h).to_le_bytes());
    b[12..16].copy_from_slice(&mode.to_le_bytes());
    b
}

fn horiz_blur_params(col_count: u32, length: u32, g: GaussianCoeffs) -> [u8; 160] {
    let mut b = [0u8; 160];
    b[0..4].copy_from_slice(&col_count.to_le_bytes());
    b[4..8].copy_from_slice(&length.to_le_bytes());
    b[8..12].copy_from_slice(&(col_count * length).to_le_bytes());
    b[12..16].copy_from_slice(&g.radius.to_le_bytes());
    let mut off = 16;
    for table in [&g.mul_in, &g.mul_prev, &g.mul_prev2] {
        for osc in table {
            for &val in osc {
                b[off..off + 4].copy_from_slice(&val.to_le_bytes());
                off += 4;
            }
        }
    }
    b
}

fn maps_params(npix: u32, num_workgroups: u32, out_base_f32: u32) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&npix.to_le_bytes());
    b[4..8].copy_from_slice(&num_workgroups.to_le_bytes());
    b[8..12].copy_from_slice(&out_base_f32.to_le_bytes());
    b
}

fn is_supported_8bit(image: &DynamicImage) -> bool {
    let color = image.color();
    color.bytes_per_pixel() == color.channel_count()
}

const PARALLEL_PACK_MIN_PIXELS: usize = 262_144;
const PACK_CHUNK_PIXELS: usize = 16_384;

pub fn pack_ssim2_rgba(image: &DynamicImage, pack_buf: &mut Vec<u8>) {
    let _ = pack_rgba8_into(image, pack_buf);
}

fn pack_rgba8_into<'a>(image: &'a DynamicImage, pack_buf: &'a mut Vec<u8>) -> &'a [u8] {
    match image {
        DynamicImage::ImageRgba8(img) => img.as_raw(),
        DynamicImage::ImageRgb8(img) => {
            let raw = img.as_raw();
            let npix = raw.len() / 3;
            let src = &raw[..npix * 3];
            let dst_len = npix * 4;
            if pack_buf.len() != dst_len {
                pack_buf.resize(dst_len, 255);
            }
            let pack_chunk = |dst_chunk: &mut [u8], src_chunk: &[u8]| {
                for (dst_px, src_px) in dst_chunk
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_chunk.as_chunks::<3>().0)
                {
                    *dst_px = [src_px[0], src_px[1], src_px[2], 255];
                }
            };
            if npix >= PARALLEL_PACK_MIN_PIXELS {
                pack_buf
                    .par_chunks_mut(PACK_CHUNK_PIXELS * 4)
                    .zip(src.par_chunks(PACK_CHUNK_PIXELS * 3))
                    .for_each(|(dst_chunk, src_chunk)| pack_chunk(dst_chunk, src_chunk));
            } else {
                pack_chunk(pack_buf, src);
            }
            pack_buf.as_slice()
        }
        DynamicImage::ImageLuma8(img) => {
            let src = img.as_raw();
            let npix = src.len();
            let dst_len = npix * 4;
            if pack_buf.len() != dst_len {
                pack_buf.resize(dst_len, 255);
            }
            let pack_chunk = |dst_chunk: &mut [u8], src_chunk: &[u8]| {
                for (dst_px, &l) in dst_chunk.as_chunks_mut::<4>().0.iter_mut().zip(src_chunk) {
                    *dst_px = [l, l, l, 255];
                }
            };
            if npix >= PARALLEL_PACK_MIN_PIXELS {
                pack_buf
                    .par_chunks_mut(PACK_CHUNK_PIXELS * 4)
                    .zip(src.par_chunks(PACK_CHUNK_PIXELS))
                    .for_each(|(dst_chunk, src_chunk)| pack_chunk(dst_chunk, src_chunk));
            } else {
                pack_chunk(pack_buf, src);
            }
            pack_buf.as_slice()
        }
        DynamicImage::ImageLumaA8(img) => {
            let raw = img.as_raw();
            let npix = raw.len() / 2;
            let src = &raw[..npix * 2];
            let dst_len = npix * 4;
            if pack_buf.len() != dst_len {
                pack_buf.resize(dst_len, 255);
            }
            let pack_chunk = |dst_chunk: &mut [u8], src_chunk: &[u8]| {
                for (dst_px, src_px) in dst_chunk
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_chunk.as_chunks::<2>().0)
                {
                    let l = src_px[0];
                    *dst_px = [l, l, l, src_px[1]];
                }
            };
            if npix >= PARALLEL_PACK_MIN_PIXELS {
                pack_buf
                    .par_chunks_mut(PACK_CHUNK_PIXELS * 4)
                    .zip(src.par_chunks(PACK_CHUNK_PIXELS * 2))
                    .for_each(|(dst_chunk, src_chunk)| pack_chunk(dst_chunk, src_chunk));
            } else {
                pack_chunk(pack_buf, src);
            }
            pack_buf.as_slice()
        }
        other => {
            let rgba = other.to_rgba8();
            pack_buf.clear();
            pack_buf.extend_from_slice(rgba.as_raw());
            pack_buf.as_slice()
        }
    }
}

fn estimate_vram_bytes(
    scales: &[(u32, u32)],
    num_stacks: usize,
    num_tiles: usize,
) -> (u64, u64, u64) {
    let (w0, h0) = scales[0];
    let npix0 = u64::from(w0) * u64::from(h0);
    let tile_upload_bytes = npix0.saturating_mul(4);
    let plane3_0 = npix0.saturating_mul(3 * 4);
    let plane3_1 = scales
        .get(1)
        .map_or(0, |&(w, h)| u64::from(w) * u64::from(h) * 3 * 4);
    let ref_stack_bytes: u64 = scales
        .iter()
        .map(|&(w, h)| u64::from(w) * u64::from(h) * 3 * 4 * 3)
        .sum();
    let total_ref = ref_stack_bytes
        .saturating_mul(num_stacks as u64)
        .saturating_mul(num_tiles as u64);
    let tiles_upload_bytes = if num_tiles > 1 {
        tile_upload_bytes.saturating_mul(num_tiles as u64)
    } else {
        0
    };
    // Scratch: upload(s) + lin_a + lin_b + mu2 + sigma2_sq + sigma12 + tmp_a + tmp_b
    let scratch_bytes = tile_upload_bytes
        .saturating_add(tiles_upload_bytes)
        .saturating_add(plane3_0.saturating_mul(6))
        .saturating_add(plane3_1);
    let largest_storage_buffer = plane3_0;
    let largest_buffer = plane3_0.max(tiles_upload_bytes).max(tile_upload_bytes);
    (
        total_ref.saturating_add(scratch_bytes),
        largest_storage_buffer,
        largest_buffer,
    )
}

fn make_storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

fn make_uniform(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

/// Separable Charalampidis IIR Gaussian matching `fast-ssim2` 0.9.0 exactly:
/// 1. Tiled transpose `(w, h) -> (h, w)` fusing optional `src_a * src_a` / `src_a * src_b`.
/// 2. Coalesced 4-lane unrolled horizontal IIR (`FastGaussian1D`) along original rows.
/// 3. Tiled transpose `(h, w) -> (w, h)`.
/// 4. Coalesced vertical IIR (`FastGaussianVertical`) along columns.
#[allow(clippy::too_many_arguments)]
fn encode_separable_blur(
    device: &wgpu::Device,
    pipelines: &Ssim2GpuPipelines,
    steps: &mut Vec<PassStep>,
    src_a: &wgpu::Buffer,
    src_b: &wgpu::Buffer,
    tmp_a: &wgpu::Buffer,
    tmp_b: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    w: u32,
    h: u32,
    mode: u32,
) {
    let g = pipelines.gauss;

    // 1. Transpose (w x h -> h x w into tmp_a) with optional product fused.
    let u_t1 = make_uniform(device, "ssim2-t1", &transpose_params(w, h, mode));
    let bg_t1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssim2-t1"),
        layout: &pipelines.transpose_layout,
        entries: &[
            bind_entry(0, src_a),
            bind_entry(1, src_b),
            bind_entry(2, tmp_a),
            bind_entry(3, &u_t1),
        ],
    });
    steps.push(PassStep {
        kind: PassKind::Transpose,
        bind_group: bg_t1,
        dispatch: (w.div_ceil(16), h.div_ceil(16), 3),
    });

    // 2. Coalesced 4-lane horizontal IIR on transposed buffer (h x w -> tmp_b).
    let u_bh = make_uniform(device, "ssim2-bh", &horiz_blur_params(h, w, g));
    let bg_bh = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssim2-bh"),
        layout: &pipelines.blur_horiz_layout,
        entries: &[
            bind_entry(0, tmp_a),
            bind_entry(1, tmp_b),
            bind_entry(2, &u_bh),
        ],
    });
    steps.push(PassStep {
        kind: PassKind::BlurHoriz,
        bind_group: bg_bh,
        dispatch: (h.div_ceil(64), 3, 1),
    });

    // 3. Transpose back (h x w -> w x h into tmp_a).
    let u_t2 = make_uniform(device, "ssim2-t2", &transpose_params(h, w, 0));
    let bg_t2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssim2-t2"),
        layout: &pipelines.transpose_layout,
        entries: &[
            bind_entry(0, tmp_b),
            bind_entry(1, tmp_b),
            bind_entry(2, tmp_a),
            bind_entry(3, &u_t2),
        ],
    });
    steps.push(PassStep {
        kind: PassKind::Transpose,
        bind_group: bg_t2,
        dispatch: (h.div_ceil(16), w.div_ceil(16), 3),
    });

    // 4. Coalesced vertical IIR (w x h -> dst, mode 0 = plain blur).
    let u_bv = make_uniform(device, "ssim2-bv", &blur_params(w, h, 0, g));
    let bg_bv = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssim2-bv"),
        layout: &pipelines.blur_vert_layout,
        entries: &[
            bind_entry(0, tmp_a),
            bind_entry(1, tmp_a),
            bind_entry(2, dst),
            bind_entry(3, &u_bv),
        ],
    });
    steps.push(PassStep {
        kind: PassKind::BlurVert,
        bind_group: bg_bv,
        dispatch: (w.div_ceil(64), 3, 1),
    });
}

fn dispatch_steps(
    encoder: &mut wgpu::CommandEncoder,
    pipelines: &Ssim2GpuPipelines,
    steps: &[PassStep],
    timer: Option<&GpuPassTimer>,
) {
    dispatch_steps_range(encoder, pipelines, steps, timer, true, true);
}

fn dispatch_steps_range(
    encoder: &mut wgpu::CommandEncoder,
    pipelines: &Ssim2GpuPipelines,
    steps: &[PassStep],
    timer: Option<&GpuPassTimer>,
    begin_timer: bool,
    end_timer: bool,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("smart-compress-ssim2-pass"),
        timestamp_writes: timer.and_then(|t| t.writes_range(begin_timer, end_timer)),
    });
    for step in steps {
        pass.set_pipeline(pipelines.pipeline(step.kind));
        pass.set_bind_group(0, &step.bind_group, &[]);
        pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, step.dispatch.2);
    }
}

/// Final SSIMULACRA2.1 score computed in `f64` from per-scale workgroup partial sums.
fn finalize_score_from_partials(partials: &[f32], stack_meta: &[ScaleMeta]) -> f64 {
    let mut ssim_agg: Vec<([f64; 6], [f64; 12])> = Vec::with_capacity(stack_meta.len());

    for meta in stack_meta {
        let npix = u64::from(meta.width) * u64::from(meta.height);
        let one_per_pixels = 1.0 / npix as f64;
        let nw = meta.num_workgroups as usize;
        let mut avg_ssim = [0.0f64; 6];
        let mut avg_edge = [0.0f64; 12];

        for c in 0..CHANNELS {
            let mut sums = [0.0f64; STATS_PER_CHANNEL];
            let chan_base = meta.out_base_f32 + c * nw * STATS_PER_CHANNEL;
            for wg in 0..nw {
                let row = &partials[chan_base + wg * STATS_PER_CHANNEL..][..STATS_PER_CHANNEL];
                for (acc, &val) in sums.iter_mut().zip(row) {
                    *acc += f64::from(val);
                }
            }
            avg_ssim[c * 2] = one_per_pixels * sums[0];
            avg_ssim[c * 2 + 1] = (one_per_pixels * sums[1]).sqrt().sqrt();
            avg_edge[c * 4] = one_per_pixels * sums[2];
            avg_edge[c * 4 + 1] = (one_per_pixels * sums[3]).sqrt().sqrt();
            avg_edge[c * 4 + 2] = one_per_pixels * sums[4];
            avg_edge[c * 4 + 3] = (one_per_pixels * sums[5]).sqrt().sqrt();
        }
        ssim_agg.push((avg_ssim, avg_edge));
    }

    let mut ssim = 0.0f64;
    let mut i = 0usize;
    for c in 0..CHANNELS {
        for (avg_ssim, avg_edge) in &ssim_agg {
            for n in 0..2 {
                ssim += WEIGHT[i] * avg_ssim[c * 2 + n].abs();
                i += 1;
                ssim += WEIGHT[i] * avg_edge[c * 4 + n].abs();
                i += 1;
                ssim += WEIGHT[i] * avg_edge[c * 4 + n + 2].abs();
                i += 1;
            }
        }
    }

    ssim *= 0.956_238_261_683_484_4;
    let ssim = 2.326_765_642_916_932 * ssim - 0.020_884_521_182_843_837 * ssim * ssim
        + 6.248_496_625_763_138e-05 * ssim * ssim * ssim;
    if ssim > 0.0 {
        100.0 - 10.0 * ssim.powf(0.627_633_646_783_138_7)
    } else {
        100.0
    }
}

impl GpuWgpuBackend {
    pub(super) fn ssim2_pipelines(&self) -> &Ssim2GpuPipelines {
        self.ssim2_pipelines
            .get_or_init(|| Ssim2GpuPipelines::new(&self.device))
    }

    /// Build a resident GPU SSIMULACRA2 reference pyramid for `metric_image`.
    ///
    /// Returns an error for images smaller than 8x8, non-8-bit images (16-bit
    /// or float), or when VRAM/binding limits would be exceeded, allowing the
    /// caller to fall back cleanly to CPU `fast-ssim2`.
    pub fn prepare_ssim2_reference(
        &self,
        metric_image: &DynamicImage,
        has_alpha: bool,
    ) -> anyhow::Result<GpuSsim2Reference> {
        let (width, height) = metric_image.dimensions();
        anyhow::ensure!(
            width >= 8 && height >= 8,
            "GPU SSIMULACRA2 requires images at least 8x8 (got {width}x{height})"
        );
        anyhow::ensure!(
            is_supported_8bit(metric_image),
            "GPU SSIMULACRA2 only supports 8-bit pixel formats (got {:?})",
            metric_image.color()
        );
        let mut pack_buf = Vec::new();
        let rgba_bytes = pack_rgba8_into(metric_image, &mut pack_buf);
        self.prepare_ssim2_reference_rgba(rgba_bytes, width, height, has_alpha)
    }

    /// Build a resident GPU SSIMULACRA2 reference pyramid from pre-packed RGBA8
    /// bytes. Performs no Rayon work, so it may safely run outside `metric_pool`
    /// while holding a single work-budget unit.
    pub fn prepare_ssim2_reference_rgba(
        &self,
        rgba_bytes: &[u8],
        width: u32,
        height: u32,
        has_alpha: bool,
    ) -> anyhow::Result<GpuSsim2Reference> {
        self.prepare_ssim2_tiles_rgba(rgba_bytes, width, height, 1, has_alpha)
    }

    /// Build `num_tiles` independent resident GPU SSIMULACRA2 reference pyramids
    /// sharing one tile-sized scratch working set. `tiles_rgba` holds `num_tiles`
    /// contiguous `tile_width x tile_height` RGBA8 buffers.
    pub fn prepare_ssim2_tiles_rgba(
        &self,
        tiles_rgba: &[u8],
        tile_width: u32,
        tile_height: u32,
        num_tiles: usize,
        has_alpha: bool,
    ) -> anyhow::Result<GpuSsim2Reference> {
        anyhow::ensure!(num_tiles >= 1, "GPU SSIMULACRA2 requires at least 1 tile");
        anyhow::ensure!(
            tile_width >= 8 && tile_height >= 8,
            "GPU SSIMULACRA2 requires images at least 8x8 (got {tile_width}x{tile_height})"
        );
        let tile_bytes = u64::from(tile_width) * u64::from(tile_height) * 4;
        let expected_bytes = tile_bytes
            .checked_mul(num_tiles as u64)
            .ok_or_else(|| anyhow::anyhow!("GPU SSIMULACRA2 tile buffer size overflow"))?;
        anyhow::ensure!(
            tiles_rgba.len() as u64 == expected_bytes,
            "GPU SSIMULACRA2 RGBA buffer length mismatch: expected {expected_bytes}, got {}",
            tiles_rgba.len()
        );

        let scales = compute_scales(tile_width, tile_height);
        let bgs: &[f32] = if has_alpha { &[0.1, 0.9] } else { &[0.5] };
        let (total_vram, largest_storage, largest_buffer) =
            estimate_vram_bytes(&scales, bgs.len(), num_tiles);
        anyhow::ensure!(
            largest_storage <= self.adapter_report.max_storage_buffer_binding_size,
            "GPU SSIMULACRA2 storage buffer ({largest_storage} bytes) exceeds adapter binding limit ({} bytes)",
            self.adapter_report.max_storage_buffer_binding_size
        );
        anyhow::ensure!(
            largest_buffer <= self.adapter_report.max_buffer_size,
            "GPU SSIMULACRA2 buffer ({largest_buffer} bytes) exceeds adapter max buffer size ({} bytes)",
            self.adapter_report.max_buffer_size
        );
        if let Some(cap) = self.max_vram_bytes {
            anyhow::ensure!(
                total_vram <= cap,
                "GPU SSIMULACRA2 working set ({total_vram} bytes) exceeds VRAM limit ({cap} bytes)"
            );
        }

        let pipelines = self.ssim2_pipelines();
        let npix0 = u64::from(tile_width) * u64::from(tile_height);
        let plane3_0_bytes = npix0 * 3 * 4;
        let plane3_1_bytes = scales
            .get(1)
            .map_or(16, |&(w, h)| u64::from(w) * u64::from(h) * 3 * 4);

        let tiles_upload_buf = (num_tiles > 1).then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smart-compress-ssim2-tiles-upload"),
                size: expected_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let tile_upload = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smart-compress-ssim2-upload"),
            size: tile_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lin_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssim2-lin-a"),
            size: plane3_0_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let lin_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssim2-lin-b"),
            size: plane3_1_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mu2 = make_storage(&self.device, "ssim2-mu2", plane3_0_bytes);
        let sigma2_sq = make_storage(&self.device, "ssim2-sigma2-sq", plane3_0_bytes);
        let sigma12 = make_storage(&self.device, "ssim2-sigma12", plane3_0_bytes);
        let tmp_a = make_storage(&self.device, "ssim2-tmp-a", plane3_0_bytes);
        let tmp_b = make_storage(&self.device, "ssim2-tmp-b", plane3_0_bytes);

        // Allocate independent reference scale buffers for every tile and stack.
        let mut ref_tiles: Vec<Vec<Vec<RefScaleBuffers>>> = Vec::with_capacity(num_tiles);
        for _ in 0..num_tiles {
            let mut ref_stacks: Vec<Vec<RefScaleBuffers>> = Vec::with_capacity(bgs.len());
            for _ in bgs {
                let mut stack_bufs = Vec::with_capacity(scales.len());
                for &(sw, sh) in &scales {
                    let s_bytes = u64::from(sw) * u64::from(sh) * 3 * 4;
                    let xyb1 = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("ssim2-ref-xyb1"),
                        size: s_bytes,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let mu1 = make_storage(&self.device, "ssim2-ref-mu1", s_bytes);
                    let sigma1_sq = make_storage(&self.device, "ssim2-ref-s11", s_bytes);
                    stack_bufs.push(RefScaleBuffers {
                        xyb1,
                        mu1,
                        sigma1_sq,
                    });
                }
                ref_stacks.push(stack_bufs);
            }
            ref_tiles.push(ref_stacks);
        }

        // Build every tile's reference pyramid independently in one command encoder.
        let mut ref_encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("smart-compress-ssim2-ref-encoder"),
            });
        for (tile_idx, ref_stacks) in ref_tiles.iter().enumerate() {
            if let Some(upload_all) = &tiles_upload_buf {
                ref_encoder.copy_buffer_to_buffer(
                    upload_all,
                    tile_idx as u64 * tile_bytes,
                    &tile_upload,
                    0,
                    tile_bytes,
                );
            }
            for (stack_idx, &bg) in bgs.iter().enumerate() {
                let u_lin = make_uniform(
                    &self.device,
                    "ssim2-ref-lin",
                    &linearize_params(tile_width, tile_height, has_alpha, bg),
                );
                let bg_lin = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ssim2-ref-lin"),
                    layout: &pipelines.linearize_layout,
                    entries: &[
                        bind_entry(0, &tile_upload),
                        bind_entry(1, &pipelines.lut_buffer),
                        bind_entry(2, &lin_a),
                        bind_entry(3, &u_lin),
                    ],
                });
                dispatch_steps(
                    &mut ref_encoder,
                    pipelines,
                    &[PassStep {
                        kind: PassKind::Linearize,
                        bind_group: bg_lin,
                        dispatch: ((npix0 as u32).div_ceil(256), 1, 1),
                    }],
                    None,
                );

                for (s, &(sw, sh)) in scales.iter().enumerate() {
                    let s_npix = sw * sh;
                    let s_bytes = u64::from(s_npix) * 3 * 4;
                    let (lin_curr, lin_next) = if s % 2 == 0 {
                        (&lin_a, &lin_b)
                    } else {
                        (&lin_b, &lin_a)
                    };
                    let rs = &ref_stacks[stack_idx][s];

                    if let Some(&(nw, nh)) = scales.get(s + 1) {
                        let u_ds = make_uniform(
                            &self.device,
                            "ssim2-ref-ds",
                            &downsample_params(sw, sh, nw, nh),
                        );
                        let bg_ds = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("ssim2-ref-ds"),
                            layout: &pipelines.downsample_layout,
                            entries: &[
                                bind_entry(0, lin_curr),
                                bind_entry(1, lin_next),
                                bind_entry(2, &u_ds),
                            ],
                        });
                        dispatch_steps(
                            &mut ref_encoder,
                            pipelines,
                            &[PassStep {
                                kind: PassKind::Downsample,
                                bind_group: bg_ds,
                                dispatch: (nw.div_ceil(16), nh.div_ceil(16), 3),
                            }],
                            None,
                        );
                    }

                    // Copy linear RGB to `rs.xyb1`, then convert `rs.xyb1` to XYB in place.
                    ref_encoder.copy_buffer_to_buffer(lin_curr, 0, &rs.xyb1, 0, s_bytes);

                    let mut scale_steps = Vec::with_capacity(9);
                    let u_xyb = make_uniform(&self.device, "ssim2-ref-xyb", &xyb_params(s_npix));
                    let bg_xyb = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ssim2-ref-xyb"),
                        layout: &pipelines.xyb_layout,
                        entries: &[bind_entry(0, &rs.xyb1), bind_entry(1, &u_xyb)],
                    });
                    scale_steps.push(PassStep {
                        kind: PassKind::Xyb,
                        bind_group: bg_xyb,
                        dispatch: (s_npix.div_ceil(256), 1, 1),
                    });

                    encode_separable_blur(
                        &self.device,
                        pipelines,
                        &mut scale_steps,
                        &rs.xyb1,
                        &rs.xyb1,
                        &tmp_a,
                        &tmp_b,
                        &rs.mu1,
                        sw,
                        sh,
                        0,
                    );
                    encode_separable_blur(
                        &self.device,
                        pipelines,
                        &mut scale_steps,
                        &rs.xyb1,
                        &rs.xyb1,
                        &tmp_a,
                        &tmp_b,
                        &rs.sigma1_sq,
                        sw,
                        sh,
                        1,
                    );
                    dispatch_steps(&mut ref_encoder, pipelines, &scale_steps, None);
                }
            }
        }
        {
            let _gpu_guard = self
                .gpu_submit_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let upload_target = tiles_upload_buf.as_ref().unwrap_or(&tile_upload);
            self.queue.write_buffer(upload_target, 0, tiles_rgba);
            let submission = self.queue.submit([ref_encoder.finish()]);
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .map_err(anyhow::Error::from)?;
        }

        // Pre-compute partial-sums layout & pre-record ALL candidate scoring steps.
        let mut tile_scale_meta: Vec<Vec<Vec<ScaleMeta>>> = Vec::with_capacity(num_tiles);
        let mut total_partials_f32 = 0usize;
        for _ in 0..num_tiles {
            let mut scale_meta: Vec<Vec<ScaleMeta>> = Vec::with_capacity(bgs.len());
            for _ in bgs {
                let mut meta = Vec::with_capacity(scales.len());
                for &(sw, sh) in &scales {
                    let s_npix = sw * sh;
                    let num_wg = s_npix
                        .div_ceil(REDUCE_WORKGROUP_SIZE)
                        .clamp(1, MAX_REDUCE_WORKGROUPS);
                    meta.push(ScaleMeta {
                        width: sw,
                        height: sh,
                        num_workgroups: num_wg,
                        out_base_f32: total_partials_f32,
                    });
                    total_partials_f32 += num_wg as usize * CHANNELS * STATS_PER_CHANNEL;
                }
                scale_meta.push(meta);
            }
            tile_scale_meta.push(scale_meta);
        }

        let total_partials_bytes = (total_partials_f32 * std::mem::size_of::<f32>()) as u64;
        let partials = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smart-compress-ssim2-partials"),
            size: total_partials_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smart-compress-ssim2-readback"),
            size: total_partials_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut tile_steps: Vec<Vec<PassStep>> = Vec::with_capacity(num_tiles);
        for (tile_idx, ref_stacks) in ref_tiles.iter().enumerate() {
            let mut cand_steps = Vec::new();
            for (stack_idx, &bg) in bgs.iter().enumerate() {
                let u_lin = make_uniform(
                    &self.device,
                    "ssim2-cand-lin",
                    &linearize_params(tile_width, tile_height, has_alpha, bg),
                );
                let bg_lin = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ssim2-cand-lin"),
                    layout: &pipelines.linearize_layout,
                    entries: &[
                        bind_entry(0, &tile_upload),
                        bind_entry(1, &pipelines.lut_buffer),
                        bind_entry(2, &lin_a),
                        bind_entry(3, &u_lin),
                    ],
                });
                cand_steps.push(PassStep {
                    kind: PassKind::Linearize,
                    bind_group: bg_lin,
                    dispatch: ((npix0 as u32).div_ceil(256), 1, 1),
                });

                for (s, &(sw, sh)) in scales.iter().enumerate() {
                    let s_npix = sw * sh;
                    let (lin_curr, lin_next) = if s % 2 == 0 {
                        (&lin_a, &lin_b)
                    } else {
                        (&lin_b, &lin_a)
                    };
                    let rs = &ref_stacks[stack_idx][s];
                    let meta = &tile_scale_meta[tile_idx][stack_idx][s];

                    if let Some(&(nw, nh)) = scales.get(s + 1) {
                        let u_ds = make_uniform(
                            &self.device,
                            "ssim2-cand-ds",
                            &downsample_params(sw, sh, nw, nh),
                        );
                        let bg_ds = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("ssim2-cand-ds"),
                            layout: &pipelines.downsample_layout,
                            entries: &[
                                bind_entry(0, lin_curr),
                                bind_entry(1, lin_next),
                                bind_entry(2, &u_ds),
                            ],
                        });
                        cand_steps.push(PassStep {
                            kind: PassKind::Downsample,
                            bind_group: bg_ds,
                            dispatch: (nw.div_ceil(16), nh.div_ceil(16), 3),
                        });
                    }

                    // In-place linear RGB -> positive XYB (now `lin_curr` holds `xyb2`).
                    let u_xyb = make_uniform(&self.device, "ssim2-cand-xyb", &xyb_params(s_npix));
                    let bg_xyb = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ssim2-cand-xyb"),
                        layout: &pipelines.xyb_layout,
                        entries: &[bind_entry(0, lin_curr), bind_entry(1, &u_xyb)],
                    });
                    cand_steps.push(PassStep {
                        kind: PassKind::Xyb,
                        bind_group: bg_xyb,
                        dispatch: (s_npix.div_ceil(256), 1, 1),
                    });

                    encode_separable_blur(
                        &self.device,
                        pipelines,
                        &mut cand_steps,
                        lin_curr,
                        lin_curr,
                        &tmp_a,
                        &tmp_b,
                        &mu2,
                        sw,
                        sh,
                        0,
                    );
                    encode_separable_blur(
                        &self.device,
                        pipelines,
                        &mut cand_steps,
                        lin_curr,
                        lin_curr,
                        &tmp_a,
                        &tmp_b,
                        &sigma2_sq,
                        sw,
                        sh,
                        1,
                    );
                    encode_separable_blur(
                        &self.device,
                        pipelines,
                        &mut cand_steps,
                        &rs.xyb1,
                        lin_curr,
                        &tmp_a,
                        &tmp_b,
                        &sigma12,
                        sw,
                        sh,
                        2,
                    );

                    let u_maps = make_uniform(
                        &self.device,
                        "ssim2-maps",
                        &maps_params(s_npix, meta.num_workgroups, meta.out_base_f32 as u32),
                    );
                    let bg_maps = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ssim2-maps"),
                        layout: &pipelines.maps_reduce_layout,
                        entries: &[
                            bind_entry(0, &rs.mu1),
                            bind_entry(1, &mu2),
                            bind_entry(2, &rs.sigma1_sq),
                            bind_entry(3, &sigma2_sq),
                            bind_entry(4, &sigma12),
                            bind_entry(5, &rs.xyb1),
                            bind_entry(6, lin_curr),
                            bind_entry(7, &partials),
                            bind_entry(8, &u_maps),
                        ],
                    });
                    cand_steps.push(PassStep {
                        kind: PassKind::MapsReduce,
                        bind_group: bg_maps,
                        dispatch: (meta.num_workgroups, 3, 1),
                    });
                }
            }
            tile_steps.push(cand_steps);
        }

        Ok(GpuSsim2Reference {
            width: tile_width,
            height: tile_height,
            num_tiles,
            has_alpha,
            tile_scale_meta,
            _ref_tiles: ref_tiles,
            scratch: Mutex::new(Ssim2Scratch {
                tiles_upload_buf,
                tile_upload,
                tile_bytes,
                partials,
                readback,
                total_partials_bytes,
                total_partials_f32,
                tile_steps,
                _buffers: vec![lin_a, lin_b, mu2, sigma2_sq, sigma12, tmp_a, tmp_b],
            }),
            pack_pool: Mutex::new(Vec::new()),
        })
    }

    /// Score `metric_candidate` against a resident [`GpuSsim2Reference`].
    ///
    /// Packs non-RGBA8 candidates outside `reference.scratch` and
    /// `gpu_submit_lock`, so parallel Rayon packing can never re-enter either
    /// lock via work-stealing.
    pub fn score_ssim2_with_reference(
        &self,
        reference: &GpuSsim2Reference,
        metric_candidate: &DynamicImage,
    ) -> anyhow::Result<(f32, GpuTimingBreakdown)> {
        let dims = metric_candidate.dimensions();
        if dims != (reference.width, reference.height) {
            return Err(MetricError::DimensionMismatch {
                original: (reference.width, reference.height),
                candidate: dims,
            }
            .into());
        }
        anyhow::ensure!(
            is_supported_8bit(metric_candidate),
            "GPU SSIMULACRA2 only supports 8-bit pixel formats (got {:?})",
            metric_candidate.color()
        );

        let pack_start = Instant::now();
        let mut pack_guard = None;
        let rgba_bytes: &[u8] = match metric_candidate {
            DynamicImage::ImageRgba8(img) => img.as_raw(),
            _ => {
                let guard = pack_guard.insert(reference.take_pack_buf());
                pack_rgba8_into(metric_candidate, guard)
            }
        };
        let pack_ms = pack_start.elapsed().as_millis() as u64;
        self.score_ssim2_with_reference_rgba(reference, rgba_bytes, dims, pack_ms)
    }

    /// Score pre-packed RGBA8 candidate bytes against a single-tile resident
    /// [`GpuSsim2Reference`]. Performs no Rayon work while holding any lock.
    pub fn score_ssim2_with_reference_rgba(
        &self,
        reference: &GpuSsim2Reference,
        rgba_bytes: &[u8],
        dims: (u32, u32),
        pre_upload_ms: u64,
    ) -> anyhow::Result<(f32, GpuTimingBreakdown)> {
        self.score_ssim2_tiles_rgba(reference, rgba_bytes, dims, 1, pre_upload_ms)
    }

    /// Score `num_tiles` contiguous pre-packed RGBA8 candidate tiles against a
    /// resident [`GpuSsim2Reference`] in one upload, one command submission, and
    /// one readback. Performs no Rayon work while holding any lock.
    pub fn score_ssim2_tiles_rgba(
        &self,
        reference: &GpuSsim2Reference,
        tiles_rgba: &[u8],
        tile_dims: (u32, u32),
        num_tiles: usize,
        pre_upload_ms: u64,
    ) -> anyhow::Result<(f32, GpuTimingBreakdown)> {
        if tile_dims != (reference.width, reference.height) {
            return Err(MetricError::DimensionMismatch {
                original: (reference.width, reference.height),
                candidate: tile_dims,
            }
            .into());
        }
        anyhow::ensure!(
            num_tiles == reference.num_tiles,
            "GPU SSIMULACRA2 tile count mismatch: expected {}, got {num_tiles}",
            reference.num_tiles
        );
        let expected_bytes = u64::from(tile_dims.0) * u64::from(tile_dims.1) * 4 * num_tiles as u64;
        anyhow::ensure!(
            tiles_rgba.len() as u64 == expected_bytes,
            "GPU SSIMULACRA2 RGBA buffer length mismatch: expected {expected_bytes}, got {}",
            tiles_rgba.len()
        );

        let pipelines = self.ssim2_pipelines();
        let timer = self.pass_timer();
        let (upload_ms, compute_ms, readback_ms, partials) = {
            let scratch = reference
                .scratch
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU SSIMULACRA2 scratch lock poisoned"))?;
            let _gpu_guard = self
                .gpu_submit_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let upload_start = Instant::now();
            let upload_target = scratch
                .tiles_upload_buf
                .as_ref()
                .unwrap_or(&scratch.tile_upload);
            self.queue.write_buffer(upload_target, 0, tiles_rgba);
            let upload_ms = pre_upload_ms.saturating_add(upload_start.elapsed().as_millis() as u64);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("smart-compress-ssim2-cand-encoder"),
                });
            let n_tiles = scratch.tile_steps.len();
            for (tile_idx, steps) in scratch.tile_steps.iter().enumerate() {
                if let Some(upload_all) = &scratch.tiles_upload_buf {
                    encoder.copy_buffer_to_buffer(
                        upload_all,
                        tile_idx as u64 * scratch.tile_bytes,
                        &scratch.tile_upload,
                        0,
                        scratch.tile_bytes,
                    );
                }
                dispatch_steps_range(
                    &mut encoder,
                    pipelines,
                    steps,
                    timer.as_ref(),
                    tile_idx == 0,
                    tile_idx + 1 == n_tiles,
                );
            }
            if let Some(timer) = &timer {
                timer.resolve(&mut encoder);
            }
            encoder.copy_buffer_to_buffer(
                &scratch.partials,
                0,
                &scratch.readback,
                0,
                scratch.total_partials_bytes,
            );

            let compute_start = Instant::now();
            let submission = self.queue.submit([encoder.finish()]);

            let slice = scratch.readback.slice(..scratch.total_partials_bytes);
            let (sender, receiver) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            struct UnmapGuard<'a>(&'a wgpu::Buffer);
            impl Drop for UnmapGuard<'_> {
                fn drop(&mut self) {
                    self.0.unmap();
                }
            }
            let unmap_guard = UnmapGuard(&scratch.readback);
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .map_err(anyhow::Error::from)?;
            let compute_ms = compute_start.elapsed().as_millis() as u64;

            let readback_start = Instant::now();
            receiver.recv()??;
            let mapped = slice.get_mapped_range();
            let mut partials = Vec::with_capacity(scratch.total_partials_f32);
            for chunk in mapped.as_chunks::<4>().0 {
                partials.push(f32::from_le_bytes(*chunk));
            }
            drop(mapped);
            drop(unmap_guard);
            let readback_ms = readback_start.elapsed().as_millis() as u64;
            (upload_ms, compute_ms, readback_ms, partials)
        };

        let tile_scores: Vec<f64> = reference
            .tile_scale_meta
            .iter()
            .map(|stacks| {
                stacks
                    .iter()
                    .map(|stack| finalize_score_from_partials(&partials, stack))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let score = aggregate_tile_scores(&tile_scores) as f32;

        let timestamp_ns = timer.as_ref().and_then(|t| self.pass_nanos(t).ok());
        Ok((
            score,
            GpuTimingBreakdown {
                upload_ms: Some(upload_ms),
                transform_ms: None,
                compute_ms: Some(compute_ms),
                readback_ms: Some(readback_ms),
                timestamp_ns,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use fast_ssim2::{PixelDescriptor, PixelSlice, Ssimulacra2Reference};
    use image::{DynamicImage, GenericImageView, RgbImage, Rgba, RgbaImage};

    use super::*;
    use crate::scoring::gpu_or_skip;

    fn cpu_ssim2(original: &DynamicImage, candidate: &DynamicImage) -> f32 {
        let to_slice_buf = |img: &DynamicImage| -> (Vec<u8>, usize, PixelDescriptor) {
            let color = img.color();
            if color.has_alpha() {
                (img.to_rgba8().into_raw(), 4, PixelDescriptor::RGBA8_SRGB)
            } else {
                (img.to_rgb8().into_raw(), 3, PixelDescriptor::RGB8_SRGB)
            }
        };
        let (w, h) = original.dimensions();
        let (o_bytes, o_bpp, o_desc) = to_slice_buf(original);
        let (c_bytes, c_bpp, c_desc) = to_slice_buf(candidate);
        let o_slice = PixelSlice::new(&o_bytes, w, h, w as usize * o_bpp, o_desc).unwrap();
        let c_slice = PixelSlice::new(&c_bytes, w, h, w as usize * c_bpp, c_desc).unwrap();
        let reference = Ssimulacra2Reference::new(&o_slice).unwrap();
        reference.compare(&c_slice).unwrap() as f32
    }

    fn make_pattern(w: u32, h: u32, shift: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let r = ((x
                .wrapping_mul(37)
                .wrapping_add(y.wrapping_mul(17))
                .wrapping_add(shift))
                % 256) as u8;
            let g = ((x.wrapping_mul(13) ^ y.wrapping_mul(29)).wrapping_add(shift * 3) % 256) as u8;
            let b = ((x.wrapping_add(y).wrapping_mul(19)).wrapping_add(shift * 7) % 256) as u8;
            image::Rgb([r, g, b])
        })
    }

    fn make_noisy_variant(src: &RgbImage, amount: i16) -> RgbImage {
        let (w, h) = src.dimensions();
        RgbImage::from_fn(w, h, |x, y| {
            let p = src.get_pixel(x, y);
            let hval = (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) % 3;
            let d = (hval as i16 - 1) * amount;
            let adj = |v: u8| (v as i16 + d).clamp(0, 255) as u8;
            image::Rgb([adj(p[0]), adj(p[1]), adj(p[2])])
        })
    }

    fn assert_parity(
        gpu: &GpuWgpuBackend,
        label: &str,
        orig: &DynamicImage,
        cand: &DynamicImage,
        has_alpha: bool,
        max_delta: f32,
    ) {
        let cpu = cpu_ssim2(orig, cand);
        let reference = gpu.prepare_ssim2_reference(orig, has_alpha).unwrap();
        let (gpu_score, timings) = gpu.score_ssim2_with_reference(&reference, cand).unwrap();
        let delta = (gpu_score - cpu).abs();
        eprintln!(
            "[{label}] {}x{} cpu={cpu:.4} gpu={gpu_score:.4} delta={delta:.5} upload={:?}ms compute={:?}ms readback={:?}ms ts_ms={:?}",
            orig.width(),
            orig.height(),
            timings.upload_ms,
            timings.compute_ms,
            timings.readback_ms,
            timings.timestamp_ns.map(|ns| ns as f64 / 1_000_000.0)
        );
        assert!(
            delta <= max_delta,
            "[{label}] GPU/CPU SSIMULACRA2 parity exceeded {max_delta}: cpu={cpu:.5} gpu={gpu_score:.5} delta={delta:.5}"
        );
    }

    fn sample_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("samples")
            .join("photos")
            .join(name)
    }

    #[test]
    fn gpu_ssim2_matches_fast_ssim2_on_identical_and_synthetic_images() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };

        for &(w, h) in &[(16, 16), (64, 64), (301, 157), (320, 240)] {
            let orig = DynamicImage::ImageRgb8(make_pattern(w, h, 0));
            let noisy = DynamicImage::ImageRgb8(make_noisy_variant(orig.as_rgb8().unwrap(), 10));
            let blurred = orig.blur(1.2);

            let reference = gpu.prepare_ssim2_reference(&orig, false).unwrap();
            let (id_score, _) = gpu.score_ssim2_with_reference(&reference, &orig).unwrap();
            assert!(
                (id_score - 100.0).abs() < 1e-4,
                "identical {w}x{h} should score 100.0, got {id_score}"
            );

            assert_parity(&gpu, "noisy", &orig, &noisy, false, 0.05);
            assert_parity(&gpu, "blurred", &orig, &blurred, false, 0.05);
        }
    }

    #[test]
    fn gpu_ssim2_matches_fast_ssim2_on_alpha_image() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };

        let w = 257_u32;
        let h = 193_u32;
        let orig = DynamicImage::ImageRgba8(RgbaImage::from_fn(w, h, |x, y| {
            let a = match (x / 64) % 4 {
                0 => 0,
                1 => 96,
                2 => 192,
                _ => 255,
            };
            Rgba([
                ((x * 3) % 256) as u8,
                ((y * 5) % 256) as u8,
                (((x ^ y) * 7) % 256) as u8,
                a,
            ])
        }));
        let cand = DynamicImage::ImageRgba8(RgbaImage::from_fn(w, h, |x, y| {
            let p = orig.as_rgba8().unwrap().get_pixel(x, y);
            Rgba([
                p[0].saturating_add(if (x + y) % 3 == 0 { 12 } else { 0 }),
                p[1].saturating_sub(if (x + y) % 5 == 0 { 8 } else { 0 }),
                p[2],
                if p[3] == 96 { 108 } else { p[3] },
            ])
        }));

        assert_parity(&gpu, "alpha", &orig, &cand, true, 0.05);
    }

    #[test]
    fn gpu_ssim2_rejects_small_and_16bit_images() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };

        let tiny = DynamicImage::ImageRgb8(RgbImage::new(7, 16));
        assert!(gpu.prepare_ssim2_reference(&tiny, false).is_err());

        let rgb16 = DynamicImage::ImageRgb16(image::ImageBuffer::new(16, 16));
        assert!(gpu.prepare_ssim2_reference(&rgb16, false).is_err());
    }

    #[test]
    fn gpu_ssim2_matches_and_benchmarks_real_photos() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };

        let mut max_delta = 0.0f32;
        for photo in ["picsum-63-1600x1067.jpg", "picsum-1015-4000x3000.jpg"] {
            let path = sample_path(photo);
            if !path.exists() {
                eprintln!("sample missing, skipping {photo}");
                continue;
            }
            let orig = image::open(&path).unwrap();
            let cand = orig.blur(0.8);
            let cpu_start = Instant::now();
            let cpu = cpu_ssim2(&orig, &cand);
            let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

            let prep_start = Instant::now();
            let reference = gpu.prepare_ssim2_reference(&orig, false).unwrap();
            let prep_ms = prep_start.elapsed().as_secs_f64() * 1000.0;

            // Warmup + timed run.
            let _ = gpu.score_ssim2_with_reference(&reference, &cand).unwrap();
            let t0 = Instant::now();
            let (gpu_score, timings) = gpu.score_ssim2_with_reference(&reference, &cand).unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let delta = (gpu_score - cpu).abs();
            max_delta = max_delta.max(delta);
            eprintln!(
                "[{photo}] {}x{} cpu={cpu:.4} ({cpu_ms:.1}ms incl ref) gpu={gpu_score:.4} delta={delta:.5} prep={prep_ms:.1}ms wall={wall_ms:.2}ms upload={:?}ms compute={:?}ms readback={:?}ms ts_ms={:?}",
                orig.width(),
                orig.height(),
                timings.upload_ms,
                timings.compute_ms,
                timings.readback_ms,
                timings.timestamp_ns.map(|ns| ns as f64 / 1_000_000.0)
            );
        }

        // Also report long-strip crops.
        let p63 = sample_path("picsum-63-1600x1067.jpg");
        if p63.exists() {
            let full = image::open(&p63).unwrap();
            for (name, cw, ch) in [
                ("crop-64x1067-tall", 64, 1067),
                ("crop-1600x64-wide", 1600, 64),
            ] {
                let o = full.crop_imm(0, 0, cw, ch);
                let c = o.blur(0.8);
                let cpu = cpu_ssim2(&o, &c);
                let r = gpu.prepare_ssim2_reference(&o, false).unwrap();
                let (gs, _) = gpu.score_ssim2_with_reference(&r, &c).unwrap();
                eprintln!(
                    "[{name}] {cw}x{ch} cpu={cpu:.5} gpu={gs:.5} delta={:.5}",
                    (gs - cpu).abs()
                );
            }
        }
        assert!(
            max_delta <= 0.05,
            "GPU/CPU SSIMULACRA2 parity exceeded 0.05: max_delta={max_delta:.5}"
        );
    }

    #[test]
    fn concurrent_rgb8_scoring_on_shared_reference_inside_small_rayon_pool_does_not_deadlock() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };
        // Larger than PARALLEL_PACK_MIN_PIXELS (262_144) so pack_rgba8_into
        // uses Rayon par_chunks_mut. Previously this self-deadlocked when a
        // worker holding `reference.scratch` stole another caller's job on the
        // same pool.
        let orig = DynamicImage::ImageRgb8(make_pattern(1024, 1024, 1));
        let cand = DynamicImage::ImageRgb8(make_noisy_variant(orig.as_rgb8().unwrap(), 4));
        let reference = gpu.prepare_ssim2_reference(&orig, false).unwrap();
        let (baseline, _) = gpu.score_ssim2_with_reference(&reference, &cand).unwrap();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let scores: Mutex<Vec<f32>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let gpu = &gpu;
                let reference = &reference;
                let cand = &cand;
                let pool = &pool;
                let scores = &scores;
                scope.spawn(move || {
                    for _ in 0..3 {
                        let (score, _) = pool
                            .install(|| gpu.score_ssim2_with_reference(reference, cand))
                            .unwrap();
                        scores.lock().unwrap().push(score);
                    }
                });
            }
        });
        let scores = scores.into_inner().unwrap();
        assert_eq!(scores.len(), 24);
        for score in scores {
            assert!(
                (score - baseline).abs() < 1e-4,
                "concurrent score {score} differed from baseline {baseline}"
            );
        }
    }

    #[test]
    fn gpu_ssim2_independent_tiles_match_cpu_and_eliminate_cross_tile_seams() {
        let Some(gpu) = gpu_or_skip(GpuWgpuBackend::new()) else {
            return;
        };

        // 4 tiles with sharply different base luminances (simulating high-contrast
        // tile borders where stitching would create huge artificial step seams).
        let tw = 128_u32;
        let th = 128_u32;
        let orig_tiles: Vec<DynamicImage> = [0_u32, 80, 160, 230]
            .into_iter()
            .map(|bias| {
                DynamicImage::ImageRgb8(RgbImage::from_fn(tw, th, |x, y| {
                    let base = bias as u8;
                    let pat = (((x * 7 + y * 13) % 24) as u8).saturating_sub(12);
                    image::Rgb([
                        base.saturating_add(pat),
                        base.saturating_sub(pat / 2),
                        base.saturating_add(pat / 2),
                    ])
                }))
            })
            .collect();
        let cand_tiles: Vec<DynamicImage> = orig_tiles
            .iter()
            .enumerate()
            .map(|(i, img)| {
                DynamicImage::ImageRgb8(make_noisy_variant(
                    img.as_rgb8().unwrap(),
                    (i as i16 + 1) * 4,
                ))
            })
            .collect();

        let pack_all = |imgs: &[DynamicImage]| -> Vec<u8> {
            let mut out = Vec::new();
            let mut tmp = Vec::new();
            for img in imgs {
                let bytes = pack_rgba8_into(img, &mut tmp);
                out.extend_from_slice(bytes);
            }
            out
        };
        let orig_packed = pack_all(&orig_tiles);
        let cand_packed = pack_all(&cand_tiles);

        let gpu_ref = gpu
            .prepare_ssim2_tiles_rgba(&orig_packed, tw, th, orig_tiles.len(), false)
            .unwrap();
        let (gpu_score, _) = gpu
            .score_ssim2_tiles_rgba(&gpu_ref, &cand_packed, (tw, th), cand_tiles.len(), 0)
            .unwrap();

        let cpu_per_tile: Vec<f64> = orig_tiles
            .iter()
            .zip(cand_tiles.iter())
            .map(|(o, c)| f64::from(cpu_ssim2(o, c)))
            .collect();
        let cpu_expected = aggregate_tile_scores(&cpu_per_tile) as f32;
        let delta = (gpu_score - cpu_expected).abs();
        assert!(
            delta <= 0.05,
            "tiled GPU/CPU parity exceeded 0.05: cpu={cpu_expected:.5} gpu={gpu_score:.5} delta={delta:.5}"
        );

        // Also verify identical tiles score exactly 100.0.
        let (id_score, _) = gpu
            .score_ssim2_tiles_rgba(&gpu_ref, &orig_packed, (tw, th), orig_tiles.len(), 0)
            .unwrap();
        assert!(
            (id_score - 100.0).abs() < 1e-4,
            "identical tiles should score 100.0, got {id_score}"
        );

        // Verify real >16 MP photo (17.9 MP -> 9 independent 1024x1024 tiles)
        // matches CPU fast-ssim2 within 0.05 without cross-tile seam bias.
        let large_path = sample_path("picsum-1043-5184x3456.jpg");
        if large_path.exists() {
            let orig = image::open(&large_path).unwrap();
            let tiles = crate::scoring::select_metric_tiles(&orig);
            assert_eq!(tiles.len(), 9);
            let mut orig_buf = Vec::new();
            let mut cand_buf = Vec::new();
            crate::scoring::extract_tiles_rgba_into(&orig, &tiles, &mut orig_buf);
            // Degrade tile 4's pixels to verify independent scoring catches it.
            let mut cand_rgb = orig.to_rgb8();
            let t4 = tiles[4];
            for y in t4.y..t4.y + t4.height {
                for x in t4.x..t4.x + t4.width {
                    let p = cand_rgb.get_pixel_mut(x, y);
                    p[0] = p[0].saturating_add(12);
                    p[1] = p[1].saturating_sub(10);
                }
            }
            let cand = DynamicImage::ImageRgb8(cand_rgb);
            crate::scoring::extract_tiles_rgba_into(&cand, &tiles, &mut cand_buf);

            let gpu_ref = gpu
                .prepare_ssim2_tiles_rgba(
                    &orig_buf,
                    tiles[0].width,
                    tiles[0].height,
                    tiles.len(),
                    false,
                )
                .unwrap();
            let (gpu_large, _) = gpu
                .score_ssim2_tiles_rgba(
                    &gpu_ref,
                    &cand_buf,
                    (tiles[0].width, tiles[0].height),
                    tiles.len(),
                    0,
                )
                .unwrap();
            let cpu_scores: Vec<f64> = tiles
                .iter()
                .map(|&rect| {
                    let ot = crate::scoring::extract_tile_image(&orig, rect);
                    let ct = crate::scoring::extract_tile_image(&cand, rect);
                    f64::from(cpu_ssim2(&ot, &ct))
                })
                .collect();
            let cpu_large = aggregate_tile_scores(&cpu_scores) as f32;
            let delta = (gpu_large - cpu_large).abs();
            assert!(
                delta <= 0.05,
                "17.9 MP tiled GPU/CPU parity exceeded 0.05: cpu={cpu_large:.5} gpu={gpu_large:.5} delta={delta:.5}"
            );
            assert!(
                gpu_large < 95.0,
                "degraded centre tile should pull aggregate below 95, got {gpu_large}"
            );
        }
    }
}
