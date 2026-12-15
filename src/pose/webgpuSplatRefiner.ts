import {
  RawGaussianSplatBuffers,
  SH_C1,
  SH_C2_0,
  SH_C2_2,
  SH_C2_4,
  subsampleGaussianSplatBuffers,
} from '../render/splatRasterizer';
import {
  buildPreparedRoiFrames,
  PreparedRoiFrame,
  refineSplatPoseIComMa,
  selectRoiFrameSpecs,
  solveLmStep3x3,
  SplatCompareFrame,
  SplatPoseRefinementOptions,
  SplatPoseRefinementResult,
} from './splatPoseRefiner';

/**
 * Packed GPU-friendly splat storage layout (16-byte aligned `vec4<f32>` tuples):
 *   - `centersAndAlpha[i]` = `(lx, ly, lz, baseOpacity01)`
 *   - `cov0[i]`            = `(c00, c01, c02, c11)`
 *   - `cov1[i]`            = `(c12, c22, 0, 0)`
 *   - `colorDc[i]`         = `(rLin, gLin, bLin, hasShFlag)`
 *   - `sh1[i * 3 + 0..2]`  = 3 `vec4<f32>` storing 9 SH1 coefficients
 *   - `sh2[i * 4 + 0..3]`  = 4 `vec4<f32>` storing 15 SH2 coefficients
 */
export interface PackedWebGpuSplats {
  count: number;
  hasSh1: boolean;
  hasSh2: boolean;
  centersAndAlpha: Float32Array;
  cov0: Float32Array;
  cov1: Float32Array;
  colorDc: Float32Array;
  sh1: Float32Array;
  sh2: Float32Array;
}

export function packSplatsForWebGpu(splats: RawGaussianSplatBuffers): PackedWebGpuSplats {
  const n = splats.count;
  const hasSh1 = Boolean(splats.sh1 && splats.sh1.length >= n * 9);
  const hasSh2 = Boolean(hasSh1 && splats.sh2 && splats.sh2.length >= n * 15);
  const centersAndAlpha = new Float32Array(n * 4);
  const cov0 = new Float32Array(n * 4);
  const cov1 = new Float32Array(n * 4);
  const colorDc = new Float32Array(n * 4);
  const sh1 = new Float32Array(Math.max(1, n) * 12);
  const sh2 = new Float32Array(Math.max(1, n) * 16);
  const shFlag = hasSh2 ? 2 : hasSh1 ? 1 : 0;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    const i6 = i * 6;
    centersAndAlpha[i4] = splats.centers[i3];
    centersAndAlpha[i4 + 1] = splats.centers[i3 + 1];
    centersAndAlpha[i4 + 2] = splats.centers[i3 + 2];
    centersAndAlpha[i4 + 3] = splats.colorsRgba[i4 + 3] / 255;

    cov0[i4] = splats.covariances[i6];
    cov0[i4 + 1] = splats.covariances[i6 + 1];
    cov0[i4 + 2] = splats.covariances[i6 + 2];
    cov0[i4 + 3] = splats.covariances[i6 + 3];

    cov1[i4] = splats.covariances[i6 + 4];
    cov1[i4 + 1] = splats.covariances[i6 + 5];

    colorDc[i4] = splats.colorsRgba[i4] / 255;
    colorDc[i4 + 1] = splats.colorsRgba[i4 + 1] / 255;
    colorDc[i4 + 2] = splats.colorsRgba[i4 + 2] / 255;
    colorDc[i4 + 3] = shFlag;

    if (hasSh1 && splats.sh1) {
      const s9 = i * 9;
      const d12 = i * 12;
      for (let k = 0; k < 9; k++) sh1[d12 + k] = splats.sh1[s9 + k];
    }
    if (hasSh2 && splats.sh2) {
      const s15 = i * 15;
      const d16 = i * 16;
      for (let k = 0; k < 15; k++) sh2[d16 + k] = splats.sh2[s15 + k];
    }
  }
  return { count: n, hasSh1, hasSh2, centersAndAlpha, cov0, cov1, colorDc, sh1, sh2 };
}

/**
 * Uniform buffer layout (16-byte aligned, 160 bytes = 40 floats) for Pass 1 & Pass 2 WGSL shaders.
 */
export function buildWebGpuPoseUniforms(
  rf: PreparedRoiFrame,
  splatCount: number,
  xM: number,
  yM: number,
  zM: number,
  yawRad: number,
  gains: [number, number, number],
  useSh: boolean,
  maskFree: boolean,
  useEdgeLoss: boolean,
  invFrameScale: number,
): Float32Array {
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const R = rf.R;
  const t = rf.t;
  const m00 = R[0] * cosY + R[1] * sinY;
  const m01 = -R[0] * sinY + R[1] * cosY;
  const m02 = R[2];
  const m10 = R[3] * cosY + R[4] * sinY;
  const m11 = -R[3] * sinY + R[4] * cosY;
  const m12 = R[5];
  const m20 = R[6] * cosY + R[7] * sinY;
  const m21 = -R[6] * sinY + R[7] * cosY;
  const m22 = R[8];
  const tx = R[0] * xM + R[1] * yM + R[2] * zM + t[0];
  const ty = R[3] * xM + R[4] * yM + R[5] * zM + t[1];
  const tz = R[6] * xM + R[7] * yM + R[8] * zM + t[2];
  const dCamX = rf.camBoard[0] - xM;
  const dCamY = rf.camBoard[1] - yM;
  const camLocX = cosY * dCamX + sinY * dCamY;
  const camLocY = -sinY * dCamX + cosY * dCamY;
  const camLocZ = rf.camBoard[2] - zM;

  const u = new Float32Array(40);
  // vec4 mRow0..2 (0..11)
  u[0] = m00; u[1] = m01; u[2] = m02; u[3] = tx;
  u[4] = m10; u[5] = m11; u[6] = m12; u[7] = ty;
  u[8] = m20; u[9] = m21; u[10] = m22; u[11] = tz;
  // vec4 rCol01 (12..15): R0, R1, R3, R4
  u[12] = R[0]; u[13] = R[1]; u[14] = R[3]; u[15] = R[4];
  // vec4 rCol2AndCam (16..19): R6, R7, camLocX, camLocY
  u[16] = R[6]; u[17] = R[7]; u[18] = camLocX; u[19] = camLocY;
  // vec4 camZAndIntr (20..23): camLocZ, fx, fy, cx
  u[20] = camLocZ; u[21] = rf.intrinsics.fx; u[22] = rf.intrinsics.fy; u[23] = rf.intrinsics.cx;
  // vec4 dims (24..27): cy, w, h, splatCount
  u[24] = rf.intrinsics.cy; u[25] = rf.w; u[26] = rf.h; u[27] = splatCount;
  // vec4 gains (28..31): gR, gG, gB, invFrameScale
  u[28] = gains[0]; u[29] = gains[1]; u[30] = gains[2]; u[31] = invFrameScale;
  // vec4 flags (32..35): useSh, maskFree, useEdgeLoss, 0
  u[32] = useSh ? 1 : 0; u[33] = maskFree ? 1 : 0; u[34] = useEdgeLoss ? 1 : 0; u[35] = 0;
  // vec4 shConsts (36..39)
  u[36] = SH_C1; u[37] = SH_C2_0; u[38] = SH_C2_2; u[39] = SH_C2_4;
  return u;
}

/**
 * Pass 1 WGSL compute shader: projects `N` 3D Gaussians with SH1/SH2 view-dependent color
 * and computes exact analytical 2D screen-space pose tangents `du/d(x,y,yaw)` and `dv/d(x,y,yaw)`
 * into a 64-byte (`4 x vec4<f32>`) per-splat projected record.
 */
export const PROJECT_SPLATS_WGSL = /* wgsl */ `
struct PoseUniforms {
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
  rCol01: vec4<f32>,
  rCol2Cam: vec4<f32>,
  camZIntr: vec4<f32>,
  dims: vec4<f32>,
  gains: vec4<f32>,
  flags: vec4<f32>,
  shConsts: vec4<f32>,
};

struct ProjectedSplat {
  uvzAlpha: vec4<f32>, // u, v, z, baseA (0 => culled)
  invCovRad: vec4<f32>, // invA, invB, invC, maxRad
  colPad: vec4<f32>,    // sr, sg, sb, radY
  du: vec4<f32>,        // du_dx, du_dy, du_dth, radX
  dv: vec4<f32>,        // dv_dx, dv_dy, dv_dth, 0
};

@group(0) @binding(0) var<uniform> U: PoseUniforms;
@group(0) @binding(1) var<storage, read> centersAlpha: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cov0Buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cov1Buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> colorDcBuf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> sh1Buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> sh2Buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> projOut: array<ProjectedSplat>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = u32(U.dims.w);
  if (i >= n) { return; }

  var rec: ProjectedSplat;
  rec.uvzAlpha = vec4<f32>(0.0, 0.0, 1e9, 0.0);
  rec.invCovRad = vec4<f32>(0.0);
  rec.colPad = vec4<f32>(0.0);
  rec.du = vec4<f32>(0.0);
  rec.dv = vec4<f32>(0.0);

  let ca = centersAlpha[i];
  if (ca.w < 0.047) {
    projOut[i] = rec;
    return;
  }

  let lx = ca.x;
  let ly = ca.y;
  let lz = ca.z;
  let x = U.m0.x * lx + U.m0.y * ly + U.m0.z * lz + U.m0.w;
  let y = U.m1.x * lx + U.m1.y * ly + U.m1.z * lz + U.m1.w;
  let z = U.m2.x * lx + U.m2.y * ly + U.m2.z * lz + U.m2.w;
  if (z <= 0.02) {
    projOut[i] = rec;
    return;
  }

  let fx = U.camZIntr.y;
  let fy = U.camZIntr.z;
  let cx = U.camZIntr.w;
  let cy = U.dims.x;
  let w = U.dims.y;
  let h = U.dims.z;
  let invZ = 1.0 / z;
  let u = fx * x * invZ + cx;
  let v = fy * y * invZ + cy;
  if (u < -32.0 || u >= w + 32.0 || v < -32.0 || v >= h + 32.0) {
    projOut[i] = rec;
    return;
  }

  let c0 = cov0Buf[i];
  let c1 = cov1Buf[i];
  let c00 = c0.x; let c01 = c0.y; let c02 = c0.z; let c11 = c0.w;
  let c12 = c1.x; let c22 = c1.y;

  let t00 = U.m0.x * c00 + U.m0.y * c01 + U.m0.z * c02;
  let t01 = U.m0.x * c01 + U.m0.y * c11 + U.m0.z * c12;
  let t02 = U.m0.x * c02 + U.m0.y * c12 + U.m0.z * c22;
  let t10 = U.m1.x * c00 + U.m1.y * c01 + U.m1.z * c02;
  let t11 = U.m1.x * c01 + U.m1.y * c11 + U.m1.z * c12;
  let t12 = U.m1.x * c02 + U.m1.y * c12 + U.m1.z * c22;
  let t20 = U.m2.x * c00 + U.m2.y * c01 + U.m2.z * c02;
  let t21 = U.m2.x * c01 + U.m2.y * c11 + U.m2.z * c12;
  let t22 = U.m2.x * c02 + U.m2.y * c12 + U.m2.z * c22;

  let s00 = t00 * U.m0.x + t01 * U.m0.y + t02 * U.m0.z;
  let s01 = t00 * U.m1.x + t01 * U.m1.y + t02 * U.m1.z;
  let s02 = t00 * U.m2.x + t01 * U.m2.y + t02 * U.m2.z;
  let s11 = t10 * U.m1.x + t11 * U.m1.y + t12 * U.m1.z;
  let s12 = t10 * U.m2.x + t11 * U.m2.y + t12 * U.m2.z;
  let s22 = t20 * U.m2.x + t21 * U.m2.y + t22 * U.m2.z;

  let invZ2 = invZ * invZ;
  let j00 = fx * invZ;
  let j02 = -fx * x * invZ2;
  let j11 = fy * invZ;
  let j12 = -fy * y * invZ2;

  let aBase = j00 * j00 * s00 + 2.0 * j00 * j02 * s02 + j02 * j02 * s22;
  let bCov = j00 * j11 * s01 + j00 * j12 * s02 + j02 * j11 * s12 + j02 * j12 * s22;
  let cBase = j11 * j11 * s11 + 2.0 * j11 * j12 * s12 + j12 * j12 * s22;
  let a = aBase + 0.35;
  let c = cBase + 0.35;
  let det = a * c - bCov * bCov;
  if (det <= 1e-8) {
    projOut[i] = rec;
    return;
  }

  let alphaScale = sqrt(max(0.0, aBase * cBase - bCov * bCov) / det);
  let baseA = ca.w * max(0.45, alphaScale);
  if (baseA < 0.025) {
    projOut[i] = rec;
    return;
  }

  let radX = clamp(ceil(sqrt(max(0.25, 4.0 * a))), 1.0, 26.0);
  let radY = clamp(ceil(sqrt(max(0.25, 4.0 * c))), 1.0, 26.0);
  if (u + radX < 0.0 || u - radX >= w || v + radY < 0.0 || v - radY >= h) {
    projOut[i] = rec;
    return;
  }

  let dc = colorDcBuf[i];
  var sr = dc.x;
  var sg = dc.y;
  var sb = dc.z;
  if (U.flags.x > 0.5 && dc.w >= 1.0) {
    let dir = normalize(vec3<f32>(lx - U.rCol2Cam.z, ly - U.rCol2Cam.w, lz - U.camZIntr.x) + vec3<f32>(1e-9));
    let gxD = dir.x;
    let gyD = dir.z;
    let gzD = -dir.y;
    let b0 = -U.shConsts.x * gyD;
    let b1 = U.shConsts.x * gzD;
    let b2 = -U.shConsts.x * gxD;
    let s1a = sh1Buf[i * 3u];
    let s1b = sh1Buf[i * 3u + 1u];
    let s1c = sh1Buf[i * 3u + 2u];
    sr += b0 * s1a.x + b1 * s1a.w + b2 * s1b.z;
    sg += b0 * s1a.y + b1 * s1b.x + b2 * s1b.w;
    sb += b0 * s1a.z + b1 * s1b.y + b2 * s1c.x;
    if (dc.w >= 2.0) {
      let b3 = U.shConsts.y * gxD * gyD;
      let b4 = -U.shConsts.y * gyD * gzD;
      let b5 = U.shConsts.z * (2.0 * gzD * gzD - gxD * gxD - gyD * gyD);
      let b6 = -U.shConsts.y * gxD * gzD;
      let b7 = U.shConsts.w * (gxD * gxD - gyD * gyD);
      let s2a = sh2Buf[i * 4u];
      let s2b = sh2Buf[i * 4u + 1u];
      let s2c = sh2Buf[i * 4u + 2u];
      let s2d = sh2Buf[i * 4u + 3u];
      sr += b3 * s2a.x + b4 * s2a.w + b5 * s2b.z + b6 * s2c.y + b7 * s2d.x;
      sg += b3 * s2a.y + b4 * s2b.x + b5 * s2b.w + b6 * s2c.z + b7 * s2d.y;
      sb += b3 * s2a.z + b4 * s2b.y + b5 * s2c.x + b6 * s2c.w + b7 * s2d.z;
    }
    sr = clamp(sr, 0.0, 1.0);
    sg = clamp(sg, 0.0, 1.0);
    sb = clamp(sb, 0.0, 1.0);
  }

  let invDet = 1.0 / det;
  let dXc_dth = U.m0.y * lx - U.m0.x * ly;
  let dYc_dth = U.m1.y * lx - U.m1.x * ly;
  let dZc_dth = U.m2.y * lx - U.m2.x * ly;

  rec.uvzAlpha = vec4<f32>(u, v, z, baseA);
  rec.invCovRad = vec4<f32>(c * invDet, -bCov * invDet, a * invDet, max(radX, radY));
  rec.colPad = vec4<f32>(sr, sg, sb, radY);
  rec.du = vec4<f32>(j00 * U.rCol01.x + j02 * U.rCol2Cam.x, j00 * U.rCol01.y + j02 * U.rCol2Cam.y, j00 * dXc_dth + j02 * dZc_dth, radX);
  rec.dv = vec4<f32>(j11 * U.rCol01.z + j12 * U.rCol2Cam.x, j11 * U.rCol01.w + j12 * U.rCol2Cam.y, j11 * dYc_dth + j12 * dZc_dth, 0.0);
  projOut[i] = rec;
}
`;

/**
 * Pass 2 WGSL compute shader: per-pixel forward-mode differentiable EWA compositing
 * + Huber-IRLS silhouette & white-balanced RGB Gauss-Newton (3x3 Hessian + 3x1 gradient)
 * with workgroup tree reduction into per-workgroup 16-float summary blocks.
 */
export const RASTER_GN_WGSL = /* wgsl */ `
struct PoseUniforms {
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
  rCol01: vec4<f32>,
  rCol2Cam: vec4<f32>,
  camZIntr: vec4<f32>,
  dims: vec4<f32>,
  gains: vec4<f32>,
  flags: vec4<f32>,
  shConsts: vec4<f32>,
};

struct ProjectedSplat {
  uvzAlpha: vec4<f32>,
  invCovRad: vec4<f32>,
  colPad: vec4<f32>,
  du: vec4<f32>,
  dv: vec4<f32>,
};

@group(0) @binding(0) var<uniform> U: PoseUniforms;
@group(0) @binding(1) var<storage, read> projSplats: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> sortedIdx: array<u32>;
@group(0) @binding(3) var<storage, read> tgtRgba: array<vec4<f32>>; // tgtSR, tgtSG, tgtSB, tgtAlpha
@group(0) @binding(4) var<storage, read_write> wgOut: array<f32>; // 16 floats per workgroup

var<workgroup> shRed: array<array<f32, 16>, 64>;

@compute @workgroup_size(8, 8)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let lidx = lid.y * 8u + lid.x;
  let w = u32(U.dims.y);
  let h = u32(U.dims.z);
  let visCount = u32(U.dims.w);
  let maskFree = U.flags.y > 0.5;

  var acc: array<f32, 16>;
  for (var k: u32 = 0u; k < 16u; k++) { acc[k] = 0.0; }

  if (gid.x < w && gid.y < h) {
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    var pR = 0.0; var pG = 0.0; var pB = 0.0;
    var T = 1.0;
    var dT = vec3<f32>(0.0);
    var dPR = vec3<f32>(0.0);
    var dPG = vec3<f32>(0.0);
    var dPB = vec3<f32>(0.0);

    for (var oi: u32 = 0u; oi < visCount; oi++) {
      if (T < 0.015) { break; }
      let s = projSplats[sortedIdx[oi]];
      let baseA = s.uvzAlpha.w;
      if (baseA < 0.025) { continue; }
      let dx = px - s.uvzAlpha.x;
      let dy = py - s.uvzAlpha.y;
      if (abs(dx) > s.du.w || abs(dy) > s.colPad.w) { continue; }
      let invA = s.invCovRad.x;
      let invB = s.invCovRad.y;
      let invC = s.invCovRad.z;
      let power = -0.5 * (dx * (invA * dx + 2.0 * invB * dy) + invC * dy * dy);
      if (power < -2.1) { continue; }
      let rawA = baseA * exp(power);
      let alpha = min(0.97, rawA);
      if (alpha < 0.018) { continue; }

      let wgt = T * alpha;
      pR += wgt * s.colPad.x;
      pG += wgt * s.colPad.y;
      pB += wgt * s.colPad.z;
      let oneMinusA = 1.0 - alpha;

      let dA_du = select(0.0, alpha * (invA * dx + invB * dy), rawA < 0.97);
      let dA_dv = select(0.0, alpha * (invB * dx + invC * dy), rawA < 0.97);
      let da = dA_du * s.du.xyz + dA_dv * s.dv.xyz;
      let dw = dT * alpha + T * da;
      dPR += dw * s.colPad.x;
      dPG += dw * s.colPad.y;
      dPB += dw * s.colPad.z;
      dT = dT * oneMinusA - T * da;
      T = T * oneMinusA;
    }

    let pIdx = gid.y * w + gid.x;
    let tgt = tgtRgba[pIdx];
    let aPred = 1.0 - T;
    let aTgt = tgt.w;
    let invNorm = U.gains.w / f32(max(1u, w * h));

    if (aPred > 0.35 && aTgt > 0.35) { acc[1] = 1.0; }
    if (aPred > 0.35 || aTgt > 0.35) { acc[2] = 1.0; }

    var pLoss = 0.0;
    if (!maskFree) {
      let aDiff = aPred - aTgt;
      pLoss += 1.05 * aDiff * aDiff;
      let j = -dT;
      let wm = 2.1 * invNorm;
      acc[5] += wm * j.x * j.x;
      acc[6] += wm * j.x * j.y;
      acc[7] += wm * j.x * j.z;
      acc[8] += wm * j.y * j.y;
      acc[9] += wm * j.y * j.z;
      acc[10] += wm * j.z * j.z;
      acc[11] += wm * j.x * aDiff;
      acc[12] += wm * j.y * aDiff;
      acc[13] += wm * j.z * aDiff;
    }

    if (aPred >= 0.25 && (maskFree || aTgt >= 0.35 || aPred >= 0.45)) {
      let rgbW = select(select(0.65, 1.25, aTgt >= 0.35), 1.35, maskFree);
      let invAP = 1.0 / aPred;
      let uR = pR * invAP; let uG = pG * invAP; let uB = pB * invAP;
      let sLR = U.gains.x * uR; let sLG = U.gains.y * uG; let sLB = U.gains.z * uB;
      let cR = clamp(sLR, 1e-4, 1.0);
      let cG = clamp(sLG, 1e-4, 1.0);
      let cB = clamp(sLB, 1e-4, 1.0);
      let invGamma = 1.0 / 2.2;
      let pSR = pow(cR, invGamma);
      let pSG = pow(cG, invGamma);
      let pSB = pow(cB, invGamma);

      let rR = pSR - tgt.x;
      let rG = pSG - tgt.y;
      let rB = pSB - tgt.z;
      let sq = sqrt(rR * rR + rG * rG + rB * rB + 0.0025);
      pLoss += rgbW * sq;
      if (maskFree || aTgt >= 0.35) {
        acc[3] = (abs(rR) + abs(rG) + abs(rB)) / 3.0;
        acc[4] = 1.0;
      }

      let dA = -dT;
      let kR = select(0.0, U.gains.x * min(6.0, (pSR / cR) * invGamma) * invAP, sLR > 1e-4 && sLR < 1.0);
      let kG = select(0.0, U.gains.y * min(6.0, (pSG / cG) * invGamma) * invAP, sLG > 1e-4 && sLG < 1.0);
      let kB = select(0.0, U.gains.z * min(6.0, (pSB / cB) * invGamma) * invAP, sLB > 1e-4 && sLB < 1.0);
      let jR = kR * (dPR - uR * dA);
      let jG = kG * (dPG - uG * dA);
      let jB = kB * (dPB - uB * dA);
      let wRgb = (rgbW * invNorm) / sq;
      acc[5] += wRgb * (jR.x * jR.x + jG.x * jG.x + jB.x * jB.x);
      acc[6] += wRgb * (jR.x * jR.y + jG.x * jG.y + jB.x * jB.y);
      acc[7] += wRgb * (jR.x * jR.z + jG.x * jG.z + jB.x * jB.z);
      acc[8] += wRgb * (jR.y * jR.y + jG.y * jG.y + jB.y * jB.y);
      acc[9] += wRgb * (jR.y * jR.z + jG.y * jG.z + jB.y * jB.z);
      acc[10] += wRgb * (jR.z * jR.z + jG.z * jG.z + jB.z * jB.z);
      acc[11] += wRgb * (jR.x * rR + jG.x * rG + jB.x * rB);
      acc[12] += wRgb * (jR.y * rR + jG.y * rG + jB.y * rB);
      acc[13] += wRgb * (jR.z * rR + jG.z * rG + jB.z * rB);
    }
    acc[0] = pLoss;
  }

  for (var k: u32 = 0u; k < 16u; k++) { shRed[lidx][k] = acc[k]; }
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lidx < stride) {
      for (var k: u32 = 0u; k < 16u; k++) {
        shRed[lidx][k] += shRed[lidx + stride][k];
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lidx == 0u) {
    let wgIdx = (wid.y * nwg.x + wid.x) * 16u;
    for (var k: u32 = 0u; k < 16u; k++) {
      wgOut[wgIdx + k] = shRed[0][k];
    }
  }
}
`;

// Minimal structural WebGPU types so this module builds cleanly without requiring @webgpu/types.
interface GpuBufferLike {
  getMappedRange?: (offset?: number, size?: number) => ArrayBuffer;
  unmap?: () => void;
  mapAsync?: (mode: number) => Promise<void>;
  destroy: () => void;
}
interface GpuDeviceLike {
  createShaderModule: (desc: { code: string }) => unknown;
  createComputePipelineAsync: (desc: unknown) => Promise<unknown>;
  createBuffer: (desc: { size: number; usage: number }) => GpuBufferLike;
  createBindGroup: (desc: unknown) => unknown;
  createCommandEncoder: () => {
    beginComputePass: () => {
      setPipeline: (p: unknown) => void;
      setBindGroup: (idx: number, bg: unknown) => void;
      dispatchWorkgroups: (x: number, y?: number, z?: number) => void;
      end: () => void;
    };
    copyBufferToBuffer: (src: GpuBufferLike, so: number, dst: GpuBufferLike, doff: number, sz: number) => void;
    finish: () => unknown;
  };
  queue: {
    writeBuffer: (buf: GpuBufferLike, offset: number, data: ArrayBufferView) => void;
    submit: (cmds: unknown[]) => void;
  };
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

interface CachedGpuSplatBuffers {
  count: number;
  centersAlpha: GpuBufferLike;
  cov0: GpuBufferLike;
  cov1: GpuBufferLike;
  colorDc: GpuBufferLike;
  sh1: GpuBufferLike;
  sh2: GpuBufferLike;
}

function normalizeAngleRad(a: number): number {
  let out = a % (2 * Math.PI);
  if (out <= -Math.PI) out += 2 * Math.PI;
  if (out > Math.PI) out -= 2 * Math.PI;
  return out;
}

function angleDiffRad(a: number, b: number): number {
  return normalizeAngleRad(a - b);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * WebGPU Compute Differentiable 3DGS SE(2) Pose Refiner.
 * Runs forward-mode analytical 3-DoF EWA compositing & 3x3 Gauss-Newton reduction directly
 * in WGSL compute shaders, reading back only workgroup reduction summaries (64 bytes/workgroup).
 */
export class WebGpuSplatPoseRefiner {
  private device: GpuDeviceLike | null = null;
  private projPipeline: unknown = null;
  private rasterPipeline: unknown = null;
  private initPromise: Promise<boolean> | null = null;
  private splatCache = new WeakMap<RawGaussianSplatBuffers, CachedGpuSplatBuffers>();

  get isAvailable(): boolean {
    return this.device !== null && this.projPipeline !== null && this.rasterPipeline !== null;
  }

  async ensureReady(): Promise<boolean> {
    if (this.isAvailable) return true;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        if (typeof navigator === 'undefined') return false;
        const gpu = (navigator as unknown as {
          gpu?: { requestAdapter: () => Promise<{ requestDevice: () => Promise<GpuDeviceLike> } | null> };
        }).gpu;
        if (!gpu) return false;
        const adapter = await gpu.requestAdapter();
        if (!adapter) return false;
        const device = await adapter.requestDevice();
        const projMod = device.createShaderModule({ code: PROJECT_SPLATS_WGSL });
        const rastMod = device.createShaderModule({ code: RASTER_GN_WGSL });
        const [projPipe, rastPipe] = await Promise.all([
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: projMod, entryPoint: 'main' } }),
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: rastMod, entryPoint: 'main' } }),
        ]);
        this.device = device;
        this.projPipeline = projPipe;
        this.rasterPipeline = rastPipe;
        return true;
      } catch {
        this.device = null;
        this.projPipeline = null;
        this.rasterPipeline = null;
        return false;
      }
    })();
    return this.initPromise;
  }

  private getOrUploadSplats(splats: RawGaussianSplatBuffers): CachedGpuSplatBuffers {
    const existing = this.splatCache.get(splats);
    if (existing && existing.count === splats.count) return existing;
    const device = this.device!;
    const packed = packSplatsForWebGpu(splats);
    const makeBuf = (arr: Float32Array) => {
      const buf = device.createBuffer({
        size: Math.max(16, arr.byteLength),
        usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, arr);
      return buf;
    };
    const entry: CachedGpuSplatBuffers = {
      count: packed.count,
      centersAlpha: makeBuf(packed.centersAndAlpha),
      cov0: makeBuf(packed.cov0),
      cov1: makeBuf(packed.cov1),
      colorDc: makeBuf(packed.colorDc),
      sh1: makeBuf(packed.sh1),
      sh2: makeBuf(packed.sh2),
    };
    this.splatCache.set(splats, entry);
    return entry;
  }

  private async evaluateFrameOnGpu(
    splats: RawGaussianSplatBuffers,
    gpuSplats: CachedGpuSplatBuffers,
    rf: PreparedRoiFrame,
    tgtGpuBuf: GpuBufferLike,
    xM: number,
    yM: number,
    zM: number,
    yawRad: number,
    useSh: boolean,
    maskFree: boolean,
    invFrameScale: number,
  ): Promise<{
    loss: number;
    iou: number;
    rgbErr: number;
    rgbCnt: number;
    H: [number, number, number, number, number, number];
    g: [number, number, number];
  }> {
    const device = this.device!;
    const n = splats.count;
    // Depth-sort visible splat indices on CPU (O(N) 16-bit depth keys; ~0.1 ms for 4k splats)
    const cosY = Math.cos(yawRad);
    const sinY = Math.sin(yawRad);
    const R = rf.R;
    const t = rf.t;
    const m20 = R[6] * cosY + R[7] * sinY;
    const m21 = -R[6] * sinY + R[7] * cosY;
    const m22 = R[8];
    const tz = R[6] * xM + R[7] * yM + R[8] * zM + t[2];
    const orderPairs: Array<{ idx: number; z: number }> = [];
    for (let i = 0; i < n; i++) {
      if (splats.colorsRgba[i * 4 + 3] < 12) continue;
      const z = m20 * splats.centers[i * 3] + m21 * splats.centers[i * 3 + 1] + m22 * splats.centers[i * 3 + 2] + tz;
      if (z > 0.02) orderPairs.push({ idx: i, z });
    }
    if (orderPairs.length === 0) {
      return { loss: 1.2, iou: 0, rgbErr: 0, rgbCnt: 0, H: [0, 0, 0, 0, 0, 0], g: [0, 0, 0] };
    }
    orderPairs.sort((a, b) => a.z - b.z);
    const sortedIndices = new Uint32Array(orderPairs.length);
    for (let i = 0; i < orderPairs.length; i++) sortedIndices[i] = orderPairs[i].idx;

    const uniformData = buildWebGpuPoseUniforms(
      rf, n, xM, yM, zM, yawRad, [1, 1, 1], useSh, maskFree, false, invFrameScale,
    );
    const uniformBuf = device.createBuffer({ size: uniformData.byteLength, usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST });
    device.queue.writeBuffer(uniformBuf, 0, uniformData);

    const projBuf = device.createBuffer({ size: n * 80, usage: GPU_USAGE_STORAGE });
    const sortedBuf = device.createBuffer({
      size: Math.max(16, sortedIndices.byteLength),
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
    });
    device.queue.writeBuffer(sortedBuf, 0, sortedIndices);

    const nwgX = Math.ceil(rf.w / 8);
    const nwgY = Math.ceil(rf.h / 8);
    const wgBytes = nwgX * nwgY * 16 * 4;
    const wgBuf = device.createBuffer({ size: wgBytes, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC });
    const readBuf = device.createBuffer({ size: wgBytes, usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST });

    const pipe1 = this.projPipeline as { getBindGroupLayout: (i: number) => unknown };
    const pipe2 = this.rasterPipeline as { getBindGroupLayout: (i: number) => unknown };
    const bg1 = device.createBindGroup({
      layout: pipe1.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: gpuSplats.centersAlpha } },
        { binding: 2, resource: { buffer: gpuSplats.cov0 } },
        { binding: 3, resource: { buffer: gpuSplats.cov1 } },
        { binding: 4, resource: { buffer: gpuSplats.colorDc } },
        { binding: 5, resource: { buffer: gpuSplats.sh1 } },
        { binding: 6, resource: { buffer: gpuSplats.sh2 } },
        { binding: 7, resource: { buffer: projBuf } },
      ],
    });

    // Update dims.w to visCount for Pass 2
    const uniformPass2 = new Float32Array(uniformData);
    uniformPass2[27] = sortedIndices.length;
    const uniformBuf2 = device.createBuffer({ size: uniformPass2.byteLength, usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST });
    device.queue.writeBuffer(uniformBuf2, 0, uniformPass2);

    const bg2 = device.createBindGroup({
      layout: pipe2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf2 } },
        { binding: 1, resource: { buffer: projBuf } },
        { binding: 2, resource: { buffer: sortedBuf } },
        { binding: 3, resource: { buffer: tgtGpuBuf } },
        { binding: 4, resource: { buffer: wgBuf } },
      ],
    });

    const enc = device.createCommandEncoder();
    const p1 = enc.beginComputePass();
    p1.setPipeline(this.projPipeline);
    p1.setBindGroup(0, bg1);
    p1.dispatchWorkgroups(Math.ceil(n / 64));
    p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(this.rasterPipeline);
    p2.setBindGroup(0, bg2);
    p2.dispatchWorkgroups(nwgX, nwgY);
    p2.end();

    enc.copyBufferToBuffer(wgBuf, 0, readBuf, 0, wgBytes);
    device.queue.submit([enc.finish()]);

    await readBuf.mapAsync!(GPU_MAP_READ);
    const view = new Float32Array(readBuf.getMappedRange!().slice(0));
    readBuf.unmap!();

    uniformBuf.destroy();
    uniformBuf2.destroy();
    projBuf.destroy();
    sortedBuf.destroy();
    wgBuf.destroy();
    readBuf.destroy();

    let lossSum = 0, inter = 0, union = 0, rgbErr = 0, rgbCnt = 0;
    let h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
    let g0 = 0, g1 = 0, g2 = 0;
    const wgCount = nwgX * nwgY;
    for (let wgi = 0; wgi < wgCount; wgi++) {
      const o = wgi * 16;
      lossSum += view[o];
      inter += view[o + 1];
      union += view[o + 2];
      rgbErr += view[o + 3];
      rgbCnt += view[o + 4];
      h00 += view[o + 5];
      h01 += view[o + 6];
      h02 += view[o + 7];
      h11 += view[o + 8];
      h12 += view[o + 9];
      h22 += view[o + 10];
      g0 += view[o + 11];
      g1 += view[o + 12];
      g2 += view[o + 13];
    }
    return {
      loss: lossSum / Math.max(1, rf.w * rf.h),
      iou: union > 0 ? inter / union : 0,
      rgbErr,
      rgbCnt,
      H: [h00, h01, h02, h11, h12, h22],
      g: [g0, g1, g2],
    };
  }

  /**
   * Executes fine SE(2) Levenberg-Marquardt pose polish on WebGPU compute shaders starting from
   * a coarse pose estimate (or full refine when coarse is omitted).
   */
  async polishPoseOnGpu(
    rawSplats: RawGaussianSplatBuffers,
    frames: SplatCompareFrame[],
    options: SplatPoseRefinementOptions,
  ): Promise<SplatPoseRefinementResult | null> {
    if (!(await this.ensureReady()) || !this.device) return null;
    const isFinetune = options.mode === 'finetune';
    const maskFree = Boolean(options.maskFree || isFinetune);
    const maxShiftM = options.maxShiftM ?? (isFinetune ? 0.025 : 0.026);
    const maxYawDeltaRad = options.maxYawDeltaRad ?? (isFinetune ? 0.42 : Math.PI);
    const allowFlip180 = Boolean(options.checkFlip180) || (!isFinetune && maxYawDeltaRad >= Math.PI - 0.15);

    const specs = selectRoiFrameSpecs(frames, options, maxShiftM);
    if (specs.length === 0 || rawSplats.count === 0) return null;

    const fineSplats = subsampleGaussianSplatBuffers(
      rawSplats,
      Math.min(rawSplats.count, options.maxSplats ?? (isFinetune ? 5000 : 3200)),
    );
    const fineFrames = buildPreparedRoiFrames(specs, options.fineRoiSize ?? (isFinetune ? 120 : 84));
    const gpuSplats = this.getOrUploadSplats(fineSplats);

    const tgtBufs: GpuBufferLike[] = fineFrames.map((rf) => {
      const packed = new Float32Array(rf.w * rf.h * 4);
      for (let p = 0; p < rf.w * rf.h; p++) {
        packed[p * 4] = rf.tgtSR[p];
        packed[p * 4 + 1] = rf.tgtSG[p];
        packed[p * 4 + 2] = rf.tgtSB[p];
        packed[p * 4 + 3] = rf.tgtAlpha[p];
      }
      const b = this.device!.createBuffer({ size: packed.byteLength, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST });
      this.device!.queue.writeBuffer(b, 0, packed);
      return b;
    });

    const evalAll = async (xM: number, yM: number, yawRad: number) => {
      const invF = 1 / fineFrames.length;
      let loss = 0, iou = 0, rgbScoreSum = 0, rgbF = 0;
      const H: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
      const g: [number, number, number] = [0, 0, 0];
      for (let fi = 0; fi < fineFrames.length; fi++) {
        const res = await this.evaluateFrameOnGpu(
          fineSplats, gpuSplats, fineFrames[fi], tgtBufs[fi],
          xM, yM, options.zM, yawRad, true, maskFree, invF,
        );
        loss += res.loss * invF;
        iou += res.iou * invF;
        if (res.rgbCnt > 0) {
          rgbScoreSum += Math.max(0, 1 - (res.rgbErr / res.rgbCnt) * 2.5);
          rgbF++;
        }
        for (let k = 0; k < 6; k++) H[k] += res.H[k];
        for (let k = 0; k < 3; k++) g[k] += res.g[k];
      }
      return { loss, iou, rgbScore: rgbF > 0 ? rgbScoreSum / rgbF : iou, H, g };
    };

    try {
      let curX = options.initialX;
      let curY = options.initialY;
      let curYaw = normalizeAngleRad(options.initialYawRad);
      const anchorYaw = curYaw;
      let curEval = await evalAll(curX, curY, curYaw);
      let lambda = 0.08;
      const maxSteps = Math.max(4, Math.min(8, options.iterations ?? 6));
      let stepsDone = 0;

      for (let iter = 0; iter < maxSteps; iter++) {
        stepsDone = iter + 1;
        let accepted = false;
        for (let trial = 0; trial < 3; trial++) {
          const step = solveLmStep3x3(curEval.H, curEval.g, lambda, true);
          if (!step) {
            lambda = Math.min(100, lambda * 5);
            continue;
          }
          const dX = clamp(step[0], -0.012, 0.012);
          const dY = clamp(step[1], -0.012, 0.012);
          const dW = clamp(step[2], -0.25, 0.25);
          if (Math.abs(dX) < 1e-5 && Math.abs(dY) < 1e-5 && Math.abs(dW) < 1e-4) {
            accepted = false;
            lambda = 100;
            break;
          }
          const candX = clamp(curX + dX, options.initialX - maxShiftM, options.initialX + maxShiftM);
          const candY = clamp(curY + dY, options.initialY - maxShiftM, options.initialY + maxShiftM);
          let candYaw = curYaw;
          const nextYaw = normalizeAngleRad(curYaw + dW);
          const dOrig = Math.abs(angleDiffRad(nextYaw, anchorYaw));
          const dFlip = allowFlip180
            ? Math.abs(angleDiffRad(nextYaw, normalizeAngleRad(anchorYaw + Math.PI)))
            : Infinity;
          if (Math.min(dOrig, dFlip) <= maxYawDeltaRad) candYaw = nextYaw;

          const candEval = await evalAll(candX, candY, candYaw);
          if (candEval.loss < curEval.loss - 1e-6) {
            curX = candX;
            curY = candY;
            curYaw = candYaw;
            curEval = candEval;
            lambda = Math.max(1e-3, lambda * 0.35);
            accepted = true;
            break;
          }
          lambda = Math.min(100, lambda * 4.0);
        }
        if (!accepted && lambda >= 50) break;
      }

      const combinedScore = maskFree ? curEval.rgbScore : 0.58 * curEval.rgbScore + 0.42 * curEval.iou;
      return {
        xM: curX,
        yM: curY,
        yawRad: curYaw,
        photometricScore: curEval.rgbScore,
        iouScore: curEval.iou,
        combinedScore,
        iterations: stepsDone,
      };
    } catch {
      return null;
    } finally {
      for (const b of tgtBufs) b.destroy();
    }
  }
}

let sharedWebGpuRefiner: WebGpuSplatPoseRefiner | null = null;
export function getSharedWebGpuSplatRefiner(): WebGpuSplatPoseRefiner {
  if (!sharedWebGpuRefiner) sharedWebGpuRefiner = new WebGpuSplatPoseRefiner();
  return sharedWebGpuRefiner;
}

/**
 * Async 3DGS pose refinement entry point: runs coarse multi-basin selection on CPU (~40 ms),
 * then offloads high-resolution SH2 Levenberg-Marquardt polish to WebGPU compute shaders
 * when available (keeping the best score between GPU and CPU Sobel-edge LM fallback).
 */
export async function refineSplatPoseAsync(
  rawSplats: RawGaussianSplatBuffers,
  frames: SplatCompareFrame[],
  options: SplatPoseRefinementOptions,
): Promise<SplatPoseRefinementResult> {
  const cpuRes = refineSplatPoseIComMa(rawSplats, frames, options);
  if (cpuRes.combinedScore <= 0.08) return cpuRes;

  const gpuRefiner = getSharedWebGpuSplatRefiner();
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return cpuRes;
  }

  try {
    const gpuRes = await gpuRefiner.polishPoseOnGpu(rawSplats, frames, {
      ...options,
      initialX: cpuRes.xM,
      initialY: cpuRes.yM,
      initialYawRad: cpuRes.yawRad,
      maxShiftM: Math.min(0.015, options.maxShiftM ?? 0.025),
      maxYawDeltaRad: Math.min(0.35, options.maxYawDeltaRad ?? Math.PI),
      fineRoiSize: options.fineRoiSize ?? (options.mode === 'finetune' ? 128 : 96),
      maxSplats: options.maxSplats ?? 4800,
      iterations: 6,
    });
    if (gpuRes && gpuRes.combinedScore >= cpuRes.combinedScore - 0.01) {
      return {
        ...gpuRes,
        ...(cpuRes.debugTrace ? { debugTrace: cpuRes.debugTrace } : {}),
      };
    }
  } catch {
    // Fall back cleanly to CPU Gauss-Newton/LM result
  }
  return cpuRes;
}
