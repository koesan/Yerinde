// Room-derived pseudo-HDR IBL, dominant light estimation (direction + color temperature),
// and geometry-baked soft contact shadows for photorealistic product compositing.
import * as THREE from "three";

export interface PhotoLightEstimate {
  top: THREE.Color;          // linear hemisphere sky tint
  bottom: THREE.Color;       // linear hemisphere ground tint
  sunColor: THREE.Color;     // linear dominant directional light tint (white-balanced)
  azimuthDeg: number;        // world azimuth (deg)
  elevationDeg: number;      // world elevation (deg)
  luminance: number;         // mean perceived luminance (0..1)
}

export interface EnvPhotoInput {
  img: HTMLImageElement | ImageBitmap;
  c2w: number[][];
  K: number[][];
  width: number;
  height: number;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Estimates hemisphere fill colors, overall luminance, and the dominant directional light
 * (azimuth, elevation, and color temperature) from the brightest regions (windows/lamps) of a photo.
 */
export function estimatePhotoLight(
  img: HTMLImageElement | ImageBitmap,
  c2w: number[][],
  K: number[][],
  width: number,
  height: number,
): PhotoLightEstimate {
  const W = 64, H = 48;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(img as CanvasImageSource, 0, 0, W, H);
  const d = ctx.getImageData(0, 0, W, H).data;

  const n = W * H;
  const linR = new Float32Array(n);
  const linG = new Float32Array(n);
  const linB = new Float32Array(n);
  const lums = new Float32Array(n);

  let topR = 0, topG = 0, topB = 0, topN = 0;
  let botR = 0, botG = 0, botB = 0, botN = 0;
  let srgbLumSum = 0;

  for (let i = 0; i < n; i++) {
    const sr = d[i * 4] / 255;
    const sg = d[i * 4 + 1] / 255;
    const sb = d[i * 4 + 2] / 255;
    const r = srgbToLinear(sr), g = srgbToLinear(sg), b = srgbToLinear(sb);
    linR[i] = r;
    linG[i] = g;
    linB[i] = b;
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    lums[i] = lum;
    srgbLumSum += 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    if (i < (H >> 1) * W) {
      topR += r; topG += g; topB += b; topN++;
    } else {
      botR += r; botG += g; botB += b; botN++;
    }
  }

  // Normalize hemisphere tint while preserving realistic color cast
  const makeTint = (r: number, g: number, b: number, count: number, mixWhite: number) => {
    r /= Math.max(1, count);
    g /= Math.max(1, count);
    b /= Math.max(1, count);
    const m = Math.max(r, g, b, 1e-3);
    return new THREE.Color(r / m, g / m, b / m).lerp(new THREE.Color(1, 1, 1), mixWhite);
  };
  const top = makeTint(topR, topG, topB, topN, 0.35);
  const bottom = makeTint(botR, botG, botB, botN, 0.45);

  // Find top 4% brightest pixels (windows, lamps, sunlit patches) for dominant directional light
  const sorted = Float32Array.from(lums).sort();
  const p96 = sorted[Math.floor(n * 0.96)];
  const p50 = sorted[Math.floor(n * 0.5)];
  const hasStrongLight = p96 > p50 * 1.45 && p96 > 0.15;

  let azimuthDeg = 35;
  let elevationDeg = 62;
  let sunR = 1, sunG = 1, sunB = 1;

  if (hasStrongLight) {
    const sx = W / width, sy = H / height;
    const fx = K[0][0] * sx, fy = K[1][1] * sy, cx = K[0][2] * sx, cy = K[1][2] * sy;
    const m = new THREE.Matrix4().set(...(c2w.flat() as Parameters<THREE.Matrix4["set"]>));
    const rot = new THREE.Matrix3().setFromMatrix4(m);
    const dirAcc = new THREE.Vector3();
    const ray = new THREE.Vector3();
    let wSum = 0;
    let srAcc = 0, sgAcc = 0, sbAcc = 0;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const lum = lums[idx];
        if (lum < p96) continue;
        // Weight slightly higher for upper-half pixels (windows/ceiling lamps vs bright floor reflections)
        const heightBias = y < H * 0.72 ? 1.0 : 0.35;
        const wt = (lum - p96 + 0.05) * heightBias;
        ray.set((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1).normalize().applyMatrix3(rot);
        dirAcc.addScaledVector(ray, wt);
        srAcc += linR[idx] * wt;
        sgAcc += linG[idx] * wt;
        sbAcc += linB[idx] * wt;
        wSum += wt;
      }
    }

    if (wSum > 1e-4 && dirAcc.lengthSq() > 1e-4) {
      dirAcc.normalize();
      // Keep light above horizon so shadows always fall cleanly onto floor/tables
      const elRad = Math.asin(THREE.MathUtils.clamp(dirAcc.y, 0.42, 0.96)); // ~25°..74°
      const azRad = Math.atan2(dirAcc.x, dirAcc.z);
      azimuthDeg = Math.round(((THREE.MathUtils.radToDeg(azRad) % 360) + 360) % 360);
      elevationDeg = Math.round(THREE.MathUtils.clamp(THREE.MathUtils.radToDeg(elRad), 28, 78));

      const maxC = Math.max(srAcc, sgAcc, sbAcc, 1e-4);
      sunR = srAcc / maxC;
      sunG = sgAcc / maxC;
      sunB = sbAcc / maxC;
    }
  }

  // Subtle white-balance tint on the directional light (45% color cast, 55% neutral white)
  const sunColor = new THREE.Color(sunR, sunG, sunB).lerp(new THREE.Color(1, 1, 1), 0.55);

  return {
    top,
    bottom,
    sunColor,
    azimuthDeg,
    elevationDeg,
    luminance: srgbLumSum / n,
  };
}

/**
 * Synthesizes a pseudo-HDR equirectangular environment map on CPU from one or more room photos
 * (linearized sRGB + smooth HDR highlight boost for windows/lamps + indoor gradient fallback),
 * then converts it to a PMREM cubemap for realistic PBR reflections & ambient IBL.
 */
export function buildPseudoHdrRoomEnv(
  pmrem: THREE.PMREMGenerator,
  photos: EnvPhotoInput[],
): THREE.Texture | null {
  if (!photos.length) return null;

  const PW = 96, PH = 72;
  const c = document.createElement("canvas");
  c.width = PW;
  c.height = PH;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;

  interface SampledPhoto {
    rgb: Float32Array;
    w2cRot: Float32Array; // 3x3 world->camera rotation
    fx: number; fy: number; cx: number; cy: number;
    p90: number;
  }

  const sampled: SampledPhoto[] = [];
  let ceilR = 0, ceilG = 0, ceilB = 0;
  let wallR = 0, wallG = 0, wallB = 0;
  let flrR = 0, flrG = 0, flrB = 0;

  // Limit to at most 8 spread-out photos for fast (<20ms) CPU synthesis
  const step = Math.max(1, Math.floor(photos.length / 8));
  for (let i = 0; i < photos.length; i += step) {
    const p = photos[i];
    ctx.drawImage(p.img as CanvasImageSource, 0, 0, PW, PH);
    const data = ctx.getImageData(0, 0, PW, PH).data;
    const n = PW * PH;
    const rgb = new Float32Array(n * 3);
    const lums = new Float32Array(n);

    let tR = 0, tG = 0, tB = 0, tN = 0;
    let mR = 0, mG = 0, mB = 0, mN = 0;
    let bR = 0, bG = 0, bB = 0, bN = 0;

    for (let k = 0; k < n; k++) {
      const r = srgbToLinear(data[k * 4] / 255);
      const g = srgbToLinear(data[k * 4 + 1] / 255);
      const b = srgbToLinear(data[k * 4 + 2] / 255);
      rgb[k * 3] = r;
      rgb[k * 3 + 1] = g;
      rgb[k * 3 + 2] = b;
      lums[k] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const row = Math.floor(k / PW);
      if (row < PH * 0.25) { tR += r; tG += g; tB += b; tN++; }
      else if (row > PH * 0.72) { bR += r; bG += g; bB += b; bN++; }
      else { mR += r; mG += g; mB += b; mN++; }
    }

    ceilR += tR / Math.max(1, tN); ceilG += tG / Math.max(1, tN); ceilB += tB / Math.max(1, tN);
    wallR += mR / Math.max(1, mN); wallG += mG / Math.max(1, mN); wallB += mB / Math.max(1, mN);
    flrR += bR / Math.max(1, bN); flrG += bG / Math.max(1, bN); flrB += bB / Math.max(1, bN);

    lums.sort();
    const p90 = Math.max(0.25, lums[Math.floor(n * 0.9)]);

    // w2c rotation = transpose of upper-left 3x3 of c2w (orthonormal)
    const c2w = p.c2w;
    const w2cRot = new Float32Array([
      c2w[0][0], c2w[1][0], c2w[2][0],
      c2w[0][1], c2w[1][1], c2w[2][1],
      c2w[0][2], c2w[1][2], c2w[2][2],
    ]);
    const sx = PW / p.width, sy = PH / p.height;
    sampled.push({
      rgb,
      w2cRot,
      fx: p.K[0][0] * sx,
      fy: p.K[1][1] * sy,
      cx: p.K[0][2] * sx,
      cy: p.K[1][2] * sy,
      p90,
    });
  }

  const cnt = Math.max(1, sampled.length);
  ceilR = (ceilR / cnt) * 1.35 + 0.15;
  ceilG = (ceilG / cnt) * 1.35 + 0.14;
  ceilB = (ceilB / cnt) * 1.35 + 0.12;
  wallR /= cnt; wallG /= cnt; wallB /= cnt;
  flrR /= cnt; flrG /= cnt; flrB /= cnt;

  const EW = 256, EH = 128;
  const env = new Float32Array(EW * EH * 4);

  for (let ey = 0; ey < EH; ey++) {
    // Three.js equirectangular convention: v=0 is bottom (-Y), v=1 is top (+Y) in DataTexture (flipY=false)
    const v = (ey + 0.5) / EH;
    const phi = (1 - v) * Math.PI; // 0 = +Y (zenith), PI = -Y (nadir)
    const sinPhi = Math.sin(phi);
    const dy = Math.cos(phi);

    // Base indoor gradient for unobserved directions
    let baseR: number, baseG: number, baseB: number;
    if (dy >= 0) {
      const t = Math.pow(dy, 0.65);
      baseR = wallR + (ceilR - wallR) * t;
      baseG = wallG + (ceilG - wallG) * t;
      baseB = wallB + (ceilB - wallB) * t;
    } else {
      const t = Math.pow(-dy, 0.7);
      baseR = wallR + (flrR - wallR) * t;
      baseG = wallG + (flrG - wallG) * t;
      baseB = wallB + (flrB - wallB) * t;
    }

    for (let ex = 0; ex < EW; ex++) {
      const u = (ex + 0.5) / EW;
      const theta = u * Math.PI * 2;
      const dx = -Math.sin(theta) * sinPhi;
      const dz = -Math.cos(theta) * sinPhi;

      let accR = 0, accG = 0, accB = 0, wSum = 0;
      for (let s = 0; s < sampled.length; s++) {
        const sp = sampled[s];
        const m = sp.w2cRot;
        const cz = m[6] * dx + m[7] * dy + m[8] * dz;
        if (cz <= 0.15) continue;
        const cx = m[0] * dx + m[1] * dy + m[2] * dz;
        const cy = m[3] * dx + m[4] * dy + m[5] * dz;
        const pu = (sp.fx * cx) / cz + sp.cx;
        const pv = (sp.fy * cy) / cz + sp.cy;
        if (pu < 0 || pu >= PW - 1 || pv < 0 || pv >= PH - 1) continue;

        const edge = Math.min(pu / PW, 1 - pu / PW, pv / PH, 1 - pv / PH);
        const w = Math.min(1, edge / 0.08) * cz;
        const ix = Math.floor(pu), iy = Math.floor(pv);
        const idx = (iy * PW + ix) * 3;
        let r = sp.rgb[idx], g = sp.rgb[idx + 1], b = sp.rgb[idx + 2];

        // Pseudo-HDR boost on bright window/lamp highlights
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum > sp.p90) {
          const exLum = Math.min(1, (lum - sp.p90) / Math.max(0.08, 1 - sp.p90));
          const boost = 1 + 4.5 * exLum * exLum;
          r *= boost; g *= boost; b *= boost;
        }
        accR += r * w;
        accG += g * w;
        accB += b * w;
        wSum += w;
      }

      const outIdx = (ey * EW + ex) * 4;
      if (wSum > 0.01) {
        const blend = Math.min(1, wSum);
        env[outIdx] = baseR * (1 - blend) + (accR / wSum) * blend;
        env[outIdx + 1] = baseG * (1 - blend) + (accG / wSum) * blend;
        env[outIdx + 2] = baseB * (1 - blend) + (accB / wSum) * blend;
      } else {
        env[outIdx] = baseR;
        env[outIdx + 1] = baseG;
        env[outIdx + 2] = baseB;
      }
      env[outIdx + 3] = 1;
    }
  }

  const eqTex = new THREE.DataTexture(env, EW, EH, THREE.RGBAFormat, THREE.FloatType);
  eqTex.mapping = THREE.EquirectangularReflectionMapping;
  eqTex.colorSpace = THREE.LinearSRGBColorSpace;
  eqTex.minFilter = THREE.LinearFilter;
  eqTex.magFilter = THREE.LinearFilter;
  eqTex.needsUpdate = true;

  const pmremTex = pmrem.fromEquirectangular(eqTex).texture;
  eqTex.dispose();
  return pmremTex;
}

/**
 * Bakes a geometry-accurate soft contact shadow texture for a product (legs, base, underside AO)
 * by rendering the model from underneath with a height-attenuated shader and applying a 2-pass
 * separable Gaussian blur. Returns a standalone DataTexture so all temporary FBOs are freed.
 */
export function bakeContactShadowTexture(
  renderer: THREE.WebGLRenderer,
  model: THREE.Object3D,
  size: THREE.Vector3,
): { texture: THREE.DataTexture; width: number; depth: number } {
  const RES = 128;
  const pad = Math.max(0.12, Math.min(0.28, Math.max(size.x, size.z) * 0.22));
  const w = size.x + pad * 2;
  const d = size.z + pad * 2;

  const rtA = new THREE.WebGLRenderTarget(RES, RES, {
    minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true,
  });
  const rtB = new THREE.WebGLRenderTarget(RES, RES, {
    minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
  });

  // Temporary scene with a clone of the model geometry rendered with a height-falloff AO shader
  const bakeScene = new THREE.Scene();
  const maxH = Math.min(0.55, Math.max(0.22, size.y * 0.45));
  const depthMat = new THREE.ShaderMaterial({
    uniforms: { maxH: { value: maxH } },
    vertexShader: /* glsl */ `
      varying float vY;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vY = wp.y;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }`,
    fragmentShader: /* glsl */ `
      uniform float maxH;
      varying float vY;
      void main() {
        float h = clamp(vY / maxH, 0.0, 1.0);
        // Stronger shadow right at floor contact (y ≈ 0), smooth falloff up to maxH
        float a = pow(1.0 - h, 1.75) * 0.92;
        if (a <= 0.01) discard;
        gl_FragColor = vec4(0.0, 0.0, 0.0, a);
      }`,
    side: THREE.DoubleSide,
    transparent: false,
    depthTest: true,
    depthWrite: true,
  });

  model.updateMatrixWorld(true);
  model.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || !m.geometry) return;
    const copy = new THREE.Mesh(m.geometry, depthMat);
    copy.matrixAutoUpdate = false;
    copy.matrix.copy(m.matrixWorld);
    bakeScene.add(copy);
  });

  // Orthographic camera looking straight UP from below the floor (y = -0.05 -> +maxH)
  const cam = new THREE.OrthographicCamera(-w / 2, w / 2, d / 2, -d / 2, 0.01, maxH + 0.15);
  cam.position.set(0, -0.05, 0);
  cam.up.set(0, 0, -1);
  cam.lookAt(0, 1, 0);
  cam.updateMatrixWorld(true);

  const blurMat = new THREE.ShaderMaterial({
    uniforms: {
      tMap: { value: rtA.texture },
      dir: { value: new THREE.Vector2(1 / RES, 0) },
    },
    vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D tMap;
      uniform vec2 dir;
      varying vec2 vUv;
      void main() {
        float a = 0.0;
        a += texture2D(tMap, vUv - dir * 4.0).a * 0.05;
        a += texture2D(tMap, vUv - dir * 3.0).a * 0.09;
        a += texture2D(tMap, vUv - dir * 2.0).a * 0.12;
        a += texture2D(tMap, vUv - dir * 1.0).a * 0.15;
        a += texture2D(tMap, vUv).a * 0.18;
        a += texture2D(tMap, vUv + dir * 1.0).a * 0.15;
        a += texture2D(tMap, vUv + dir * 2.0).a * 0.12;
        a += texture2D(tMap, vUv + dir * 3.0).a * 0.09;
        a += texture2D(tMap, vUv + dir * 4.0).a * 0.05;
        gl_FragColor = vec4(0.0, 0.0, 0.0, a);
      }`,
    depthTest: false,
    depthWrite: false,
  });
  const blurScene = new THREE.Scene();
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), blurMat);
  blurScene.add(quad);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  const prevTarget = renderer.getRenderTarget();
  const prevClear = new THREE.Color();
  renderer.getClearColor(prevClear);
  const prevAlpha = renderer.getClearAlpha();
  const prevClip = renderer.localClippingEnabled;
  renderer.localClippingEnabled = false;

  // 1. Render bottom silhouette
  renderer.setRenderTarget(rtA);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, true, false);
  renderer.render(bakeScene, cam);

  // 2. Two iterations of separable Gaussian blur for silky-soft contact AO
  for (let pass = 0; pass < 2; pass++) {
    blurMat.uniforms.tMap.value = rtA.texture;
    blurMat.uniforms.dir.value.set(1.6 / RES, 0);
    renderer.setRenderTarget(rtB);
    renderer.clear(true, false, false);
    renderer.render(blurScene, ortho);

    blurMat.uniforms.tMap.value = rtB.texture;
    blurMat.uniforms.dir.value.set(0, 1.6 / RES);
    renderer.setRenderTarget(rtA);
    renderer.clear(true, false, false);
    renderer.render(blurScene, ortho);
  }

  // Read pixels into a lightweight DataTexture so we can immediately dispose both render targets
  const pixels = new Uint8Array(RES * RES * 4);
  renderer.readRenderTargetPixels(rtA, 0, 0, RES, RES, pixels);

  renderer.setRenderTarget(prevTarget);
  renderer.setClearColor(prevClear, prevAlpha);
  renderer.localClippingEnabled = prevClip;

  rtA.dispose();
  rtB.dispose();
  depthMat.dispose();
  blurMat.dispose();
  quad.geometry.dispose();

  const tex = new THREE.DataTexture(pixels, RES, RES, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.flipY = false;
  tex.needsUpdate = true;

  return { texture: tex, width: w, depth: d };
}
