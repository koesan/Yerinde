/**
 * Per-photo geometry for the 3D view ("inside-out" image-based rendering, Hedman et al. 2016/2018).
 *
 * Each of the best photos for the current view is drawn on its own depth surface into a capped-res
 * off-screen layer (exposure-matched via texture.photo_gains, smooth vertex normals, lazy camera-
 * change caching). The room material blends the layers per pixel with a soft depth test.
 */
import * as THREE from "three";

export const LAYERS = 6;
const MAX_LAYER_DIM = 1600;  // crisp photo layers up to 1600px while capping extreme 4K/HiDPI VRAM usage

export interface LayerPhoto {
  texture: THREE.Texture;
  surface: THREE.BufferGeometry;  // the photo's depth surface, room coordinates
  w2c: THREE.Matrix4;
  k: THREE.Vector4;               // fx/w, fy/h, cx/w, cy/h
  pos: THREE.Vector3;             // camera position, room coordinates
  gain: THREE.Vector3;            // linear RGB exposure gain (matches baked room_tex.glb)
}

const LAYER_VERT = /* glsl */ `
  varying vec3 vP;
  varying vec3 vN;
  void main() {
    vP = position;
    vN = normal;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;

const LAYER_FRAG = /* glsl */ `
  uniform sampler2D map;
  uniform mat4 w2c;
  uniform vec4 k;
  uniform vec3 pos, camPos, gain;
  uniform float g, ceilY;
  varying vec3 vP;
  varying vec3 vN;
  void main() {
    if (vP.y > ceilY) discard;
    vec4 c = w2c * vec4(vP, 1.0);
    if (c.z < 0.05) discard;
    vec2 uv = vec2(k.x * c.x / c.z + k.z, k.y * c.y / c.z + k.w);  // v points down
    vec2 e2 = min(uv, 1.0 - uv);
    float e = min(e2.x, e2.y);
    if (e <= 0.0) discard;
    float nLen = length(vN);
    vec3 n = nLen > 1e-4 ? vN / nLen : normalize(cross(dFdx(vP), dFdy(vP)));
    vec3 pr = normalize(vP - pos);
    vec3 view = normalize(vP - camPos);
    float fp = dot(n, pr);
    // Smooth vertex normal + small grazing tolerance prevents speckled micro-holes on depth ripples
    if (fp * dot(n, view) <= -0.05) discard;
    float ang = acos(clamp(dot(pr, view), -1.0, 1.0));
    float w = g * smoothstep(0.0, 0.05, e) * clamp(abs(fp), 0.08, 1.0) / (ang + 0.03);
    vec3 col = texture2D(map, vec2(uv.x, 1.0 - uv.y)).rgb * gain;
    // Gentle highlight shoulder roll-off above 0.85 so boosted gains never hard-clip with toneMapped: false
    vec3 hi = max(col - 0.85, 0.0);
    col = min(col, 0.85) + 0.15 * (hi / (hi + 0.15));
    gl_FragColor = vec4(col, w);
  }`;

/** GLSL for materials that blend the layers: `vec4 layBlend(float zf)` (rgb, total weight). */
export const BLEND_GLSL = /* glsl */ `
  uniform sampler2D layC[${LAYERS}];
  uniform sampler2D layD[${LAYERS}];
  uniform float layOn[${LAYERS}];
  uniform float layFront[${LAYERS}];
  uniform vec2 layRes;
  uniform float layNear, layFar, layScale;
  // depth buffer value -> distance along the view axis in room meters
  float layZ(float d) {
    return -(layNear * layFar) / ((layFar - layNear) * d - layFar) / layScale;
  }
  // zf: this fragment's own distance (room m), or 1e9 if there is no fused surface here
  vec4 layBlend(float zf) {
    vec2 suv = gl_FragCoord.xy / layRes;
    vec4 cl[${LAYERS}];
    float zl[${LAYERS}];
    float front = 1e9;
    float lim = zf + 0.06 + 0.04 * zf;
    // well in front of the room surface: a sheet across an object edge or a misplaced piece of that photo's
    // depth. Right at the photo's spot it is exactly the photo (kept); from elsewhere it is a ghost film.
    float flim = zf < 1e8 ? zf - 0.05 - 0.03 * zf : -1e9;
    #pragma unroll_loop_start
    for (int i = 0; i < ${LAYERS}; i++) {
      cl[ i ] = texture2D(layC[ i ], suv);
      zl[ i ] = 1e9;
      if (layOn[ i ] > 0.0 && cl[ i ].a > 0.0) {
        float z = layZ(texture2D(layD[ i ], suv).r);
        if (z < lim) zl[ i ] = z;  // behind the consensus surface: hidden
        if (z < flim) {
          if (layFront[ i ] <= 0.0) zl[ i ] = 1e9;
          else cl[ i ].a *= layFront[ i ];
        }
      }
      front = min(front, zl[ i ]);
    }
    #pragma unroll_loop_end
    if (front > 1e8) return vec4(0.0);
    float sig = 0.03 + 0.02 * front;
    vec3 acc = vec3(0.0);
    float ws = 0.0;
    #pragma unroll_loop_start
    for (int i = 0; i < ${LAYERS}; i++) {
      if (zl[ i ] < 1e8) {
        float t = (zl[ i ] - front) / sig;
        float w = cl[ i ].a * exp(-t * t);
        acc += cl[ i ].rgb * w;
        ws += w;
      }
    }
    #pragma unroll_loop_end
    return vec4(acc / max(ws, 1e-6), ws);
  }`;

export class PhotoLayers {
  private scene = new THREE.Scene();
  private holder = new THREE.Group();
  private meshes: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = [];
  private targets: THREE.WebGLRenderTarget[] = [];
  private size = new THREE.Vector2();
  private clear = new THREE.Color();
  private photoPos = Array.from({ length: LAYERS }, () => new THREE.Vector3(1e9, 1e9, 1e9));
  private lastKey = "";
  private slotsDirty = true;
  /** Uniforms of every material that blends the layers (shared objects: set once, seen everywhere). */
  readonly uniforms = {
    layC: { value: [] as THREE.Texture[] },
    layD: { value: [] as THREE.Texture[] },
    layOn: { value: new Array<number>(LAYERS).fill(0) },
    // how much a layer may cover the room surface from IN FRONT of it: only near the photo's own spot
    layFront: { value: new Array<number>(LAYERS).fill(0) },
    layRes: { value: new THREE.Vector2(1, 1) },
    layNear: { value: 0.05 },
    layFar: { value: 200 },
    layScale: { value: 1 },
  };
  /** Full-screen pass behind everything: the layers where the fused mesh has a hole. */
  readonly backdrop: THREE.Mesh;

  constructor() {
    this.scene.add(this.holder);
    for (let k = 0; k < LAYERS; k++) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: LAYER_VERT, fragmentShader: LAYER_FRAG, side: THREE.DoubleSide,
        uniforms: {
          map: { value: null }, w2c: { value: new THREE.Matrix4() }, k: { value: new THREE.Vector4() },
          pos: { value: new THREE.Vector3() }, camPos: { value: new THREE.Vector3() },
          gain: { value: new THREE.Vector3(1, 1, 1) },
          g: { value: 0 }, ceilY: { value: 1e9 },
        },
      });
      const m = new THREE.Mesh(new THREE.BufferGeometry(), mat);
      m.frustumCulled = false;
      m.visible = false;
      this.meshes.push(m);
      this.holder.add(m);
      const dt = new THREE.DepthTexture(1, 1);
      dt.minFilter = THREE.NearestFilter;
      dt.magFilter = THREE.NearestFilter;
      const t = new THREE.WebGLRenderTarget(1, 1, {
        type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
        depthBuffer: true, depthTexture: dt,
      });
      this.targets.push(t);
      this.uniforms.layC.value.push(t.texture);
      this.uniforms.layD.value.push(dt);
    }
    this.backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: "void main() { gl_Position = vec4(position.xy, 0.9999, 1.0); }",
      fragmentShader: `${BLEND_GLSL}
        void main() {
          vec4 lb = layBlend(1e9);
          if (lb.a <= 0.0) discard;
          gl_FragColor = vec4(lb.rgb, 1.0);
          #include <colorspace_fragment>
        }`,
      depthTest: false, depthWrite: false, toneMapped: false,
    }));
    this.backdrop.frustumCulled = false;
    this.backdrop.renderOrder = -1000;
    this.backdrop.visible = false;
  }

  /** Slot k shows this photo with global weight g (0 = off). */
  set(k: number, p: LayerPhoto | null, g: number) {
    const m = this.meshes[k];
    const u = m.material.uniforms;
    if (!p || g <= 0) {
      if (this.uniforms.layOn.value[k] !== 0) {
        this.uniforms.layOn.value[k] = 0;
        this.slotsDirty = true;
      }
      m.visible = false;
      return;
    }
    if (m.geometry !== p.surface) {
      m.geometry = p.surface;
      this.slotsDirty = true;
    }
    if (u.map.value !== p.texture || Math.abs(u.g.value - g) > 1e-3 || this.uniforms.layOn.value[k] !== 1) {
      this.slotsDirty = true;
    }
    u.map.value = p.texture;
    u.w2c.value.copy(p.w2c);
    u.k.value.copy(p.k);
    u.pos.value.copy(p.pos);
    u.gain.value.copy(p.gain);
    u.g.value = g;
    this.photoPos[k].copy(p.pos);
    this.uniforms.layOn.value[k] = 1;
  }

  off() {
    this.uniforms.layOn.value.fill(0);
    this.backdrop.visible = false;
    this.lastKey = "";
    this.slotsDirty = true;
  }

  /** Render the active layers for this camera (before the main render), lazily skipped if camera is stationary. */
  render(renderer: THREE.WebGLRenderer, cam: THREE.PerspectiveCamera, scale: number, camPos: THREE.Vector3, ceilY: number) {
    renderer.getDrawingBufferSize(this.size);
    const maxDim = Math.max(this.size.x, this.size.y, 1);
    const ratio = maxDim > MAX_LAYER_DIM ? MAX_LAYER_DIM / maxDim : 1;
    const tw = Math.max(1, Math.round(this.size.x * ratio));
    const th = Math.max(1, Math.round(this.size.y * ratio));
    let resized = false;
    for (const t of this.targets) {
      if (t.width !== tw || t.height !== th) {
        t.setSize(tw, th);
        resized = true;
      }
    }

    const U = this.uniforms;
    U.layRes.value.copy(this.size);
    U.layNear.value = cam.near;
    U.layFar.value = cam.far;
    U.layScale.value = scale;

    // Lazy cache: skip 6-pass FBO re-render when camera & layer slots haven't changed (e.g. product dragging)
    cam.updateMatrixWorld();
    const mw = cam.matrixWorld.elements;
    const pe = cam.projectionMatrix.elements;
    let mKey = "";
    for (let i = 0; i < 16; i++) mKey += (i ? "," : "") + mw[i].toFixed(4);
    const key = `${tw}x${th}|${scale.toFixed(4)}|${ceilY.toFixed(2)}|${mKey}|` +
      `${pe[0].toFixed(4)},${pe[5].toFixed(4)},${pe[8].toFixed(4)},${pe[9].toFixed(4)},${pe[10].toFixed(4)},${pe[14].toFixed(4)}`;
    if (!resized && !this.slotsDirty && key === this.lastKey) {
      this.backdrop.visible = U.layOn.value.some((v) => v > 0);
      return;
    }
    this.lastKey = key;
    this.slotsDirty = false;

    for (let k = 0; k < LAYERS; k++) {
      const d = camPos.distanceTo(this.photoPos[k]);  // 1 within 15 cm of the photo, 0 beyond 60 cm
      U.layFront.value[k] = THREE.MathUtils.clamp((0.6 - d) / 0.45, 0, 1);
    }
    this.holder.scale.setScalar(scale);
    this.holder.updateMatrixWorld(true);
    const prevTarget = renderer.getRenderTarget();
    const prevAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clear);
    renderer.setClearColor(0x000000, 0);
    let any = false;
    for (let k = 0; k < LAYERS; k++) {
      if (!U.layOn.value[k]) continue;
      any = true;
      this.meshes.forEach((m, j) => (m.visible = j === k));
      const u = this.meshes[k].material.uniforms;
      u.camPos.value.copy(camPos);
      u.ceilY.value = ceilY;
      renderer.setRenderTarget(this.targets[k]);
      renderer.clear(true, true, false);
      renderer.render(this.scene, cam);
    }
    this.meshes.forEach((m) => (m.visible = false));
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(this.clear, prevAlpha);
    this.backdrop.visible = any;
  }

  dispose() {
    for (const t of this.targets) t.dispose();
    for (const m of this.meshes) m.material.dispose();
    (this.backdrop.material as THREE.Material).dispose();
    this.backdrop.geometry.dispose();
  }
}
