/**
 * How the room looks in the 3D view.
 *
 * - texture:  the best photos for the current view, each drawn on its own depth surface and blended per
 *             pixel (photolayers.ts: lumigraph weights + soft depth test, the fused mesh as occluder);
 *             the baked texture (room_tex.glb) where no photo layer applies. Weights are continuous in the
 *             camera pose (the (K+1)-th best photo has weight 0; new photos fade in): nothing jumps
 *             while moving, and at a photo's spot the room looks like that photo.
 *             `?projection=0` shows the baked texture only.
 * - coverage: the same, with spots no photo saw in orange (guessed) and spots only one photo saw
 *             in yellow: where to take another photo.
 * - AI fill:  room_fill.glb, the floor and walls completed by LaMa where no photo saw them, drawn just
 *             behind the real surfaces (only shows through holes); violet in the blind-spot view.
 * - splat:    feed-forward 3D Gaussian splats (DA3-Giant GS head, made on a GPU), rendered by Spark.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { type PhotoMeta, type Room, has3dRoom } from "./data";
import { BLEND_GLSL, LAYERS, PhotoLayers } from "./photolayers";

export type Look = "texture" | "coverage" | "splat";

export interface PhotoTextures { texture: THREE.Texture; depthTex: THREE.Texture; surface: THREE.BufferGeometry }

const M4 = (a: number[][]) => new THREE.Matrix4().set(...(a.flat() as Parameters<THREE.Matrix4["set"]>));
const SLOTS = LAYERS;  // photos blended per frame (6 layers x color + depth + atlas <= 16 texture units)
const FADE_MS = 350;  // a photo that has just finished loading fades in

export class RoomLook {
  readonly group = new THREE.Group();
  look: Look = "texture";
  has3d = false;
  textured = false;
  hasSplat = false;
  private meshes: THREE.Mesh[] = [];
  private fillMeshes: THREE.Mesh[] = [];
  /** Show the AI-completed floor/walls (remembered). */
  fillOn = localStorage.getItem("oda3d.fill") !== "0";
  hasFill = false;
  private splat: THREE.Object3D | null = null;
  private spark: THREE.Object3D | null = null;
  private room: Room | null = null;
  private loading: Promise<boolean> | null = null;
  private cams: { pos: THREE.Vector3; fwd: THREE.Vector3; w2c: THREE.Matrix4; k: THREE.Vector4; gain: THREE.Vector3 }[] = [];
  private loaded = new Map<number, PhotoTextures & { at: number }>();
  private requested = new Set<number>();
  readonly layers = new PhotoLayers();
  private uniforms = {
    ...this.layers.uniforms,
    covMode: { value: 0 },
  };

  constructor(
    private photo: (i: number) => Promise<PhotoTextures>,
    private onChange: () => void,
    private clip: THREE.Plane[],
    private maxAniso: number,
  ) {
    this.group.add(this.layers.backdrop);
  }

  setRoom(room: Room | null) {
    this.dispose();
    this.room = room;
    this.has3d = has3dRoom(room?.meta);
    this.hasSplat = this.has3d && !!room?.meta.splat;
    this.hasFill = this.has3d && !!room?.meta.completion;
    const gains = room?.meta.texture?.photo_gains;
    this.cams = (room?.meta.photos ?? []).map((p: PhotoMeta, idx: number) => {
      const c2w = M4(p.c2w);
      const e = c2w.elements;
      const g = gains?.[idx];
      // texture.py applies photo_gains in sRGB space; clamp to a safe range before converting to linear (~g^2.2)
      const clampGain = (v: number) => Math.pow(THREE.MathUtils.clamp(v, 0.75, 1.35), 2.2);
      const gain = g && g.length === 3
        ? new THREE.Vector3(clampGain(g[0]), clampGain(g[1]), clampGain(g[2]))
        : new THREE.Vector3(1, 1, 1);
      return {
        pos: new THREE.Vector3(e[12], e[13], e[14]),
        fwd: new THREE.Vector3(e[8], e[9], e[10]).normalize(),  // OpenCV +z (forward)
        w2c: c2w.clone().invert(),
        k: new THREE.Vector4(p.K[0][0] / p.width, p.K[1][1] / p.height, p.K[0][2] / p.width, p.K[1][2] / p.height),
        gain,
      };
    });
  }

  /** Loads the baked texture (once, on first use of the 3D view). false = this room has none. */
  ensureTexture(): Promise<boolean> {
    const room = this.room;
    if (!room || !this.has3d || !room.meta.texture) return Promise.resolve(false);
    if (this.loading) return this.loading;
    if (room.meta.completion) this.loadFill(room);
    this.loading = new GLTFLoader().loadAsync(room.url(room.meta.texture.file)).then((gltf) => {
      if (this.room !== room) return false;
      gltf.scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        const src = m.material as THREE.MeshBasicMaterial;
        const map = src.map;
        if (map) {
          map.anisotropy = this.maxAniso;  // floors and walls are seen at grazing angles
          map.colorSpace = THREE.SRGBColorSpace;
        }
        m.material = this.makeMaterial(map ?? null);
        src.dispose();
        this.meshes.push(m);
      });
      for (const m of this.meshes) {
        m.removeFromParent();
        this.group.add(m);
      }
      this.textured = this.meshes.length > 0;
      this.applyLook();
      this.onChange();
      return this.textured;
    }).catch(() => false);
    return this.loading;
  }

  private loadFill(room: Room) {
    new GLTFLoader().loadAsync(room.url(room.meta.completion!.file)).then((gltf) => {
      if (this.room !== room) return;
      gltf.scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        const src = m.material as THREE.MeshBasicMaterial;
        if (src.map) {
          src.map.anisotropy = this.maxAniso;
          src.map.colorSpace = THREE.SRGBColorSpace;
        }
        m.material = this.makeMaterial(src.map ?? null, true);
        src.dispose();
        m.renderOrder = -5;
        this.fillMeshes.push(m);
      });
      for (const m of this.fillMeshes) {
        m.removeFromParent();
        this.group.add(m);
      }
      this.applyLook();
      this.onChange();
    }).catch(() => undefined);
  }

  setFill(on: boolean) {
    this.fillOn = on;
    localStorage.setItem("oda3d.fill", on ? "1" : "0");
    this.applyLook();
    this.onChange();
  }

  async setLook(l: Look) {
    this.look = l;
    if (l === "splat") await this.ensureSplat();
    else await this.ensureTexture();
    this.applyLook();
    this.onChange();
  }

  private blindFloor: THREE.Mesh | null = null;
  private clearColor: THREE.Color | null = null;

  /** Floor cells no photo saw (orange in the blind-spot view). seen: uint8 [nx, nz] (x-major). */
  setFloorSeen(seen: Uint8Array, origin: number[], dims: number[], voxel: number, lo: number[], hi: number[]) {
    const [nx, , nz] = dims;
    const rgba = new Uint8Array(nx * nz * 4);
    for (let ix = 0; ix < nx; ix++) {
      for (let iz = 0; iz < nz; iz++) {
        const x = origin[0] + (ix + 0.5) * voxel, z = origin[2] + (iz + 0.5) * voxel;
        const inside = x > lo[0] && x < hi[0] && z > lo[2] && z < hi[2];
        const k = (iz * nx + ix) * 4;  // texture row = z
        if (inside && !seen[ix * nz + iz]) rgba.set([255, 96, 10, 200], k);
      }
    }
    const tex = new THREE.DataTexture(rgba, nx, nz, THREE.RGBAFormat);
    tex.magFilter = THREE.NearestFilter;
    tex.needsUpdate = true;
    const g = new THREE.PlaneGeometry(nx * voxel, nz * voxel).rotateX(-Math.PI / 2);
    // PlaneGeometry uv.y runs from +z (v=0 after rotation) ... flip so that texture row 0 is at min z
    const uv = g.getAttribute("uv") as THREE.BufferAttribute;
    for (let i = 0; i < uv.count; i++) uv.setY(i, 1 - uv.getY(i));
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
    m.position.set(origin[0] + (nx * voxel) / 2, 0.012, origin[2] + (nz * voxel) / 2);
    m.renderOrder = 5;
    m.visible = this.look === "coverage";
    this.blindFloor = m;
    this.group.add(m);
  }

  private applyLook() {
    const splat = this.look === "splat" && !!this.splat;
    const cov = this.look === "coverage";
    if (this.blindFloor) this.blindFloor.visible = cov;
    const r = this.rendererRef;
    if (r) {
      this.clearColor ??= r.getClearColor(new THREE.Color());
      // holes in the reconstruction are places no photo saw: let them glow orange too
      r.setClearColor(cov ? new THREE.Color(0x6b2c00) : this.clearColor);
    }
    this.meshes.forEach((m) => (m.visible = !splat));
    this.fillMeshes.forEach((m) => (m.visible = !splat && this.fillOn));
    if (this.splat) this.splat.visible = splat;
    if (this.spark) this.spark.visible = splat;
    this.uniforms.covMode.value = this.look === "coverage" ? 1 : 0;
  }

  /** Is something else than the plain vertex-colored mesh being shown? */
  get covers(): boolean {
    return (this.look === "splat" && !!this.splat) || this.textured;
  }

  private async ensureSplat() {
    const room = this.room;
    if (this.splat || !room?.meta.splat) return;
    // the Spark renderer is only downloaded when a splat is actually shown
    const { SplatMesh, SparkRenderer } = await import("@sparkjsdev/spark");
    if (this.room !== room) return;
    const sm = new SplatMesh({ url: room.url(room.meta.splat.file) });
    await sm.initialized;
    if (this.room !== room) {
      sm.dispose();
      return;
    }
    this.splat = sm;
    this.group.add(sm);
    this.spark = new SparkRenderer({ renderer: this.rendererRef! });
    (this.sceneRef ?? this.group).add(this.spark);  // the renderer hook belongs to the scene root
  }

  rendererRef: THREE.WebGLRenderer | null = null;
  sceneRef: THREE.Scene | null = null;

  /** `?projection=0`: baked texture only (for comparison). */
  projection = new URLSearchParams(location.search).get("projection") !== "0";

  /**
   * Choose the photos for the current 3D camera (room coordinates = world / scale) and their global
   * weights. Penalty per photo, at the point we look at (T): angle between its ray and ours + a
   * resolution term (much farther away = blurrier) + a big penalty if T is outside its view. Weight
   * = 1 - penalty / penalty of the (K+1)-th best: a photo enters and leaves the set at weight 0.
   */
  update(cam: THREE.Camera, scale: number, target?: THREE.Vector3) {
    const L = this.layers;
    if (!this.projection || !this.textured || !this.cams.length || this.look !== "texture" || !this.rendererRef) {
      L.off();
      return;
    }
    const pos = cam.getWorldPosition(new THREE.Vector3()).divideScalar(scale);
    const dir = cam.getWorldDirection(new THREE.Vector3());
    let dist = target ? target.clone().divideScalar(scale).distanceTo(pos) : 2;
    if (!(dist > 0.3)) dist = 2;
    const T = pos.clone().addScaledVector(dir, dist);
    const b = T.clone().sub(pos).normalize();
    const pen = this.cams.map((c, i) => {
      const a = T.clone().sub(c.pos);
      const la = a.length();
      a.divideScalar(la);
      const ang = Math.acos(THREE.MathUtils.clamp(a.dot(b), -1, 1));
      const res = Math.max(0, Math.log(la / dist));
      return { i, p: ang + 0.3 * res + (c.fwd.dot(a) > 0.5 ? 0 : 3) };
    }).sort((x, y) => x.p - y.p);
    const thr = pen.length > SLOTS ? pen[SLOTS].p : pen[pen.length - 1].p + 1;
    const now = performance.now();
    let fading = false;
    for (let k = 0; k < SLOTS; k++) {
      const x = pen[k];
      if (!x) {
        L.set(k, null, 0);
        continue;
      }
      const g = Math.max(0, 1 - x.p / thr);
      const c = this.cams[x.i];
      const t = this.loaded.get(x.i);
      if (!t) {
        if (g > 0 && !this.requested.has(x.i)) {
          this.requested.add(x.i);
          this.photo(x.i).then((tex) => {
            this.loaded.set(x.i, { ...tex, at: performance.now() });
            this.onChange();
          }).catch(() => this.requested.delete(x.i));
        }
        L.set(k, null, 0);
        continue;
      }
      const fade = Math.min(1, (now - t.at) / FADE_MS);
      if (fade < 1) fading = true;
      L.set(k, { texture: t.texture, surface: t.surface, w2c: c.w2c, k: c.k, pos: c.pos, gain: c.gain }, g * fade);
    }
    // the dollhouse view cuts the ceiling away: so must the layers
    const clipY = this.clip[0] ? this.clip[0].constant / scale : 1e9;
    L.render(this.rendererRef, cam as THREE.PerspectiveCamera, scale, pos, clipY);
    if (fading) requestAnimationFrame(() => this.onChange());
  }

  private makeMaterial(map: THREE.Texture | null, fill = false): THREE.MeshBasicMaterial {
    // Single-sided FrontSide: back faces are mostly Poisson noise flaps and wall backs that would block the camera.
    // Decoupled from toneMappingExposure (toneMapped: false) so product brightness never washes out the 3D room.
    // fillMeshes use polygonOffset to sit cleanly behind room_tex.glb with zero Z-fighting.
    const mat = new THREE.MeshBasicMaterial({
      map,
      side: THREE.FrontSide,
      clippingPlanes: this.clip,
      toneMapped: false,
      polygonOffset: fill,
      polygonOffsetFactor: fill ? 2 : 0,
      polygonOffsetUnits: fill ? 2 : 0,
    });
    const shared = this.uniforms;
    // the shader text depends on `fill`: without its own cache key three.js would reuse one program for both
    mat.customProgramCacheKey = () => (fill ? "roomlook-fill" : "roomlook-tex");
    mat.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, shared);
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float _coverage;\nvarying vec3 vRoomP;\nvarying float vCov;")
        .replace("#include <project_vertex>", "#include <project_vertex>\nvRoomP = transformed;\nvCov = _coverage;");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", /* glsl */ `#include <common>
          ${BLEND_GLSL}
          uniform float covMode;
          varying vec3 vRoomP;
          varying float vCov;`)
        .replace("#include <map_fragment>", /* glsl */ `#include <map_fragment>
          {
            vec4 lb = layBlend(layZ(gl_FragCoord.z));
            if (lb.a > 0.0) diffuseColor.rgb = mix(diffuseColor.rgb, lb.rgb, clamp(lb.a / 2.0, 0.0, 1.0));
          }
          if (covMode > 0.5) {
            if (vCov < -0.5) diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.62, 0.3, 1.0), 0.6);  // AI-completed surface
            else if (vCov < 0.5) diffuseColor.rgb = ${fill
              ? "mix(diffuseColor.rgb, vec3(0.62, 0.3, 1.0), 0.6)"     // AI guess: violet
              : "mix(diffuseColor.rgb, vec3(1.0, 0.32, 0.02), 0.72)"};
            else if (vCov < 1.5) diffuseColor.rgb = mix(diffuseColor.rgb, vec3(1.0, 0.85, 0.1), 0.38);
          }`);
    };
    return mat;
  }

  dispose() {
    for (const m of this.meshes) {
      m.geometry.dispose();
      const mat = m.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      m.removeFromParent();
    }
    this.meshes = [];
    for (const m of this.fillMeshes) {
      m.geometry.dispose();
      const mat = m.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      m.removeFromParent();
    }
    this.fillMeshes = [];
    if (this.splat) {
      (this.splat as unknown as { dispose(): void }).dispose();
      this.splat.removeFromParent();
      this.splat = null;
    }
    if (this.spark) {
      (this.spark as unknown as { dispose?: () => void }).dispose?.();
      this.spark.removeFromParent();
      this.spark = null;
    }
    if (this.blindFloor) {
      this.blindFloor.geometry.dispose();
      (this.blindFloor.material as THREE.MeshBasicMaterial).map?.dispose();
      (this.blindFloor.material as THREE.MeshBasicMaterial).dispose();
      this.blindFloor.removeFromParent();
      this.blindFloor = null;
    }
    this.look = "texture";
    if (this.rendererRef && this.clearColor) this.rendererRef.setClearColor(this.clearColor);
    this.has3d = false;
    this.hasFill = false;
    this.hasSplat = false;
    this.textured = false;
    this.loading = null;
    this.loaded.clear();
    this.requested.clear();
    for (let k = 0; k < SLOTS; k++) this.layers.set(k, null, 0);
    this.layers.off();
  }
}
