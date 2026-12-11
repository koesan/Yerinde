// Three.js stage: photo mode (real photo + products with per-pixel occlusion and shadows on the real
// surfaces) and a 3D overview of the reconstructed room.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { type PhotoMeta, type Product, type Room, has3dRoom, loadDepth, loadFloorSeen, loadOccupancy } from "./data";
import { type PhotoLightEstimate, bakeContactShadowTexture, buildPseudoHdrRoomEnv, estimatePhotoLight } from "./lighting";
import { type Box, RoomPhysics } from "./physics";
import { type Look, RoomLook } from "./roomlook";

THREE.Cache.enabled = true;  // product GLBs are re-used (copies, undo)

export type Mode = "photo" | "3d";
export type View = "photo" | "depth" | "blend";

export interface Placed {
  uid: string;
  product: Product;
  root: THREE.Group;      // position (y = base height: floor, table top ...), rotation.y
  model: THREE.Object3D;  // inner GLB model (separate from contact shadow for photo-mode compositing)
  size: THREE.Vector3;    // bounding box size (m)
  baseSize: THREE.Vector3; // unscaled bounding box size (m)
  modelScale: number;     // user scale multiplier (1 for catalog, adjustable for custom GLBs)
  contact: THREE.Mesh;    // geometry-baked soft contact shadow under the product
  surface: boolean;       // small item that goes onto tables/counters while dragging
  red?: boolean;          // shown as a red silhouette: it cuts into a wall/object/another product
}

export interface LayoutItem { uid?: string; id: string; x: number; y?: number; z: number; ry: number }

interface PhotoCache {
  texture: THREE.Texture;
  depthTex: THREE.DataTexture;
  depth: Float32Array;    // meters (z-depth), 0 = unknown
  range: [number, number];  // 2nd / 98th percentile (for the depth colors)
  occluder: THREE.Mesh;   // depth surface in room coordinates: receives shadows, used for picking
  light: PhotoLightEstimate;
}

const DEPTH_PUSH = 0.03;     // m: real surfaces are pushed back so products standing on them are not clipped
const NEAR = 0.05, FAR = 100;
const SNAP_DEG = 15;
const NO_DEPTH = 1000;       // m, stored for unknown depth (never occludes)

const M4 = (a: number[][]) => new THREE.Matrix4().set(...(a.flat() as [number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number]));

export class Stage extends EventTarget {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  private overlayScene = new THREE.Scene();
  private bgScene = new THREE.Scene();
  private bgCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private bgMat: THREE.ShaderMaterial;
  private prodRT: THREE.WebGLRenderTarget;
  private compScene = new THREE.Scene();
  private compMat: THREE.ShaderMaterial;
  readonly photoCam = new THREE.PerspectiveCamera();
  readonly cam3d = new THREE.PerspectiveCamera(50, 1, 0.05, 200);
  readonly controls: OrbitControls;
  private roomGroup = new THREE.Group();     // room-derived geometry, scaled by the calibration factor
  private roomMesh: THREE.Mesh | null = null;
  private roomShadowMesh: THREE.Mesh | null = null;
  readonly look: RoomLook;
  private floorFill: THREE.Mesh | null = null;
  private markers = new THREE.Group();
  private shadowFloor: THREE.Mesh;
  private shadowMat = new THREE.ShadowMaterial({ opacity: 0.4, depthWrite: false });
  private roomShadowMat: THREE.ShadowMaterial;
  // shadows on real surfaces of the photo (elevated tables/counters + nearby vertical walls)
  private surfaceShadowMat = makeSurfaceShadowMaterial();
  private hemi = new THREE.HemisphereLight(0xffffff, 0x888888, 0.9);
  private sun = new THREE.DirectionalLight(0xffffff, 1.15);
  private ceilingClip = new THREE.Plane(new THREE.Vector3(0, -1, 0), 100);
  private loader = new GLTFLoader();
  private pmrem: THREE.PMREMGenerator;
  private defaultEnv: THREE.Texture;
  private roomEnv: THREE.Texture | null = null;
  private envPhotoCount = 0;
  private photos = new Map<number, Promise<PhotoCache>>();
  private ready = new Map<number, PhotoCache>();
  private raycaster = new THREE.Raycaster();
  private selBox: THREE.LineSegments;
  // 360° turn gizmo: a ring on the floor around the selected product, its knob marks the front (+Z)
  private rotRing = new THREE.Group();
  private rotKnob: THREE.Group;
  private ringR = 0;
  private label: HTMLDivElement;
  private measureLine: THREE.Line;
  private measureLabel: HTMLDivElement;
  private clearLines: THREE.LineSegments;
  private clearLabels: HTMLDivElement[] = [];
  private clearPts: ({ at: THREE.Vector3; cm: number } | null)[] = [];
  private dirty = true;
  private autoExposure = 1;
  private lightManual = false;
  private walkKeys = new Set<string>();
  private lastLoopTs = performance.now();
  private history: string[] = [];
  private histPos = -1;
  private restoring = false;
  private products = new Map<string, Product>();  // uid -> product (also for removed ones: undo)
  private blockedUntil = 0;
  private redMat = new THREE.MeshBasicMaterial({ color: 0xff3b3b, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false });

  readonly physics = new RoomPhysics();
  room: Room | null = null;
  mode: Mode = "photo";
  view: View = "photo";
  photoIndex = 0;
  /** While another tool owns the photo (removing a real object), clicks do not select/move products. */
  inputLocked = false;
  scale = 1;                     // calibration factor applied to the room (products keep true size)
  placed: Placed[] = [];
  selected: Placed | null = null;
  measuring = false;
  measurePts: THREE.Vector3[] = [];
  collisions = true;             // "wall mode": products can't go through walls/objects/each other
  showClearance = false;          // distances around the selected product (Settings)
  productsVisible = true;
  light = { exposure: 1, shadow: 0.4, azimuth: 35, elevation: 62 };

  constructor(private host: HTMLElement) {
    super();
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;  // soft via shadow.radius
    this.renderer.localClippingEnabled = true;
    this.renderer.autoClear = false;
    this.renderer.setClearColor(0xe7e6e2);  // the 3D view sits on the page's warm grey
    host.appendChild(this.renderer.domElement);

    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.defaultEnv = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.defaultEnv;
    this.scene.environmentIntensity = 0.35;

    this.bgMat = makeBackgroundMaterial();
    this.bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.bgMat));
    this.prodRT = new THREE.WebGLRenderTarget(1, 1, {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      depthTexture: new THREE.DepthTexture(1, 1),
    });
    this.compMat = makeCompositeMaterial(this.prodRT);
    this.compScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.compMat));
    this.roomShadowMat = makeRoomShadowMaterial(this.ceilingClip);
    this.scene.add(this.roomGroup, this.hemi, this.sun, this.sun.target);
    this.roomGroup.add(this.markers);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0005;
    this.sun.shadow.normalBias = 0.03;
    this.sun.shadow.radius = 4;

    this.shadowFloor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), this.shadowMat);
    this.shadowFloor.position.y = 0.002;
    this.shadowFloor.receiveShadow = true;
    this.shadowFloor.renderOrder = 1;
    this.scene.add(this.shadowFloor);

    this.selBox = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x4f8cff, depthTest: false, transparent: true }),
    );
    this.selBox.renderOrder = 10;
    this.selBox.visible = false;
    this.overlayScene.add(this.selBox);

    const ringMat = (color: number, opacity: number) =>
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false, side: THREE.DoubleSide });
    const track = new THREE.Mesh(new THREE.RingGeometry(0.985, 1.015, 128).rotateX(-Math.PI / 2), ringMat(0xffffff, 0.85));
    const shade = new THREE.Mesh(new THREE.RingGeometry(0.96, 1.04, 128).rotateX(-Math.PI / 2), ringMat(0x000000, 0.18));
    const ticks: THREE.Mesh[] = [];
    for (let k = 0; k < 4; k++) {  // marks every 90°
      const t = new THREE.Mesh(new THREE.PlaneGeometry(0.012, 0.07).rotateX(-Math.PI / 2), ringMat(0xffffff, 0.9));
      const a = (k * Math.PI) / 2;
      t.position.set(Math.sin(a), 0, Math.cos(a));
      t.rotation.y = a;
      ticks.push(t);
    }
    this.rotKnob = new THREE.Group();
    const knobOuter = new THREE.Mesh(new THREE.CircleGeometry(1, 40).rotateX(-Math.PI / 2), ringMat(0xffffff, 1));
    const knobInner = new THREE.Mesh(new THREE.CircleGeometry(0.62, 40).rotateX(-Math.PI / 2), ringMat(0x2f6bff, 1));
    knobInner.position.y = 0.001;
    this.rotKnob.add(knobOuter, knobInner);
    this.rotRing.add(shade, track, ...ticks, this.rotKnob);
    this.rotRing.traverse((o) => (o.renderOrder = 9));
    this.rotRing.visible = false;
    this.overlayScene.add(this.rotRing);

    this.measureLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: 0xffd84d, depthTest: false, transparent: true }),
    );
    this.measureLine.renderOrder = 11;
    this.measureLine.visible = false;
    this.overlayScene.add(this.measureLine);

    this.clearLines = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineDashedMaterial({ color: 0x5ee1a0, dashSize: 0.04, gapSize: 0.03, depthTest: false, transparent: true }),
    );
    this.clearLines.renderOrder = 11;
    this.clearLines.visible = false;
    this.overlayScene.add(this.clearLines);

    this.label = overlay(host, "dimlabel");
    this.measureLabel = overlay(host, "dimlabel measure");
    for (let i = 0; i < 4; i++) this.clearLabels.push(overlay(host, "dimlabel clear"));

    this.look = new RoomLook((i) => this.photo(i).then((c) => ({
      texture: c.texture, depthTex: c.depthTex, surface: c.occluder.geometry,
    })), () => {
      this.syncRoomMesh();
      this.dirty = true;
    }, [this.ceilingClip], this.renderer.capabilities.getMaxAnisotropy());
    this.look.rendererRef = this.renderer;
    this.look.sceneRef = this.scene;
    this.roomGroup.add(this.look.group);

    this.controls = new OrbitControls(this.cam3d, this.renderer.domElement);
    this.controls.enableDamping = true;
    // Allow looking upward at ceilings & upper walls when inside the room
    this.controls.maxPolarAngle = Math.PI * 0.85;
    this.controls.addEventListener("change", () => (this.dirty = true));

    window.addEventListener("keydown", (e) => {
      if ((e.target as HTMLElement)?.closest("input, textarea, select, dialog")) return;
      if (this.mode !== "3d") return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "ShiftLeft", "ShiftRight"].includes(e.code)) {
        this.walkKeys.add(e.code);
      }
    });
    window.addEventListener("keyup", (e) => this.walkKeys.delete(e.code));
    window.addEventListener("blur", () => this.walkKeys.clear());

    this.bindPointer();
    new ResizeObserver(() => this.layout()).observe(host);
    this.layout();
    const loop = (ts = performance.now()) => {
      requestAnimationFrame(loop);
      const dt = Math.min((ts - this.lastLoopTs) / 1000, 0.1);
      this.lastLoopTs = ts;
      if (this.mode === "3d") {
        if (this.stepWalk3d(dt)) this.dirty = true;
        if (this.controls.update()) this.dirty = true;
      }
      if (this.blockedUntil && performance.now() > this.blockedUntil) {
        this.blockedUntil = 0;
        this.updateSelection();
      }
      if (this.dirty) this.render();
    };
    loop();
  }

  // ---------------------------------------------------------------- room

  async setRoom(room: Room) {
    this.clearRoom();
    this.room = room;
    const { meta } = room;
    this.scale = Number(localStorage.getItem(`oda3d.calib:${room.id}`)) || 1;
    this.physics.scale = this.scale;
    this.roomGroup.scale.setScalar(this.scale);
    this.updateShadowCamera();
    this.history = [];
    this.histPos = -1;
    this.commit();

    meta.photos.forEach((p, i) => this.markers.add(makeMarker(p, i)));
    this.look.setRoom(room);
    loadFloorSeen(room).then((seen) => {
      const o = meta.occupancy;
      if (this.room !== room || !seen || !o) return;
      this.look.setFloorSeen(seen, o.origin, o.dims, o.voxel, meta.room.bounds_min, meta.room.bounds_max);
    }).catch(() => undefined);
    this.physics.setVolume(null);
    const occPr = loadOccupancy(room).then((data) => {
      if (this.room !== room || !data || !meta.occupancy) return;
      const o = meta.occupancy;
      this.physics.setVolume(data, o.origin, o.dims, o.voxel);
      this.refreshFit();
      this.dispatchEvent(new CustomEvent("physics"));
    }).catch(() => undefined);

    const meshPr = this.loader.loadAsync(room.url(meta.mesh.file)).then((gltf) => {
      if (this.room !== room) return;
      let mesh: THREE.Mesh | null = null;
      gltf.scene.traverse((o) => {
        if ((o as THREE.Mesh).isMesh && !mesh) mesh = o as THREE.Mesh;
      });
      if (!mesh) return;
      const m = mesh as THREE.Mesh;
      srgbVertexColors(m.geometry);
      // Decoupled from toneMappingExposure; always FrontSide so backfaces/noise flaps never block the camera
      m.material = new THREE.MeshBasicMaterial({
        vertexColors: true,
        side: THREE.FrontSide,
        clippingPlanes: [this.ceilingClip],
        toneMapped: false,
      });
      m.removeFromParent();
      m.position.set(0, 0, 0);
      this.roomMesh = m;
      // Transparent shadow-receiving overlay for 3D mode (products cast real shadows onto 3D walls/tables/floor)
      const sm = new THREE.Mesh(m.geometry, this.roomShadowMat);
      sm.receiveShadow = true;
      sm.renderOrder = 2;
      sm.visible = false;
      this.roomShadowMesh = sm;
      this.syncRoomMesh();
      this.roomGroup.add(m, sm);
      const lo = new THREE.Vector3(...meta.room.bounds_min), hi = new THREE.Vector3(...meta.room.bounds_max);
      this.floorFill = makeFloorFill(m.geometry, lo, hi);
      this.syncRoomMesh();
      this.roomGroup.add(this.floorFill);
      this.physics.build(m.geometry, lo, hi);
      this.updateSelection();
      this.dispatchEvent(new CustomEvent("physics"));
    }).catch(() => undefined);

    const ceil = meta.room.ceiling_height_m ?? meta.room.bounds_max[1];
    this.ceilingClip.constant = (ceil - 0.25) * this.scale;
    this.frame3d();
    // Await photo 0 + physics/mesh readiness together so saved layout restoration & immediate placement have full collision data
    await Promise.all([this.showPhoto(0), occPr, meshPr]);
  }

  /** Smooth WASD / arrow-key horizontal navigation in 3D room mode. */
  private stepWalk3d(dt: number): boolean {
    if (!this.walkKeys.size) return false;
    const speed = (this.walkKeys.has("ShiftLeft") || this.walkKeys.has("ShiftRight") ? 3.2 : 1.5) * dt;
    const fwd = new THREE.Vector3();
    this.cam3d.getWorldDirection(fwd);
    fwd.y = 0;
    if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1);
    fwd.normalize();
    const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize();
    const move = new THREE.Vector3();
    if (this.walkKeys.has("KeyW") || this.walkKeys.has("ArrowUp")) move.add(fwd);
    if (this.walkKeys.has("KeyS") || this.walkKeys.has("ArrowDown")) move.sub(fwd);
    if (this.walkKeys.has("KeyD") || this.walkKeys.has("ArrowRight")) move.add(right);
    if (this.walkKeys.has("KeyA") || this.walkKeys.has("ArrowLeft")) move.sub(right);
    if (move.lengthSq() < 1e-6) return false;
    move.normalize().multiplyScalar(speed);
    this.cam3d.position.add(move);
    this.controls.target.add(move);
    return true;
  }

  /**
   * Pseudo-HDR equirectangular IBL synthesized from the loaded room photo(s), replacing the flat
   * studio cubemap with real room colors and boosted window/lamp specular highlights.
   */
  private refreshRoomEnvironment() {
    if (!this.room) return;
    const inputs: { img: HTMLImageElement | ImageBitmap; c2w: number[][]; K: number[][]; width: number; height: number }[] = [];
    this.ready.forEach((cache, idx) => {
      const p = this.room?.meta.photos[idx];
      const img = cache.texture.image as HTMLImageElement | ImageBitmap | undefined;
      if (p && img) inputs.push({ img, c2w: p.c2w, K: p.K, width: p.width, height: p.height });
    });
    if (!inputs.length) return;
    const env = buildPseudoHdrRoomEnv(this.pmrem, inputs);
    if (!env) return;
    this.roomEnv?.dispose();
    this.roomEnv = env;
    this.envPhotoCount = inputs.length;
    this.scene.environment = this.roomEnv;
    this.scene.environmentIntensity = 0.85;
    this.dirty = true;
  }

  private updateShadowCamera() {
    if (!this.room) return;
    const { bounds_min: lo, bounds_max: hi } = this.room.meta.room;
    const s = this.scale;
    const size = Math.max(hi[0] - lo[0], hi[2] - lo[2]) * s;
    this.shadowFloor.scale.set((hi[0] - lo[0]) * s + 4, 1, (hi[2] - lo[2]) * s + 4);
    const sh = this.sun.shadow.camera;
    const r = size / 2 + 1.5;
    Object.assign(sh, { left: -r, right: r, top: r, bottom: -r, near: 0.1, far: 40 });
    sh.updateProjectionMatrix();
    this.applyLightSettings();
  }

  clearRoom() {
    for (const p of [...this.placed]) this.remove(p, false);
    this.ready.forEach((c) => disposeCache(c));
    this.photos.clear();
    this.ready.clear();
    this.bgMat.uniforms.map.value = null;
    this.bgMat.uniforms.depthTex.value = null;
    this.compMat.uniforms.photoMap.value = null;
    this.compMat.uniforms.photoDepth.value = null;
    if (this.roomMesh) {
      this.roomMesh.geometry.dispose();
      (this.roomMesh.material as THREE.Material).dispose();
      this.roomMesh.removeFromParent();
      this.roomMesh = null;
    }
    if (this.roomShadowMesh) {
      this.roomShadowMesh.removeFromParent();
      this.roomShadowMesh = null;
    }
    if (this.floorFill) {
      this.floorFill.geometry.dispose();
      (this.floorFill.material as THREE.Material).dispose();
      this.floorFill.removeFromParent();
      this.floorFill = null;
    }
    this.physics.ready = false;
    this.physics.setVolume(null);
    this.roomEnv?.dispose();
    this.roomEnv = null;
    this.envPhotoCount = 0;
    this.scene.environment = this.defaultEnv;
    this.scene.environmentIntensity = 0.35;
    this.markers.clear();
    this.room?.dispose?.();
    this.room = null;
    this.products.clear();
    this.measureClear();
    this.dirty = true;
  }

  private photo(i: number): Promise<PhotoCache> {
    let pr = this.photos.get(i);
    if (!pr) {
      const room = this.room;
      pr = this.buildPhoto(i);
      this.photos.set(i, pr);
      pr.then((c) => {
        if (this.room === room) {
          this.ready.set(i, c);
          // Build pseudo-HDR room IBL from loaded photos (immediately on photo 0, and once more when >=3 photos loaded)
          if (this.envPhotoCount === 0 || (this.ready.size >= 3 && this.envPhotoCount < 3)) {
            this.refreshRoomEnvironment();
          }
        } else disposeCache(c);
      }).catch(() => this.photos.delete(i));
    }
    return pr;
  }

  private async buildPhoto(i: number): Promise<PhotoCache> {
    const room = this.room!;
    const p = room.meta.photos[i];
    const [texture, depth] = await Promise.all([
      new THREE.TextureLoader().loadAsync(room.url(p.file)),
      loadDepth(room, p),
    ]);
    texture.colorSpace = THREE.SRGBColorSpace;
    // mipmaps: in the 3D view the photos are also seen from far away (no shimmering)
    texture.generateMipmaps = true;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    // NearestFilter eliminates bilinear depth-bleeding curtains across object edges & NO_DEPTH boundaries
    const half = new Uint16Array(depth.length);
    for (let k = 0; k < depth.length; k++) half[k] = THREE.DataUtils.toHalfFloat(depth[k] > 0 ? depth[k] : NO_DEPTH);
    const depthTex = new THREE.DataTexture(half, p.depth_width, p.depth_height, THREE.RedFormat, THREE.HalfFloatType);
    depthTex.minFilter = depthTex.magFilter = THREE.NearestFilter;
    depthTex.needsUpdate = true;
    const occluder = new THREE.Mesh(buildSurface(p, depth), this.surfaceShadowMat);
    occluder.receiveShadow = true;
    occluder.renderOrder = 1;
    occluder.visible = false;
    occluder.userData.photo = i;
    this.roomGroup.add(occluder);
    const light = estimatePhotoLight(texture.image as HTMLImageElement, p.c2w, p.K, p.width, p.height);
    return { texture, depthTex, depth, range: depthRange(depth), occluder, light };
  }

  async showPhoto(i: number) {
    if (!this.room) return;
    const n = this.room.meta.photos.length;
    i = ((i % n) + n) % n;
    this.photoIndex = i;
    this.dispatchEvent(new CustomEvent("loading", { detail: true }));
    try {
      const c = await this.photo(i);
      if (this.photoIndex !== i || !this.room) return;
      const p = this.room.meta.photos[i];
      const u = this.bgMat.uniforms;
      u.map.value = c.texture;
      u.depthTex.value = c.depthTex;
      u.range.value.set(c.range[0], c.range[1]);
      const cu = this.compMat.uniforms;
      cu.photoMap.value = c.texture;
      cu.photoDepth.value = c.depthTex;
      cu.depthTexel.value.set(1 / p.depth_width, 1 / p.depth_height);
      this.applyLight(c.light);
      this.setPhotoCamera(p);
      this.setMode("photo");
      this.photo((i + 1) % n);  // warm up the neighbour
    } finally {
      this.dispatchEvent(new CustomEvent("loading", { detail: false }));
      this.dispatchEvent(new CustomEvent("photo", { detail: i }));
    }
  }

  private setPhotoCamera(p: PhotoMeta) {
    const K = p.K;
    const m = M4(p.c2w);
    m.multiply(new THREE.Matrix4().makeScale(1, -1, -1));  // OpenCV -> three.js camera axes
    const pos = new THREE.Vector3(), quat = new THREE.Quaternion(), s = new THREE.Vector3();
    m.decompose(pos, quat, s);
    this.photoCam.position.copy(pos.multiplyScalar(this.scale));
    this.photoCam.quaternion.copy(quat);
    this.photoCam.updateMatrixWorld(true);
    const left = (-K[0][2] * NEAR) / K[0][0];
    const right = ((p.width - K[0][2]) * NEAR) / K[0][0];
    const top = (K[1][2] * NEAR) / K[1][1];
    const bottom = (-(p.height - K[1][2]) * NEAR) / K[1][1];
    this.photoCam.projectionMatrix.makePerspective(left, right, top, bottom, NEAR, FAR);
    this.photoCam.projectionMatrixInverse.copy(this.photoCam.projectionMatrix).invert();
    this.bgMat.uniforms.scale.value = this.scale;
    this.compMat.uniforms.scale.value = this.scale;
    this.layout();
  }

  private applyLight(l: PhotoCache["light"]) {
    this.hemi.color.copy(l.top);
    this.hemi.groundColor.copy(l.bottom);
    this.sun.color.copy(l.sunColor);
    this.autoExposure = THREE.MathUtils.clamp(l.luminance / 0.55, 0.65, 1.2);
    if (!this.lightManual) {
      this.light.azimuth = l.azimuthDeg;
      this.light.elevation = l.elevationDeg;
      this.dispatchEvent(new CustomEvent("light-auto", { detail: { ...this.light } }));
    }
    this.applyLightSettings();
  }

  /** Product brightness, shadow strength and sun direction (user adjustable). */
  setLight(l: Partial<Stage["light"]>, manual = true) {
    if (manual && (l.azimuth !== undefined || l.elevation !== undefined)) this.lightManual = true;
    Object.assign(this.light, l);
    this.applyLightSettings();
  }

  resetAutoLight() {
    this.lightManual = false;
    const c = this.ready.get(this.photoIndex);
    if (c) this.applyLight(c.light);
    else this.applyLightSettings();
  }

  private applyLightSettings() {
    const L = this.light;
    this.renderer.toneMappingExposure = this.autoExposure * L.exposure;
    this.shadowMat.opacity = this.surfaceShadowMat.opacity = this.roomShadowMat.opacity = L.shadow;
    this.shadowMat.visible = this.surfaceShadowMat.visible = this.roomShadowMat.visible = L.shadow > 0.01;
    const az = THREE.MathUtils.degToRad(L.azimuth), el = THREE.MathUtils.degToRad(L.elevation);
    this.sun.target.position.set(0, 0, 0);
    this.sun.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(8);
    this.dirty = true;
  }

  private clickStart = { x: 0, y: 0, free: false };
  markersShown = localStorage.getItem("oda3d.markers") !== "0";

  /** Photo points (camera positions) in the 3D view: shown or hidden. */
  setMarkersShown(on: boolean) {
    this.markersShown = on;
    localStorage.setItem("oda3d.markers", on ? "1" : "0");
    this.markers.visible = this.mode === "3d" && on;
    this.dirty = true;
  }

  /** True when the loaded room includes 3D reconstruction assets (not photo-only mode). */
  get has3d(): boolean {
    return has3dRoom(this.room?.meta);
  }

  setMode(mode: Mode) {
    if (mode === "3d" && !this.has3d) mode = "photo";
    this.mode = mode;
    const photo = mode === "photo";
    if (photo) this.walkKeys.clear();
    this.ready.forEach((o, k) => (o.occluder.visible = photo && k === this.photoIndex));
    this.look.group.visible = !photo;
    if (!photo) this.look.ensureTexture();  // photo texture: only downloaded when the 3D view is used
    this.syncRoomMesh();
    // Dual-layer grounding: shadowFloor receives clean floor shadows in BOTH photo and 3D modes
    this.shadowFloor.visible = true;
    this.markers.visible = !photo && this.markersShown;
    this.controls.enabled = !photo;
    this.layout();
    this.dispatchEvent(new CustomEvent("mode", { detail: mode }));
  }

  /** The vertex-colored mesh is the fallback look (and always the picking/physics surface). */
  private syncRoomMesh() {
    const d3 = this.mode === "3d";
    if (this.roomMesh) this.roomMesh.visible = d3 && !this.look.covers;
    if (this.roomShadowMesh) this.roomShadowMesh.visible = d3 && !(this.look.look === "splat" && this.look.covers);
    // splats fill the floor themselves; the flat fill would cut through them
    if (this.floorFill) this.floorFill.visible = d3 && !(this.look.look === "splat" && this.look.covers);
  }

  async setLook(l: Look) {
    await this.look.setLook(l);
    this.dispatchEvent(new CustomEvent("look", { detail: l }));
  }

  depthRangeNow(): [number, number] | null {
    const c = this.ready.get(this.photoIndex);
    return c ? [c.range[0] * this.scale, c.range[1] * this.scale] : null;
  }

  /** photo | depth (colored depth map) | blend (both). */
  setView(v: View) {
    this.view = v;
    this.bgMat.uniforms.view.value = v === "photo" ? 0 : v === "depth" ? 1 : 2;
    this.dirty = true;
  }

  frame3d(top = false) {
    if (!this.room) return;
    const { bounds_min: lo, bounds_max: hi } = this.room.meta.room;
    const s = this.scale;
    const sx = (hi[0] - lo[0]) * s, sz = (hi[2] - lo[2]) * s;
    this.controls.target.set(0, top ? 0 : 0.6, 0);
    if (top) this.cam3d.position.set(0.001, Math.max(sx, sz) * 1.35 + hi[1] * s, 0.01);
    else this.cam3d.position.set(sx * 0.75, (hi[1] * s) + Math.max(sx, sz) * 0.9, sz * 1.05);
    this.controls.update();
    this.dirty = true;
  }

  setCalibration(scale: number) {
    if (!this.room) return;
    this.scale = scale;
    this.physics.scale = scale;
    localStorage.setItem(`oda3d.calib:${this.room.id}`, String(scale));
    this.roomGroup.scale.setScalar(scale);
    const ceil = this.room.meta.room.ceiling_height_m ?? this.room.meta.room.bounds_max[1];
    this.ceilingClip.constant = (ceil - 0.25) * scale;
    this.updateShadowCamera();
    this.setPhotoCamera(this.room.meta.photos[this.photoIndex]);
    this.measureClear();
    this.updateSelection();
  }

  // ---------------------------------------------------------------- products

  /** Adds a product; returns null if the room changed while the model was loading. */
  async add(product: Product, at?: Partial<LayoutItem>, opts: { save?: boolean; select?: boolean } = {}): Promise<Placed | null> {
    const room = this.room;
    const gltf = await this.loader.loadAsync(product.model);
    const model = gltf.scene;
    if (this.room !== room || !room) {
      model.traverse((o) => (o as THREE.Mesh).isMesh && (o as THREE.Mesh).geometry.dispose());
      return null;
    }
    model.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.castShadow = true;
        m.receiveShadow = true;
        const aniso = this.renderer.capabilities.getMaxAnisotropy();
        for (const mat of ([] as THREE.Material[]).concat(m.material)) {
          for (const v of Object.values(mat)) if (v instanceof THREE.Texture) v.anisotropy = aniso;
        }
      }
    });
    // Auto-normalize obviously out-of-scale custom GLBs (mm -> m or cm -> m)
    const rawBox = new THREE.Box3().setFromObject(model);
    const rawSize = rawBox.getSize(new THREE.Vector3());
    if (product.custom) {
      const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z);
      if (maxDim > 20) model.scale.multiplyScalar(0.001);       // millimeters -> meters
      else if (maxDim > 4.5) model.scale.multiplyScalar(0.01);  // centimeters -> meters
      model.updateMatrixWorld(true);
    }
    // pivot: footprint center on the floor (y = 0)
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const baseSize = size.clone();
    const c = box.getCenter(new THREE.Vector3());
    model.position.set(-c.x, -box.min.y, -c.z);
    model.updateMatrixWorld(true);
    const root = new THREE.Group();
    root.add(model);
    // Geometry-baked soft contact shadow (actual legs, base & underside AO)
    const baked = bakeContactShadowTexture(this.renderer, model, size);
    const contact = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: baked.texture, transparent: true, depthWrite: false, opacity: 0.72, toneMapped: false }),
    );
    contact.scale.set(baked.width, 1, baked.depth);
    contact.position.y = 0.003;
    contact.renderOrder = 2;
    root.add(contact);
    const surface = product.placement ? product.placement === "surface" : Math.max(size.x, size.z) < 0.6 && size.y < 0.8;
    const placed: Placed = { uid: at?.uid ?? newId(), product, root, model, size, baseSize, modelScale: 1, contact, surface };
    root.userData.placed = placed;
    root.visible = this.productsVisible;
    const p = at && at.x !== undefined && at.z !== undefined ? { x: at.x, y: at.y ?? 0, z: at.z, ry: at.ry ?? 0 } : this.defaultSpot(placed);
    root.position.set(p.x, p.y, p.z);
    root.rotation.y = p.ry;
    this.scene.add(root);
    this.placed.push(placed);
    this.products.set(placed.uid, product);
    if (opts.select !== false) this.select(placed);
    if (opts.save !== false) this.saveLayout();
    this.refreshFit();
    return placed;
  }

  /** A product got a new model or size (link products: stand-in -> 3D model, corrected dimensions).
   * Every placed copy is swapped in place (same spot, rotation, selection). A copy that is being carried
   * is left alone; returns how many were skipped (call again after the carry ends). */
  async replaceProduct(product: Product): Promise<number> {
    let skipped = 0;
    const olds = this.placed.filter((p) => p.product.id === product.id);
    for (const [uid, prod] of this.products) if (prod.id === product.id) this.products.set(uid, product);
    for (const p of olds) {
      if (this.carrying === p) {
        skipped++;
        continue;
      }
      const pose = { uid: p.uid, id: product.id, x: p.root.position.x, y: p.root.position.y, z: p.root.position.z, ry: p.root.rotation.y };
      const wasSelected = this.selected === p;
      const room = this.room;
      let gltfOk = true;
      try {
        await this.loader.loadAsync(product.model);  // fetch first: the old copy stays until the new one exists
      } catch {
        gltfOk = false;
      }
      if (!gltfOk || this.room !== room || !this.placed.includes(p)) continue;
      this.remove(p, false);
      const q = await this.add(product, pose, { save: false, select: false });
      if (q && wasSelected) this.select(q);
    }
    if (olds.length) this.saveLayout();
    return skipped;
  }

  get carryingProduct(): Product | null {
    return this.carrying?.product ?? null;
  }

  /** Resize a placed product (primarily for custom uploaded .glb models). */
  setProductScale(p: Placed | null, factor: number, save = true) {
    if (!p || !(factor > 0.05 && factor <= 5)) return;
    p.modelScale = factor;
    p.root.scale.setScalar(factor);
    p.size.copy(p.baseSize).multiplyScalar(factor);
    this.updateSelection();
    if (save) this.saveLayout();
  }

  /** Where a new product goes: on a free spot of the floor (or a surface) in front of the current view. */
  private defaultSpot(p: Placed): { x: number; y: number; z: number; ry: number } {
    const cam = this.activeCam();
    for (const ndcY of [-0.25, -0.45, -0.1, -0.7]) {
      this.raycaster.setFromCamera(new THREE.Vector2(0, ndcY), cam);
      let hit = this.floorHit(this.raycaster.ray);
      let y = 0;
      if (p.surface) {
        const s = this.surfacePick(this.raycaster.ray, null);
        if (s && s.up) { hit = s.point; y = s.point.y; }
      }
      if (hit && hit.distanceTo(cam.position) < 6) {
        const ry = snapAngle(Math.atan2(cam.position.x - hit.x, cam.position.z - hit.z));  // face the camera
        const pose = { x: hit.x, y, z: hit.z, ry };
        this.clampToRoom(pose, p.size);
        const q = this.collisions ? this.freeSpotNear(p, pose) : pose;
        if (q !== pose || p.surface) {
          // moved aside (or a small item): rest on whatever is under the final spot
          q.y = this.physics.support({ pose: q, size: p.size }, pose.y + 0.05, this.otherBoxes(p));
        }
        return q;
      }
    }
    return { x: 0, y: 0, z: 0, ry: 0 };
  }

  /**
   * Nearest free pose around `pose` (spiral search, also turned by 90°), inside the room bounds and
   * visible in the current view. If nothing fits, the requested pose is kept and "nofit" is fired.
   */
  private freeSpotNear(p: Placed, pose: { x: number; y: number; z: number; ry: number }, maxR = 2.5, notify = true, sameSurface = false) {
    const others = this.otherBoxes(p);
    const free = (q: typeof pose) => !this.physics.collides({ pose: q, size: p.size }, others) &&
      // stay on the same table/counter: the surface under the new spot must be at the same height
      (!sameSurface || Math.abs(this.physics.support({ pose: q, size: p.size }, pose.y + 0.06, others) - pose.y) < 0.06);
    if (free(pose)) return pose;
    const cam = this.activeCam();
    const inRoom = (q: typeof pose) => {
      const c = this.clampToRoom({ x: q.x, z: q.z, ry: q.ry }, p.size, 0.02);
      return Math.abs(c.x - q.x) < 1e-6 && Math.abs(c.z - q.z) < 1e-6;
    };
    const visible = (q: typeof pose) => {
      const c = new THREE.Vector3(q.x, q.y + p.size.y / 2, q.z);
      const v = c.clone().project(cam);
      if (!(v.z < 1 && Math.abs(v.x) < 0.9 && Math.abs(v.y) < 0.95)) return false;
      return this.mode !== "photo" || !this.hiddenInPhoto(c, v);
    };
    for (let r = 0.05; r <= maxR + 1e-6; r += r < 0.5 ? 0.05 : 0.1) {
      const n = Math.max(8, Math.round(r * 24));
      for (let a = 0; a < n; a++) {
        const t = (a / n) * Math.PI * 2;
        for (const ry of [pose.ry, pose.ry + Math.PI / 2]) {
          const q = { ...pose, ry, x: pose.x + Math.cos(t) * r, z: pose.z + Math.sin(t) * r };
          if (inRoom(q) && visible(q) && free(q)) return q;
        }
      }
    }
    if (notify) this.dispatchEvent(new CustomEvent("nofit", { detail: { p, elsewhere: this.fitsAnywhere(p, others) } }));
    return pose;
  }

  /** Copy next to the original (to its right, or the nearest free spot) in one undo step. */
  async duplicate(p: Placed | null = this.selected): Promise<Placed | null> {
    if (!p) return null;
    const ry = p.root.rotation.y, off = p.size.x + 0.05;
    const pose = { x: p.root.position.x + Math.cos(ry) * off, y: p.root.position.y, z: p.root.position.z - Math.sin(ry) * off, ry };
    this.clampToRoom(pose, p.size);
    const probe = { ...p, root: p.root, uid: "_" } as Placed;  // same size, no self-collision with the original
    const q = this.collisions ? this.freeSpotNear(probe, pose) : pose;
    q.y = this.physics.support({ pose: q, size: p.size }, pose.y + 0.05, this.placed.map((o) => this.boxOf(o)));
    return this.add(p.product, q);
  }

  /** Coarse search over the whole floor (any view, 0°/90°): does the product fit anywhere in the room? */
  private fitsAnywhere(p: Placed, others: Box[]): boolean {
    if (!this.room) return false;
    const { bounds_min: lo, bounds_max: hi } = this.room.meta.room;
    const s = this.scale;
    for (let x = lo[0] * s; x <= hi[0] * s; x += 0.1) {
      for (let z = lo[2] * s; z <= hi[2] * s; z += 0.1) {
        for (const ry of [0, Math.PI / 2]) {
          const q = { x, y: 0, z, ry };
          const c = this.clampToRoom({ ...q }, p.size, 0.02);
          if (Math.abs(c.x - x) > 1e-6 || Math.abs(c.z - z) > 1e-6) continue;
          if (!this.physics.collides({ pose: q, size: p.size }, others)) return true;
        }
      }
    }
    return false;
  }

  /** Is the world point behind a real surface of the current photo (e.g. behind the fridge)? */
  private hiddenInPhoto(world: THREE.Vector3, ndc: THREE.Vector3): boolean {
    const c = this.ready.get(this.photoIndex);
    if (!c || !this.room) return false;
    const ph = this.room.meta.photos[this.photoIndex];
    const u = Math.floor(((ndc.x + 1) / 2) * ph.depth_width), v = Math.floor(((1 - ndc.y) / 2) * ph.depth_height);
    const d = c.depth[Math.min(ph.depth_height - 1, Math.max(0, v)) * ph.depth_width + Math.min(ph.depth_width - 1, Math.max(0, u))];
    if (!(d > 0)) return false;
    const zCam = -world.clone().applyMatrix4(this.photoCam.matrixWorldInverse).z;  // z-depth of the point
    return d * this.scale < zCam - 0.15;
  }

  remove(p: Placed, save = true) {
    if (this.carrying === p) {
      this.carrying = null;
      this.renderer.domElement.style.cursor = "";
      this.dispatchEvent(new CustomEvent("carry", { detail: null }));
    }
    p.root.removeFromParent();
    p.root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      m.geometry.dispose();
      const orig = m.userData.mat as THREE.Material | THREE.Material[] | undefined;
      const mats = orig ?? m.material;
      for (const mat of Array.isArray(mats) ? mats : [mats]) {
        if (!mat || mat === this.redMat) continue;
        if (m === p.contact) (mat as THREE.MeshBasicMaterial).map?.dispose();
        mat.dispose();
      }
    });
    this.placed = this.placed.filter((q) => q !== p);
    if (this.selected === p) this.select(null);
    if (save) this.saveLayout();
    this.refreshFit();
  }

  private boxOf(p: Placed, pose?: Partial<Box["pose"]>): Box {
    const r = p.root;
    return { pose: { x: r.position.x, y: r.position.y, z: r.position.z, ry: r.rotation.y, ...pose }, size: p.size };
  }

  private otherBoxes(p: Placed): Box[] {
    return this.placed.filter((q) => q !== p).map((q) => this.boxOf(q));
  }

  private blocked(p: Placed, pose: Partial<Box["pose"]>): boolean {
    return this.collisions && this.physics.collides(this.boxOf(p, pose), this.otherBoxes(p));
  }

  /** Visual feedback: the selection box turns red for a moment. */
  private flashBlocked() {
    (this.selBox.material as THREE.LineBasicMaterial).color.set(0xff5d5d);
    this.blockedUntil = performance.now() + 450;
    this.dispatchEvent(new CustomEvent("blocked"));
    this.dirty = true;
  }

  rotateSelected(deg: number) {
    const c = this.carrying;
    if (c) {  // while carrying: turn freely, the fit is checked when it is put down
      c.root.rotation.y += THREE.MathUtils.degToRad(deg);
      this.updateSelection();
      return;
    }
    this.setRotation(this.selected, (this.selected?.root.rotation.y ?? 0) + THREE.MathUtils.degToRad(deg));
  }

  /** Absolute rotation (radians); refused in wall mode if the product would cut into something. */
  setRotation(p: Placed | null, ry: number, save = true): boolean {
    if (!p) return false;
    const wasFree = !this.blocked(p, {});
    if (wasFree && this.blocked(p, { ry })) {
      this.flashBlocked();
      return false;
    }
    p.root.rotation.y = ry;
    this.updateSelection();
    if (save) this.saveLayout();
    return true;
  }

  /** Raise/lower the selected product (e.g. a shelf or a lamp on a counter). */
  nudgeHeight(dy: number) {
    const p = this.selected;
    if (!p) return;
    const y = Math.max(0, p.root.position.y + dy);
    if (!this.blocked(p, {}) && this.blocked(p, { y })) return this.flashBlocked();
    p.root.position.y = y;
    p.contact.visible = false;  // floating: no contact shadow until it is put on a surface
    this.updateSelection();
    this.saveLayout();
  }

  /** Drop the product onto the nearest surface below it (floor, real table/counter, another product). */
  dropToSurface(p: Placed | null = this.selected): number | null {
    if (!p) return null;
    const from = p.root.position.y + Math.max(0.05, p.size.y * 0.5);
    const y = this.physics.support(this.boxOf(p), from, this.otherBoxes(p));
    p.root.position.y = y;
    p.contact.visible = true;
    this.updateSelection();
    this.saveLayout();
    return y;
  }

  /** Push the product backwards (its -Z side) until it touches a wall/object. */
  pushToWall(p: Placed | null = this.selected): boolean {
    if (!p || !(this.physics.ready || this.physics.hasVolume)) return false;
    const back = this.physics.clearance(this.boxOf(p), this.otherBoxes(p), 3)[3];
    if (back === null) return false;
    const d = Math.max(0, back - 0.015);
    const ry = p.root.rotation.y;
    // local -Z in world: (-sin ry, -cos ry)
    p.root.position.x += -Math.sin(ry) * d;
    p.root.position.z += -Math.cos(ry) * d;
    this.updateSelection();
    this.saveLayout();
    return true;
  }

  setCollisions(on: boolean) {
    this.collisions = on;
    this.updateSelection();
    this.dispatchEvent(new CustomEvent("collisions", { detail: on }));
  }

  /** Red silhouette for every product that cuts into something (only in realistic/wall mode). */
  refreshFit() {
    const bad: Placed[] = [];
    for (const p of this.placed) {
      const red = this.collisions && this.blocked(p, {});
      if (red) bad.push(p);
      this.setRed(p, red);
    }
    this.dispatchEvent(new CustomEvent("fit", { detail: bad }));
    this.dirty = true;
  }

  private setRed(p: Placed, on: boolean) {
    if (!!p.red === on) return;
    p.red = on;
    p.root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh || m === p.contact) return;
      if (on) {
        m.userData.mat = m.material;
        m.material = this.redMat;
        m.renderOrder = 20;
        m.castShadow = false;
      } else if (m.userData.mat) {
        m.material = m.userData.mat;
        m.renderOrder = 0;
        m.castShadow = true;
      }
    });
    p.contact.visible = !on;
  }

  setClearance(on: boolean) {
    this.showClearance = on;
    this.updateSelection();
  }

  setProductsVisible(v: boolean) {
    this.productsVisible = v;
    this.placed.forEach((p) => (p.root.visible = v));
    this.updateSelection();
  }

  select(p: Placed | null) {
    this.selected = p;
    this.updateSelection();
    this.dispatchEvent(new CustomEvent("select", { detail: p }));
  }

  private updateSelection() {
    const p = this.productsVisible ? this.selected : null;
    this.selBox.visible = !!p;
    if (p && !this.blockedUntil) {
      (this.selBox.material as THREE.LineBasicMaterial).color.set(this.blocked(p, {}) ? 0xff5d5d : 0x4f8cff);
    }
    this.label.hidden = !p;
    this.rotRing.visible = !!p && !this.carrying;
    if (p) {
      this.ringR = Math.hypot(p.size.x, p.size.z) / 2 + 0.14;
      this.rotRing.scale.setScalar(this.ringR);
      this.rotRing.position.set(p.root.position.x, p.root.position.y + 0.012, p.root.position.z);
      this.rotRing.rotation.y = p.root.rotation.y;
      const kr = THREE.MathUtils.clamp(this.ringR * 0.07, 0.045, 0.1) / this.ringR;
      this.rotKnob.scale.setScalar(kr);
      this.rotKnob.position.set(0, 0.002, 1);
    }
    this.clearLines.visible = false;
    this.clearPts = [];
    if (p) {
      const { x, z } = p.size;
      const hx = x / 2, hz = z / 2, y = 0.01;
      const pts = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]].map(([a, b]) => new THREE.Vector3(a, y, b));
      const seg = [0, 1, 1, 2, 2, 3, 3, 0].map((k) => pts[k]);
      this.selBox.geometry.setFromPoints(seg);
      this.selBox.position.copy(p.root.position);
      this.selBox.rotation.y = p.root.rotation.y;
      const lift = p.root.position.y > 0.01 ? ` · ${cm(p.root.position.y)} cm yüksekte` : "";
      this.label.textContent = `${p.product.name} · ${cm(p.size.x)} × ${cm(p.size.z)} × ${cm(p.size.y)} cm${lift}`;
      if (this.showClearance && (this.physics.ready || this.physics.hasVolume)) this.updateClearance(p);
    }
    this.refreshFit();
    this.dispatchEvent(new CustomEvent("selection-moved", { detail: p }));
    this.dirty = true;
  }

  private updateClearance(p: Placed) {
    const b = this.boxOf(p);
    const dist = this.physics.clearance(b, this.otherBoxes(p), 2.5);
    const ry = b.pose.ry, cos = Math.cos(ry), sin = Math.sin(ry);
    const y = b.pose.y + Math.min(0.3, p.size.y / 2);
    const dirs: [number, number, number][] = [[1, 0, p.size.x / 2], [-1, 0, p.size.x / 2], [0, 1, p.size.z / 2], [0, -1, p.size.z / 2]];
    const seg: THREE.Vector3[] = [];
    this.clearPts = dirs.map(([dx, dz, ext], k) => {
      const t = dist[k];
      if (t === null) return null;
      const w = (l: number) => new THREE.Vector3(b.pose.x + dx * l * cos + dz * l * sin, y, b.pose.z - dx * l * sin + dz * l * cos);
      const a = w(ext), c = w(ext + t);
      seg.push(a, c);
      return { at: a.clone().lerp(c, 0.5), cm: Math.round(t * 100) };
    });
    if (seg.length) {
      this.clearLines.geometry.setFromPoints(seg);
      this.clearLines.computeLineDistances();
      this.clearLines.visible = true;
    }
  }

  /** Keeps a footprint inside the room bounds (+ a margin: bounds are estimates). */
  private clampToRoom(v: { x: number; z: number; ry?: number }, size: THREE.Vector3, marginOverride?: number) {
    if (!this.room) return v;
    const { bounds_min: lo, bounds_max: hi } = this.room.meta.room;
    const s = this.scale, ry = v.ry ?? 0;
    const c = Math.abs(Math.cos(ry)), sn = Math.abs(Math.sin(ry));
    const hx = (size.x * c + size.z * sn) / 2, hz = (size.x * sn + size.z * c) / 2;
    const margin = marginOverride ?? (this.collisions && this.physics.ready ? 0.15 : 0.5);
    v.x = THREE.MathUtils.clamp(v.x, lo[0] * s + hx - margin, Math.max(lo[0] * s + hx - margin, hi[0] * s - hx + margin));
    v.z = THREE.MathUtils.clamp(v.z, lo[2] * s + hz - margin, Math.max(lo[2] * s + hz - margin, hi[2] * s - hz + margin));
    return v;
  }

  // ---------------------------------------------------------------- layout + undo

  layoutItems(): LayoutItem[] {
    return this.placed.map((p) => ({
      uid: p.uid, id: p.product.id, x: +p.root.position.x.toFixed(3), y: +p.root.position.y.toFixed(3),
      z: +p.root.position.z.toFixed(3), ry: +p.root.rotation.y.toFixed(4),
    }));
  }

  saveLayout() {
    if (!this.room) return;
    const items = this.layoutItems();
    const keep = items.filter((it) => !this.products.get(it.uid!)?.custom).map(({ uid: _u, ...rest }) => rest);
    localStorage.setItem(`oda3d.layout:${this.room.id}`, JSON.stringify(keep));
    if (!this.restoring) this.commit(items);
    this.dispatchEvent(new CustomEvent("layout"));
  }

  savedLayout(): LayoutItem[] {
    if (!this.room) return [];
    try {
      return JSON.parse(localStorage.getItem(`oda3d.layout:${this.room.id}`) ?? "[]");
    } catch {
      return [];
    }
  }

  /** Restart the undo history from the current layout (after a room was opened and restored). */
  resetHistory() {
    this.history = [];
    this.histPos = -1;
    this.commit();
  }

  private commit(items = this.layoutItems()) {
    const s = JSON.stringify(items);
    if (this.history[this.histPos] === s) return;
    this.history = this.history.slice(0, this.histPos + 1);
    this.history.push(s);
    if (this.history.length > 100) this.history.shift();
    this.histPos = this.history.length - 1;
    this.dispatchEvent(new CustomEvent("history"));
  }

  canUndo() { return this.histPos > 0; }
  canRedo() { return this.histPos < this.history.length - 1; }
  undo() { return this.canUndo() ? this.restore(--this.histPos) : Promise.resolve(); }
  redo() { return this.canRedo() ? this.restore(++this.histPos) : Promise.resolve(); }

  private async restore(k: number) {
    const items = JSON.parse(this.history[k]) as LayoutItem[];
    this.restoring = true;
    try {
      const want = new Map(items.map((it) => [it.uid!, it]));
      for (const p of [...this.placed]) if (!want.has(p.uid)) this.remove(p, false);
      for (const it of items) {
        const p = this.placed.find((q) => q.uid === it.uid);
        if (p) {
          p.root.position.set(it.x, it.y ?? 0, it.z);
          p.root.rotation.y = it.ry;
        } else {
          const prod = this.products.get(it.uid!);
          if (prod) await this.add(prod, it, { select: false, save: false });
        }
      }
      if (this.selected && !this.placed.includes(this.selected)) this.select(null);
      this.saveLayout();
      this.updateSelection();
    } finally {
      this.restoring = false;
      this.dispatchEvent(new CustomEvent("history"));
    }
  }

  // ---------------------------------------------------------------- measuring / picking

  setMeasuring(on: boolean) {
    this.measuring = on;
    if (on) this.select(null);
    this.measureClear();
  }

  measureClear() {
    this.measurePts = [];
    this.measureLine.visible = false;
    this.measureLabel.hidden = true;
    this.dirty = true;
  }

  measured(): number | null {
    return this.measurePts.length === 2 ? this.measurePts[0].distanceTo(this.measurePts[1]) : null;
  }

  /** First hit on the real surfaces (photo depth in photo mode, room mesh in 3D) or a product. */
  private surfacePick(ray: THREE.Ray, exclude: Placed | null): { point: THREE.Vector3; up: boolean; product: boolean } | null {
    const targets: THREE.Object3D[] = [];
    if (this.mode === "photo") {
      const c = this.ready.get(this.photoIndex);
      if (c) targets.push(c.occluder);
    } else if (this.roomMesh) targets.push(this.roomMesh);
    const roots = this.placed.filter((p) => p !== exclude && p.root.visible).map((p) => p.root);
    this.raycaster.ray.copy(ray);
    const hits = this.raycaster.intersectObjects([...targets, ...roots], true)
      .filter((h) => !(h.object as THREE.Mesh).isMesh || h.object.parent !== null)
      .filter((h) => !isContact(h.object));
    const h = hits[0];
    if (!h) return null;
    const n = h.face ? h.face.normal.clone().transformDirection(h.object.matrixWorld) : new THREE.Vector3(0, 1, 0);
    const product = !targets.includes(h.object);
    return { point: h.point.clone(), up: n.y > 0.75, product };
  }

  private surfaceHit(ray: THREE.Ray): THREE.Vector3 | null {
    return this.surfacePick(ray, null)?.point ?? this.floorHit(ray);
  }

  /** Distance from the camera and height above the floor of the photo pixel under the pointer. */
  probe(e: MouseEvent): { dist: number; height: number; x: number; y: number } | null {
    if (this.mode !== "photo" || !this.room) return null;
    const c = this.ready.get(this.photoIndex);
    if (!c) return null;
    const p = this.room.meta.photos[this.photoIndex];
    const r = this.renderer.domElement.getBoundingClientRect();
    const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
    if (u < 0 || v < 0 || u >= 1 || v >= 1) return null;
    const dx = Math.min(p.depth_width - 1, Math.floor(u * p.depth_width)), dy = Math.min(p.depth_height - 1, Math.floor(v * p.depth_height));
    const z = c.depth[dy * p.depth_width + dx];
    if (!(z > 0)) return null;
    const sx = p.depth_width / p.width, sy = p.depth_height / p.height;
    const cx = p.K[0][2] * sx, cy = p.K[1][2] * sy, fx = p.K[0][0] * sx, fy = p.K[1][1] * sy;
    const pc = new THREE.Vector3(((dx + 0.5 - cx) / fx) * z, ((dy + 0.5 - cy) / fy) * z, z);
    const dist = pc.length() * this.scale;  // distance from camera BEFORE mutating pc to world coords
    const pw = pc.applyMatrix4(M4(p.c2w));
    return { dist, height: pw.y * this.scale, x: e.clientX - r.left + this.renderer.domElement.offsetLeft, y: e.clientY - r.top + this.renderer.domElement.offsetTop };
  }

  /** Photo pixel (full photo resolution) under the pointer in photo mode, or null. */
  photoPixel(e: MouseEvent): { x: number; y: number } | null {
    if (this.mode !== "photo" || !this.room) return null;
    const p = this.room.meta.photos[this.photoIndex];
    const r = this.renderer.domElement.getBoundingClientRect();
    const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
    if (u < 0 || v < 0 || u >= 1 || v >= 1) return null;
    return { x: u * p.width, y: v * p.height };
  }

  /** Where the photo is drawn, in the host's coordinates (for overlays that must sit on it exactly). */
  photoBox(): { left: number; top: number; width: number; height: number } {
    const el = this.renderer.domElement;
    return { left: el.offsetLeft, top: el.offsetTop, width: el.clientWidth, height: el.clientHeight };
  }

  // ---------------------------------------------------------------- input

  private activeCam(): THREE.Camera {
    return this.mode === "photo" ? this.photoCam : this.cam3d;
  }

  private floorHit(ray: THREE.Ray, y = 0): THREE.Vector3 | null {
    return ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -y), new THREE.Vector3());
  }

  private ndc(e: PointerEvent | MouseEvent): THREE.Vector2 {
    const r = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  }

  /**
   * Move a product to where the pointer ray points: small items follow table tops/counters, floor
   * items slide on their base plane. collide = respect wall mode (slide along obstacles).
   */
  private moveWithRay(p: Placed, ray: THREE.Ray, offset: THREE.Vector3, collide: boolean): boolean {
    let y = p.root.position.y;
    let target: THREE.Vector3 | null = null;
    if (p.surface) {
      const s = this.surfacePick(ray, p);
      if (s && s.up) {
        target = s.point;
        y = s.point.y < 0.04 ? 0 : s.point.y;
        if (this.physics.ready && !s.product && y > 0) {
          // the photo depth is a few cm noisy: take the top height from the room model when it agrees
          const sup = this.physics.support({ pose: { x: target.x, y, z: target.z, ry: p.root.rotation.y }, size: p.size }, y + 0.12, this.otherBoxes(p));
          if (Math.abs(sup - y) < 0.12) y = sup;
        }
      }
    }
    if (!target) {
      // Surface items dragged off a table drop cleanly to the floor (y = 0) instead of floating in mid-air
      if (p.surface) y = 0;
      const fh = this.floorHit(ray, y);
      if (!fh || fh.distanceTo(this.activeCam().position) > 15) return false;  // ray ~parallel to the floor
      target = fh.sub(offset);
    }
    const pose = this.clampToRoom({ x: target.x, z: target.z, ry: p.root.rotation.y }, p.size);
    const cur = p.root.position;
    if (collide && this.blocked(p, { x: pose.x, y, z: pose.z }) && !this.blocked(p, {})) {
      // Slide smoothly along walls/obstacles (world axes + angled tangents + partial step)
      const dx = pose.x - cur.x, dz = pose.z - cur.z;
      const candidates: [number, number][] = [
        [pose.x, cur.z],
        [cur.x, pose.z],
      ];
      // Project drag vector onto angled tangent directions (±45° and product local axes)
      const ry = p.root.rotation.y;
      const axes: [number, number][] = [
        [Math.cos(ry), -Math.sin(ry)],
        [Math.sin(ry), Math.cos(ry)],
        [Math.SQRT1_2, Math.SQRT1_2],
        [Math.SQRT1_2, -Math.SQRT1_2],
      ];
      for (const [ax, az] of axes) {
        const proj = dx * ax + dz * az;
        if (Math.abs(proj) > 0.005) candidates.push([cur.x + ax * proj, cur.z + az * proj]);
      }
      // Binary-stepped partial movement along the drag vector to snug right up against any obstacle
      for (const f of [0.6, 0.3]) candidates.push([cur.x + dx * f, cur.z + dz * f]);
      let found = false;
      for (const [cx, cz] of candidates) {
        const clamped = this.clampToRoom({ x: cx, z: cz, ry }, p.size);
        if (!this.blocked(p, { x: clamped.x, y, z: clamped.z })) {
          pose.x = clamped.x;
          pose.z = clamped.z;
          found = true;
          break;
        }
      }
      if (!found) {
        this.flashBlocked();
        return false;
      }
    }
    p.root.position.set(pose.x, y, pose.z);
    p.contact.visible = true;
    this.updateSelection();
    return true;
  }

  /** The product sticks to the pointer until the user clicks to put it down (Esc cancels). */
  carrying: Placed | null = null;

  startCarry(p: Placed) {
    this.carrying = p;
    this.updateSelection();
    this.renderer.domElement.style.cursor = "grabbing";
    this.dispatchEvent(new CustomEvent("carry", { detail: p }));
  }

  /** Put the carried product down here; refused (red flash) if it cuts into something in wall mode. */
  private dropCarry(): boolean {
    const p = this.carrying;
    if (!p) return false;
    if (this.blocked(p, {})) {
      // put it at the nearest free spot close by (same surface) instead of refusing outright
      const r = p.root;
      const q = this.freeSpotNear(p, { x: r.position.x, y: r.position.y, z: r.position.z, ry: r.rotation.y }, 0.4, false, true);
      if (this.blocked(p, q) || (q.x === r.position.x && q.z === r.position.z && q.ry === r.rotation.y)) {
        this.flashBlocked();
        this.dispatchEvent(new CustomEvent("drop-refused", { detail: p }));
        return false;
      }
      r.position.set(q.x, q.y, q.z);
      r.rotation.y = q.ry;
      this.updateSelection();
    }
    this.carrying = null;
    this.renderer.domElement.style.cursor = "";
    this.saveLayout();
    this.dispatchEvent(new CustomEvent("carry", { detail: null }));
    return true;
  }

  cancelCarry() {
    const p = this.carrying;
    if (!p) return;
    this.carrying = null;
    this.renderer.domElement.style.cursor = "";
    this.remove(p, false);
    this.dispatchEvent(new CustomEvent("carry", { detail: null }));
  }

  private bindPointer() {
    const el = this.renderer.domElement;
    let drag: { p: Placed; offset: THREE.Vector3; id: number; moved: boolean } | null = null;
    let turn: { p: Placed; a0: number; ry0: number; id: number; moved: boolean } | null = null;
    // angle of the pointer around the selected product on its floor plane, if it is on the turn ring
    const ringAngle = (e: PointerEvent | MouseEvent, strict: boolean): number | null => {
      const p = this.selected;
      if (!p || !this.rotRing.visible) return null;
      this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
      const h = this.floorHit(this.raycaster.ray, p.root.position.y);
      if (!h) return null;
      const dx = h.x - p.root.position.x, dz = h.z - p.root.position.z;
      const d = Math.hypot(dx, dz);
      if (strict) {
        const band = Math.max(0.07, this.ringR * 0.12);
        const knob = new THREE.Vector3(0, 0, this.ringR).applyAxisAngle(new THREE.Vector3(0, 1, 0), p.root.rotation.y);
        const nearKnob = Math.hypot(dx - knob.x, dz - knob.z) < Math.max(0.12, this.ringR * 0.14);
        if (Math.abs(d - this.ringR) > band && !nearKnob) return null;
      }
      return Math.atan2(dx, dz);
    };
    let down: { x: number; y: number } | null = null;

    el.addEventListener("pointerdown", (e) => {
      if (this.inputLocked) return;
      down = { x: e.clientX, y: e.clientY };
      this.clickStart = { x: e.clientX, y: e.clientY, free: !this.carrying && !this.measuring };
      if (this.carrying) {
        e.preventDefault();
        if (e.pointerType === "mouse") return;  // put down on pointerup (click)
        // touch/pen: no hover, so the carry becomes a drag that starts at the finger
        const p = this.carrying;
        this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
        this.moveWithRay(p, this.raycaster.ray.clone(), new THREE.Vector3(), false);
        drag = { p, offset: new THREE.Vector3(), id: e.pointerId, moved: true };
        this.controls.enabled = false;
        el.setPointerCapture(e.pointerId);
        return;
      }
      if (this.measuring || !this.productsVisible) return;
      const a = ringAngle(e, true);
      if (a !== null && this.selected) {
        turn = { p: this.selected, a0: a, ry0: this.selected.root.rotation.y, id: e.pointerId, moved: false };
        this.clickStart.free = false;
        this.controls.enabled = false;
        el.setPointerCapture(e.pointerId);
        el.style.cursor = "grabbing";
        e.preventDefault();
        return;
      }
      this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
      const roots = this.placed.map((p) => p.root);
      const hit = this.raycaster.intersectObjects(roots, true).find((h) => !isContact(h.object));
      if (hit) {
        let o: THREE.Object3D | null = hit.object;
        while (o && !o.userData.placed) o = o.parent;
        const p = o?.userData.placed as Placed | undefined;
        if (p) {
          this.clickStart.free = false;  // a product was grabbed: not a click on a photo point
          const fh = this.floorHit(this.raycaster.ray, p.root.position.y);
          drag = { p, offset: fh ? fh.sub(p.root.position).setY(0) : new THREE.Vector3(), id: e.pointerId, moved: false };
          this.select(p);
          this.controls.enabled = false;
          el.setPointerCapture(e.pointerId);
          e.preventDefault();
        }
      }
    });

    const up = (e: PointerEvent) => {
      const moved = down ? Math.hypot(e.clientX - down.x, e.clientY - down.y) : 99;
      if (turn) {
        el.releasePointerCapture(turn.id);
        if (turn.moved) this.saveLayout();
        turn = null;
        el.style.cursor = "";
        this.controls.enabled = this.mode === "3d";
        down = null;
        return;
      }
      if (drag) {
        el.releasePointerCapture(drag.id);
        const wasCarry = drag.p === this.carrying, changed = drag.moved;
        drag = null;
        this.controls.enabled = this.mode === "3d";
        if (wasCarry) this.dropCarry();
        else if (changed) this.saveLayout();
      } else if (this.carrying) {
        if (e.pointerType === "mouse" && e.type === "pointerup") this.dropCarry();
      } else if (moved < 6) {
        if (this.measuring) this.measureClick(e);
        else this.select(null);
      }
      down = null;
    };
    el.addEventListener("pointermove", (e) => {
      if (this.inputLocked) return;
      if (this.carrying && !drag) {
        // carried product follows the mouse freely; wall mode is checked when it is put down
        this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
        this.moveWithRay(this.carrying, this.raycaster.ray.clone(), new THREE.Vector3(), false);
        return;
      }
      // a release that never arrived (e.g. outside the window): end the gesture instead of moving on hover
      if ((turn || (drag && drag.p !== this.carrying)) && e.pointerType === "mouse" && e.buttons === 0) return up(e);
      if (turn && e.pointerId === turn.id) {
        const a = ringAngle(e, false);
        if (a === null) return;
        let deg = THREE.MathUtils.radToDeg(turn.ry0 + a - turn.a0);
        const step = e.shiftKey ? 15 : 45;  // magnetic at every 45° (Shift: every 15°)
        const near = Math.round(deg / step) * step;
        if (Math.abs(deg - near) < (e.shiftKey ? 7.5 : 4)) deg = near;
        if (this.setRotation(turn.p, THREE.MathUtils.degToRad(deg), false)) turn.moved = true;
        return;
      }
      if (!drag && e.pointerType === "mouse") el.style.cursor = ringAngle(e, true) !== null ? "grab" : "";
      if (!drag || e.pointerId !== drag.id) return;
      this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
      const carryDrag = drag.p === this.carrying;
      if (this.moveWithRay(drag.p, this.raycaster.ray.clone(), drag.offset, !carryDrag)) drag.moved = true;
    });

    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);

    el.addEventListener("wheel", (e) => {
      if (!this.selected || !e.shiftKey) return;
      e.preventDefault();
      this.rotateSelected(e.deltaY > 0 ? SNAP_DEG : -SNAP_DEG);
    }, { passive: false });
  }

  private measureClick(e: PointerEvent) {
    this.raycaster.setFromCamera(this.ndc(e), this.activeCam());
    const p = this.surfaceHit(this.raycaster.ray.clone());
    if (!p) return;
    if (this.measurePts.length >= 2) this.measurePts = [];
    this.measurePts.push(p);
    if (this.measurePts.length === 2) {
      this.measureLine.geometry.setFromPoints(this.measurePts);
      this.measureLine.visible = true;
      this.measureLabel.hidden = false;
      this.measureLabel.textContent = `${cm(this.measured()!)} cm`;
    } else {
      this.measureLine.visible = false;
      this.measureLabel.hidden = true;
    }
    this.dispatchEvent(new CustomEvent("measure", { detail: this.measured() }));
    this.dirty = true;
  }

  /** 3D overview: clicking a camera marker returns to that photo. */
  /** Photo point (ball) under a plain click in 3D: not after orbiting, dragging or putting a product down. */
  pickMarker(e: MouseEvent): number | null {
    if (this.mode !== "3d" || !this.markersShown) return null;
    const c = this.clickStart;
    if (!c.free || Math.hypot(e.clientX - c.x, e.clientY - c.y) > 6) return null;
    this.raycaster.setFromCamera(this.ndc(e), this.cam3d);
    // only the balls: the frustum lines have a 1 m pick tolerance and would catch clicks everywhere
    const balls: THREE.Object3D[] = [];
    this.markers.traverse((o) => o.userData.ball && balls.push(o));
    const hit = this.raycaster.intersectObjects(balls, false)[0];
    let o: THREE.Object3D | null = hit?.object ?? null;
    while (o && o.userData.photo === undefined) o = o.parent;
    return o ? (o.userData.photo as number) : null;
  }

  // ---------------------------------------------------------------- rendering

  layout() {
    const W = this.host.clientWidth, H = this.host.clientHeight;
    if (!W || !H) return;
    let w = W, h = H;
    const el = this.renderer.domElement;
    if (this.mode === "photo" && this.room) {
      const p = this.room.meta.photos[this.photoIndex];
      const a = p.width / p.height;
      if (W / H > a) w = Math.round(H * a);
      else h = Math.round(W / a);
    } else {
      this.cam3d.aspect = W / H;
      this.cam3d.updateProjectionMatrix();
    }
    this.renderer.setSize(w, h);
    el.style.left = `${(W - w) / 2}px`;
    el.style.top = `${(H - h) / 2}px`;
    this.dirty = true;
  }

  render() {
    this.dirty = false;
    const r = this.renderer;
    const cam = this.activeCam();

    // red "doesn't fit" silhouettes are a warning: drawn on top, never hidden behind the photo's objects
    const reds = this.productsVisible ? this.placed.filter((p) => p.red && p.root.visible) : [];
    reds.forEach((p) => (p.root.visible = false));
    if (this.mode === "photo" && this.bgMat.uniforms.map.value) {
      // Resize offscreen product target to match full drawing buffer
      const dbSize = new THREE.Vector2();
      r.getDrawingBufferSize(dbSize);
      const pw = Math.max(1, dbSize.x), ph = Math.max(1, dbSize.y);
      if (this.prodRT.width !== pw || this.prodRT.height !== ph) {
        this.prodRT.setSize(pw, ph);
      }

      const hasVisibleProducts = this.productsVisible && this.placed.length > 0;
      if (hasVisibleProducts) {
        // Pass 1: Render ONLY placed 3D product meshes into linear HDR prodRT (+ update directional shadow map)
        const prevRoomVis = this.roomGroup.visible;
        const prevFloorVis = this.shadowFloor.visible;
        this.roomGroup.visible = false;
        this.shadowFloor.visible = false;
        const contactVis = this.placed.map((p) => {
          const v = p.contact.visible;
          p.contact.visible = false;
          return v;
        });

        const prevClear = new THREE.Color();
        r.getClearColor(prevClear);
        const prevAlpha = r.getClearAlpha();
        r.setRenderTarget(this.prodRT);
        r.setClearColor(0x000000, 0);
        r.clear(true, true, false);
        r.render(this.scene, cam);
        r.setRenderTarget(null);
        r.setClearColor(prevClear, prevAlpha);

        // Pass 2: Render photo background + NearestFilter depth buffer, then directional & contact shadows onto photo
        r.clear();
        r.render(this.bgScene, this.bgCam);

        this.roomGroup.visible = prevRoomVis;
        this.shadowFloor.visible = prevFloorVis;
        this.placed.forEach((p, idx) => {
          p.contact.visible = contactVis[idx];
          p.model.visible = false;
        });
        const prevAuto = r.shadowMap.autoUpdate;
        r.shadowMap.autoUpdate = false;
        r.render(this.scene, cam);
        r.shadowMap.autoUpdate = prevAuto;
        this.placed.forEach((p) => (p.model.visible = true));

        // Pass 3: Soft RGB-guided bilateral depth-occlusion composite of products over photo + shadows
        r.render(this.compScene, this.bgCam);
      } else {
        r.clear();
        r.render(this.bgScene, this.bgCam);
      }
      // Pass 4: Crisp UI overlays (red silhouettes, selection box, clearance lines, measure line)
      reds.forEach((p) => {
        p.root.visible = true;
        r.render(p.root, cam);
      });
      r.render(this.overlayScene, cam);
    } else {
      r.clear();
      if (this.mode === "3d") {
        cam.updateMatrixWorld();
        cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
        this.updateCeilingClip(cam);
        this.look.update(cam, this.scale, this.controls.target);
      }
      reds.forEach((p) => (p.root.visible = true));
      r.render(this.scene, cam);
      r.render(this.overlayScene, cam);
    }

    const sel = this.productsVisible ? this.selected : null;
    this.placeLabel(this.label, sel ? sel.root.position.clone().setY(sel.root.position.y + sel.size.y + 0.08) : null, cam);
    this.placeLabel(this.measureLabel, this.measurePts.length === 2 ? this.measurePts[0].clone().lerp(this.measurePts[1], 0.5) : null, cam);
    this.clearLabels.forEach((el, k) => {
      const pt = this.clearPts[k] ?? null;
      this.placeLabel(el, pt?.at ?? null, cam);
      if (pt) el.textContent = `${pt.cm} cm`;
    });
  }

  /** Dollhouse view (from outside/above): the ceiling is cut away. Inside the room: keep the ceiling visible. */
  private updateCeilingClip(cam: THREE.Camera) {
    const room = this.room?.meta.room;
    if (!room) return;
    const ceil = room.ceiling_height_m ?? room.bounds_max[1];
    const p = cam.getWorldPosition(new THREE.Vector3()).divideScalar(this.scale);
    const inside = p.y < ceil - 0.05 && p.x > room.bounds_min[0] - 0.1 && p.x < room.bounds_max[0] + 0.1 &&
      p.z > room.bounds_min[2] - 0.1 && p.z < room.bounds_max[2] + 0.1;
    this.ceilingClip.constant = (inside ? ceil + 50 : ceil - 0.25) * this.scale;
  }

  private placeLabel(el: HTMLElement, world: THREE.Vector3 | null, cam: THREE.Camera) {
    if (!world) {
      el.hidden = true;
      return;
    }
    const v = world.clone().project(cam);
    const c = this.renderer.domElement;
    if (v.z > 1 || v.z < -1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    el.style.left = `${c.offsetLeft + ((v.x + 1) / 2) * c.clientWidth}px`;
    el.style.top = `${c.offsetTop + ((1 - v.y) / 2) * c.clientHeight}px`;
  }

  /** High-resolution lossless PNG of the current view (room + placed products), without helper overlays. */
  snapshot(): Promise<Blob | null> {
    const vis = [this.selBox.visible, this.clearLines.visible, this.measureLine.visible];
    this.selBox.visible = this.clearLines.visible = this.measureLine.visible = false;
    this.render();
    const pr = new Promise<Blob | null>((res) => this.renderer.domElement.toBlob(res, "image/png"));
    [this.selBox.visible, this.clearLines.visible, this.measureLine.visible] = vis;
    this.dirty = true;
    return pr;
  }

  requestRender() {
    this.dirty = true;
  }
}

// ------------------------------------------------------------------ helpers

/** crypto.randomUUID only exists on https/localhost; the app is also opened over plain http on the LAN. */
function newId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  const b = new Uint8Array(16);
  if (c?.getRandomValues) c.getRandomValues(b);
  else for (let i = 0; i < 16; i++) b[i] = Math.floor(Math.random() * 256);
  return [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function cm(m: number): string {
  return String(Math.round(m * 100));
}

function snapAngle(rad: number): number {
  const s = THREE.MathUtils.degToRad(SNAP_DEG);
  return Math.round(rad / s) * s;
}

function isContact(o: THREE.Object3D): boolean {
  const m = (o as THREE.Mesh).material as THREE.MeshBasicMaterial | undefined;
  return !!m && (m as THREE.MeshBasicMaterial).map !== undefined && (o as THREE.Mesh).renderOrder === 2;
}

function overlay(host: HTMLElement, cls: string): HTMLDivElement {
  const d = document.createElement("div");
  d.className = cls;
  d.hidden = true;
  host.appendChild(d);
  return d;
}

function depthRange(d: Float32Array): [number, number] {
  const sample: number[] = [];
  const step = Math.max(1, Math.floor(d.length / 20000));
  for (let i = 0; i < d.length; i += step) if (d[i] > 0) sample.push(d[i]);
  if (!sample.length) return [0.5, 6];
  sample.sort((a, b) => a - b);
  const lo = Math.max(0.2, sample[Math.floor(sample.length * 0.02)]);
  return [lo, Math.max(lo * 1.5, sample[Math.floor(sample.length * 0.98)])];
}

function disposeCache(c: PhotoCache) {
  c.texture.dispose();
  c.depthTex.dispose();
  c.occluder.geometry.dispose();
  c.occluder.removeFromParent();
}

/**
 * Full-screen photo that also writes the real scene's depth per pixel (gl_FragDepth from the depth
 * map), so products are hidden exactly where real objects are in front of them. view: 0 photo,
 * 1 colored depth map, 2 photo + depth blend.
 */
function makeBackgroundMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      map: { value: null }, depthTex: { value: null }, view: { value: 0 }, scale: { value: 1 },
      range: { value: new THREE.Vector2(0.5, 6) }, push: { value: DEPTH_PUSH }, near: { value: NEAR }, far: { value: FAR },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D map; uniform sampler2D depthTex;
      uniform float view, scale, push, near, far; uniform vec2 range;
      varying vec2 vUv;
      vec3 turbo(float x) {  // Google's Turbo colormap (polynomial fit), sRGB
        const vec4 kR = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
        const vec4 kG = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
        const vec4 kB = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
        const vec2 kR2 = vec2(-152.94239396, 59.28637943);
        const vec2 kG2 = vec2(4.27729857, 2.82956604);
        const vec2 kB2 = vec2(-89.90310912, 27.34824973);
        x = clamp(x, 0.0, 1.0);
        vec4 v4 = vec4(1.0, x, x * x, x * x * x);
        vec2 v2 = v4.zw * v4.z;
        return vec3(dot(v4, kR) + dot(v2, kR2), dot(v4, kG) + dot(v2, kG2), dot(v4, kB) + dot(v2, kB2));
      }
      void main() {
        vec3 c = texture2D(map, vUv).rgb;  // linear (sRGB texture)
        float d = texture2D(depthTex, vec2(vUv.x, 1.0 - vUv.y)).r;
        bool known = d < 500.0;
        d *= scale;
        if (view > 0.5) {
          // near = red, far = blue (like the preview image)
          // log scale: equal color steps for equal ratios (near detail stays visible)
          float t = (log(d) - log(range.x * scale)) / (log(range.y) - log(range.x));
          vec3 dc = known ? pow(max(turbo(1.0 - t), 0.0), vec3(2.2)) : vec3(0.0);
          c = view > 1.5 ? mix(c, dc, 0.55) : dc;
        }
        gl_FragColor = vec4(c, 1.0);
        #include <colorspace_fragment>
        // Adaptive depth push for shadow-receiver depth testing (products use soft bilateral occlusion in compMat)
        float z = known ? d + max(push, 0.018 * d) : far * 0.999;
        float ndc = (far + near) / (far - near) - 2.0 * far * near / ((far - near) * z);
        gl_FragDepth = clamp(ndc * 0.5 + 0.5, 0.0, 1.0);
      }`,
    depthTest: true,
    depthWrite: true,
    depthFunc: THREE.AlwaysDepth,
    toneMapped: false,
  });
}

/**
 * Full-screen product compositor for Photo Mode:
 * - Reads linear HDR product color + hardware depth from prodRT
 * - Samples photoDepth (NearestFilter) at center + 4 cross neighbors weighted by RGB similarity
 *   in the full-res photo (edge-preserving bilateral feathering over an adaptive 2-4 cm band)
 * - Applies tone mapping + sRGB encoding ONLY to the virtual products, leaving the photo untouched
 */
function makeCompositeMaterial(prodRT: THREE.WebGLRenderTarget): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      prodColor: { value: prodRT.texture },
      prodDepth: { value: prodRT.depthTexture },
      photoMap: { value: null },
      photoDepth: { value: null },
      depthTexel: { value: new THREE.Vector2(1 / 1008, 1 / 756) },
      scale: { value: 1 },
      near: { value: NEAR },
      far: { value: FAR },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D prodColor;
      uniform sampler2D prodDepth;
      uniform sampler2D photoMap;
      uniform sampler2D photoDepth;
      uniform vec2 depthTexel;
      uniform float scale, near, far;
      varying vec2 vUv;

      float linearDepth(float d) {
        return (near * far) / (far - d * (far - near));
      }

      float sampleVis(vec2 uv, float zProd, float tol) {
        float zd = texture2D(photoDepth, vec2(uv.x, 1.0 - uv.y)).r;
        if (zd >= 500.0) return 1.0;  // unknown depth never occludes
        float zPhoto = zd * scale;
        // Soft transition over ~2-4 cm band around real object silhouettes
        return smoothstep(zProd - tol * 1.4, zProd + tol * 0.4, zPhoto);
      }

      void main() {
        vec4 prod = texture2D(prodColor, vUv);
        if (prod.a <= 0.002) discard;

        float dBuf = texture2D(prodDepth, vUv).r;
        float zProd = linearDepth(dBuf);
        float tol = clamp(0.015 * zProd, 0.02, 0.06);

        // 5-tap RGB-guided bilateral occlusion for crisp, anti-aliased foreground edges
        vec3 c0 = texture2D(photoMap, vUv).rgb;
        float v0 = sampleVis(vUv, zProd, tol);
        float wSum = 1.0;
        float visSum = v0;

        vec2 offs[4];
        offs[0] = vec2(depthTexel.x, 0.0);
        offs[1] = vec2(-depthTexel.x, 0.0);
        offs[2] = vec2(0.0, depthTexel.y);
        offs[3] = vec2(0.0, -depthTexel.y);

        for (int i = 0; i < 4; i++) {
          vec2 uv = clamp(vUv + offs[i], vec2(0.001), vec2(0.999));
          vec3 ci = texture2D(photoMap, uv).rgb;
          vec3 dc = ci - c0;
          float w = exp(-dot(dc, dc) / 0.018);
          visSum += sampleVis(uv, zProd, tol) * w;
          wSum += w;
        }

        float occ = visSum / wSum;
        float alpha = prod.a * occ;
        if (alpha <= 0.002) discard;

        // Un-premultiply linear RGB before tone mapping so edges have zero dark halos
        vec3 rgb = prod.rgb / max(prod.a, 1e-4);
        gl_FragColor = vec4(rgb, alpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    toneMapped: true,
  });
}

/** Depth map -> triangle mesh in room coordinates (receives product shadows, used for picking). */
function buildSurface(p: PhotoMeta, depth: Float32Array): THREE.BufferGeometry {
  const dw = p.depth_width, dh = p.depth_height;
  const sx = dw / p.width, sy = dh / p.height;
  const fx = p.K[0][0] * sx, fy = p.K[1][1] * sy, cx = p.K[0][2] * sx, cy = p.K[1][2] * sy;
  const step = Math.max(1, Math.round(Math.max(dw, dh) / 256));
  const gw = Math.floor((dw - 1) / step) + 1, gh = Math.floor((dh - 1) / step) + 1;
  const pos = new Float32Array(gw * gh * 3);
  const zs = new Float32Array(gw * gh);
  const e = M4(p.c2w).elements;
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const u = gx * step, v = gy * step;
      const z = depth[v * dw + u];
      const k = gy * gw + gx;
      zs[k] = z;
      const x = ((u + 0.5 - cx) / fx) * z, y = ((v + 0.5 - cy) / fy) * z;
      pos[k * 3] = e[0] * x + e[4] * y + e[8] * z + e[12];
      pos[k * 3 + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
      pos[k * 3 + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
    }
  }
  const idx: number[] = [];
  // skip triangles across big depth jumps (object silhouettes): they would catch shadows in mid-air
  const ok = (a: number, b: number, c: number) => {
    const za = zs[a], zb = zs[b], zc = zs[c];
    if (!(za > 0 && zb > 0 && zc > 0)) return false;
    const lo = Math.min(za, zb, zc), hi = Math.max(za, zb, zc);
    return hi - lo < 0.06 * lo + 0.02;
  };
  for (let gy = 0; gy < gh - 1; gy++) {
    for (let gx = 0; gx < gw - 1; gx++) {
      const a = gy * gw + gx, b = a + 1, c = a + gw, d = c + 1;
      if (ok(a, c, b)) idx.push(a, c, b);
      if (ok(b, c, d)) idx.push(b, c, d);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  g.computeBoundingSphere();
  // how much each vertex faces up (room +Y); vertices of skipped triangles get 0
  const n = g.getAttribute("normal");
  const up = new Float32Array(n.count);
  for (let i = 0; i < n.count; i++) up[i] = n.getY(i);
  g.setAttribute("up", new THREE.BufferAttribute(up, 1));
  return g;
}

function makeRoomShadowMaterial(ceilingClip: THREE.Plane): THREE.ShadowMaterial {
  const m = new THREE.ShadowMaterial({
    opacity: 0.4,
    depthWrite: false,
    side: THREE.FrontSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    clippingPlanes: [ceilingClip],
  });
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = "varying float vWorldY;\n" + sh.vertexShader.replace(
      "#include <begin_vertex>",
      "#include <begin_vertex>\nvWorldY = (modelMatrix * vec4(transformed, 1.0)).y;",
    );
    sh.fragmentShader = "varying float vWorldY;\n" + sh.fragmentShader.replace(
      "gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );",
      // Skip floor (y < 0.04) since shadowFloor already renders clean floor shadows without double-darkening
      "gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) * smoothstep( 0.04, 0.09, vWorldY ) );",
    );
  };
  m.customProgramCacheKey = () => "room-shadow-v1";
  return m;
}

function makeSurfaceShadowMaterial(): THREE.ShadowMaterial {
  const m = new THREE.ShadowMaterial({
    opacity: 0.4,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = "attribute float up;\nvarying float vUp;\nvarying float vWorldY;\n" + sh.vertexShader.replace(
      "#include <begin_vertex>",
      "#include <begin_vertex>\nvUp = up;\nvWorldY = (modelMatrix * vec4(transformed, 1.0)).y;",
    );
    sh.fragmentShader = "varying float vUp;\nvarying float vWorldY;\n" + sh.fragmentShader.replace(
      "gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );",
      // Skip floor (handled cleanly by shadowFloor without striping); receive shadows on tables/counters AND vertical walls
      "float surfMask = max( smoothstep( 0.55, 0.85, vUp ), ( 1.0 - smoothstep( 0.2, 0.5, abs( vUp ) ) ) * 0.65 ) * smoothstep( 0.05, 0.12, vWorldY );\n" +
      "gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) * surfMask );",
    );
  };
  m.customProgramCacheKey = () => "surface-shadow-v2";
  return m;
}

function makeMarker(p: PhotoMeta, i: number): THREE.Group {
  const g = new THREE.Group();
  const fx = p.K[0][0], fy = p.K[1][1], w = p.width, h = p.height, d = 0.25;
  const cs = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) => new THREE.Vector3(((u - p.K[0][2]) / fx) * d, ((v - p.K[1][2]) / fy) * d, d));
  const o = new THREE.Vector3();
  const segs = [o, cs[0], o, cs[1], o, cs[2], o, cs[3], cs[0], cs[1], cs[1], cs[2], cs[2], cs[3], cs[3], cs[0]];
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segs), new THREE.LineBasicMaterial({ color: 0xffb020 }));
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffb020 }));
  ball.userData.ball = true;
  g.add(lines, ball);
  g.applyMatrix4(M4(p.c2w));
  g.userData.photo = i;
  return g;
}

/** Floor-colored quad over the room bounds, 1 cm below the reconstructed floor. */
function makeFloorFill(g: THREE.BufferGeometry, lo: THREE.Vector3, hi: THREE.Vector3): THREE.Mesh {
  const pos = g.getAttribute("position");
  const col = g.getAttribute("color");
  const c = new THREE.Color(0, 0, 0);
  let n = 0;
  for (let i = 0; i < pos.count; i += 3) {
    if (Math.abs(pos.getY(i)) < 0.04 && col) {
      c.r += col.getX(i); c.g += col.getY(i); c.b += col.getZ(i);
      n++;
    }
  }
  if (n) c.multiplyScalar(1 / n);
  else c.setRGB(0.35, 0.35, 0.35);
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(hi.x - lo.x, hi.z - lo.z).rotateX(-Math.PI / 2),
    // Drawn BEFORE PhotoLayers backdrop (-1000): photo layers cover floor holes first, floorFill only fills remaining void
    new THREE.MeshBasicMaterial({ color: c.multiplyScalar(0.92), depthWrite: false, toneMapped: false }),
  );
  m.renderOrder = -1100;
  m.position.set((lo.x + hi.x) / 2, -0.01, (lo.z + hi.z) / 2);
  return m;
}

/** trimesh stores sRGB bytes in COLOR_0; glTF expects linear values. */
function srgbVertexColors(g: THREE.BufferGeometry) {
  const a = g.getAttribute("color") as THREE.BufferAttribute | undefined;
  if (!a) return;
  const c = new THREE.Color();
  const arr = new Float32Array(a.count * 3);
  for (let i = 0; i < a.count; i++) {
    c.setRGB(a.getX(i), a.getY(i), a.getZ(i), THREE.SRGBColorSpace);
    arr[i * 3] = c.r; arr[i * 3 + 1] = c.g; arr[i * 3 + 2] = c.b;
  }
  g.setAttribute("color", new THREE.BufferAttribute(arr, 3));
}
