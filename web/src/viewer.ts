// 3D room viewer: Spark (Gaussian splat) + invisible collider mesh + orbit/walk controls.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PointerLockControls } from "three/addons/controls/PointerLockControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  SparkRenderer,
  SplatEdit,
  SplatEditRgbaBlendMode,
  SplatEditSdf,
  SplatEditSdfType,
  SplatFileType,
  SplatMesh,
} from "@sparkjsdev/spark";
import type { RoomSource, SceneMeta } from "./room";

export type ViewName = "overview" | "inside" | "top" | "start";
export type Mode = "orbit" | "walk";

const EYE_HEIGHT = 1.6;

function fileTypeOf(name: string): SplatFileType | undefined {
  const n = name.toLowerCase();
  if (n.endsWith(".spz")) return SplatFileType.SPZ;
  if (n.endsWith(".ply")) return SplatFileType.PLY;
  if (n.endsWith(".sog")) return SplatFileType.PCSOGSZIP;
  return undefined;
}

export class RoomViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly orbit: OrbitControls;
  readonly walk: PointerLockControls;
  readonly room = new THREE.Group(); // room coordinates (Y up, meters); calibration = this group's scale
  mode: Mode = "orbit";
  meta: SceneMeta | null = null;
  onModeChange?: (m: Mode) => void;
  onProgress?: (fraction: number | null, label: string) => void;

  private spark: SparkRenderer;
  private splat: SplatMesh | null = null;
  private collider: THREE.Object3D | null = null;
  private colliderWire: THREE.Object3D | null = null;
  private grid: THREE.GridHelper;
  private boundsBox: THREE.Box3Helper | null = null;
  private ceilingEdit: SplatEdit | null = null;
  private keys = new Set<string>();
  private clock = new THREE.Clock();
  private calibration = 1;
  readonly raycaster = new THREE.Raycaster();

  constructor(private container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x15171a);
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(65, 1, 0.02, 200);
    this.camera.position.set(4, 3, 4);

    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);
    this.scene.add(this.room);

    this.grid = new THREE.GridHelper(20, 20, 0x3a7bd5, 0x2a2d33);
    (this.grid.material as THREE.Material).transparent = true;
    (this.grid.material as THREE.Material).opacity = 0.35;
    this.grid.visible = false;
    this.room.add(this.grid);

    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = 0.08;
    this.orbit.target.set(0, 1, 0);

    this.walk = new PointerLockControls(this.camera, this.renderer.domElement);
    this.walk.addEventListener("unlock", () => this.setMode("orbit"));

    window.addEventListener("keydown", (e) => this.keys.add(e.code));
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  // ------------------------------------------------------------------ load
  async load(src: RoomSource, calibration: number): Promise<void> {
    this.clear();
    this.meta = src.meta;
    this.onProgress?.(0, "Loading splat…");

    const opts: ConstructorParameters<typeof SplatMesh>[0] = {
      fileType: fileTypeOf(src.splat.fileName),
      fileName: src.splat.fileName,
      onProgress: (e: ProgressEvent) => {
        if (e.lengthComputable) this.onProgress?.(e.loaded / e.total, "Loading splat…");
      },
    };
    if (src.splat.bytes) opts.fileBytes = src.splat.bytes;
    else opts.url = src.splat.url;
    const splat = new SplatMesh(opts);
    // COLMAP -> room matrix (row-major in scene.json; Matrix4.set takes row-major)
    const m = new THREE.Matrix4().set(...(src.meta.splat.matrix_rowmajor.flat() as Parameters<THREE.Matrix4["set"]>));
    m.decompose(splat.position, splat.quaternion, splat.scale);
    this.room.add(splat);
    this.splat = splat;

    this.onProgress?.(null, "Loading collider…");
    if (src.collider.url || src.collider.bytes) {
      try {
        const loader = new GLTFLoader();
        const gltf = src.collider.bytes
          ? await loader.parseAsync(src.collider.bytes.slice().buffer, "")
          : await loader.loadAsync(src.collider.url!);
        const collider = gltf.scene;
        // the collider is never drawn; it is only for mouse/measuring rays (it would hide splats)
        collider.visible = false;
        const wire = this.makeWire(collider); // before adding to the room: relative matrices
        this.room.add(collider);
        wire.visible = false;
        this.room.add(wire);
        this.collider = collider;
        this.colliderWire = wire;
      } catch (err) {
        console.warn("collider could not be loaded", err);
      }
    }

    await splat.initialized;
    this.setupCeilingCut();
    this.setupBounds();
    this.setCalibration(calibration);
    this.onProgress?.(null, "");
    this.setView("overview");
  }

  clear(): void {
    const disposeTree = (root: THREE.Object3D) => {
      root.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry) m.geometry.dispose();
        const mats = m.material;
        if (mats) {
          for (const mat of Array.isArray(mats) ? mats : [mats]) mat.dispose();
        }
      });
    };
    for (const o of [this.splat, this.collider, this.colliderWire, this.boundsBox, this.ceilingEdit]) {
      if (!o) continue;
      o.removeFromParent();
      if (o === this.collider || o === this.colliderWire) disposeTree(o);
      (o as unknown as { dispose?: () => void }).dispose?.();
    }
    this.splat = this.collider = this.colliderWire = null;
    this.boundsBox = null;
    this.ceilingEdit = null;
    this.meta = null;
  }

  private makeWire(src: THREE.Object3D): THREE.Object3D {
    src.updateMatrixWorld(true);
    const g = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color: 0x4fd1c5, wireframe: true, transparent: true, opacity: 0.25, depthWrite: false });
    src.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        const w = new THREE.Mesh((o as THREE.Mesh).geometry, mat);
        w.matrix.copy(o.matrixWorld);
        w.matrixAutoUpdate = false;
        g.add(w);
      }
    });
    return g;
  }

  private setupBounds(): void {
    const r = this.meta!.room;
    const box = new THREE.Box3(new THREE.Vector3(...r.bounds_min), new THREE.Vector3(...r.bounds_max));
    this.boundsBox = new THREE.Box3Helper(box, new THREE.Color(0xf6ad55));
    this.boundsBox.visible = false;
    this.room.add(this.boundsBox);
  }

  private setupCeilingCut(): void {
    // Splats above the ceiling height are hidden (dollhouse view). Box SDF: scale = half-extents.
    const r = this.meta!.room;
    const top = r.ceiling_height_m ?? r.bounds_max[1];
    const edit = new SplatEdit({ rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY, softEdge: 0.03 });
    const sdf = new SplatEditSdf({ type: SplatEditSdfType.BOX, opacity: 0 });
    const half = new THREE.Vector3(
      (r.bounds_max[0] - r.bounds_min[0]) / 2 + 3,
      10,
      (r.bounds_max[2] - r.bounds_min[2]) / 2 + 3,
    );
    sdf.scale.copy(half);
    sdf.position.set((r.bounds_max[0] + r.bounds_min[0]) / 2, top - 0.2 + 10, (r.bounds_max[2] + r.bounds_min[2]) / 2);
    edit.add(sdf);
    this.room.add(edit);
    this.ceilingEdit = edit;
    this.setCeilingHidden(true);
  }

  // ------------------------------------------------------------------ settings
  get ceilingHidden(): boolean {
    return !!this.ceilingEdit?.visible;
  }

  setCeilingHidden(hidden: boolean): void {
    // Spark only applies visible edits (traverseVisible)
    if (this.ceilingEdit) this.ceilingEdit.visible = hidden;
  }

  /** k: real/estimated ratio. The whole room (splat + collider) is scaled together. */
  setCalibration(k: number): void {
    this.calibration = k;
    this.room.scale.setScalar(k);
    this.room.updateMatrixWorld(true);
  }

  get calibrationFactor(): number {
    return this.calibration;
  }

  setGrid(v: boolean): void { this.grid.visible = v; }
  setWire(v: boolean): void { if (this.colliderWire) this.colliderWire.visible = v; }
  setBounds(v: boolean): void { if (this.boundsBox) this.boundsBox.visible = v; }
  setQuality(high: boolean): void {
    this.renderer.setPixelRatio(high ? Math.min(window.devicePixelRatio, 2) : 1);
    this.resize();
  }

  /** room size (meters, with calibration applied) */
  roomSize(): THREE.Vector3 {
    const r = this.meta!.room;
    return new THREE.Vector3(...r.bounds_max).sub(new THREE.Vector3(...r.bounds_min)).multiplyScalar(this.calibration);
  }

  private roomBoundsWorld(): THREE.Box3 {
    const r = this.meta!.room;
    return new THREE.Box3(
      new THREE.Vector3(...r.bounds_min).multiplyScalar(this.calibration),
      new THREE.Vector3(...r.bounds_max).multiplyScalar(this.calibration),
    );
  }

  // ------------------------------------------------------------------ views
  setView(v: ViewName): void {
    if (!this.meta) return;
    if (this.mode === "walk") this.setMode("orbit");
    const b = this.roomBoundsWorld();
    const size = b.getSize(new THREE.Vector3());
    const center = b.getCenter(new THREE.Vector3());
    const span = Math.max(size.x, size.z);
    if (v === "overview") {
      this.setCeilingHidden(true);
      this.camera.position.set(center.x + span * 0.75, size.y + span * 0.9, center.z + span * 0.85);
      this.orbit.target.set(center.x, 0.6, center.z);
    } else if (v === "top") {
      this.setCeilingHidden(true);
      this.camera.position.set(center.x, size.y + span * 1.6, center.z + 0.001);
      this.orbit.target.set(center.x, 0, center.z);
    } else if (v === "inside") {
      this.camera.position.set(center.x, EYE_HEIGHT, center.z);
      this.orbit.target.set(center.x, EYE_HEIGHT, center.z - 0.5);
    } else if (v === "start") {
      const c = this.meta.camera_path[0];
      if (c) {
        this.camera.position.fromArray(c.p).multiplyScalar(this.calibration);
        this.camera.quaternion.fromArray(c.q);
        const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
        this.orbit.target.copy(this.camera.position).addScaledVector(fwd, 0.6);
      }
    }
    this.camera.lookAt(this.orbit.target);
    this.orbit.update();
  }

  setMode(m: Mode): void {
    if (m === this.mode) return;
    this.mode = m;
    if (m === "walk") {
      this.orbit.enabled = false;
      this.camera.position.y = EYE_HEIGHT;
      this.walk.lock();
    } else {
      if (this.walk.isLocked) this.walk.unlock();
      this.orbit.enabled = true;
      const fwd = new THREE.Vector3();
      this.camera.getWorldDirection(fwd);
      this.orbit.target.copy(this.camera.position).addScaledVector(fwd, 1);
    }
    this.onModeChange?.(m);
  }

  // ------------------------------------------------------------------ interaction
  /** Click position on the collider (world). */
  pick(clientX: number, clientY: number): THREE.Intersection | null {
    if (!this.collider) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObject(this.collider, true);
    return hits[0] ?? null;
  }

  private resize(): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private frame(): void {
    const dt = Math.min(this.clock.getDelta(), 0.1);
    if (this.mode === "walk" && this.walk.isLocked) {
      const speed = (this.keys.has("ShiftLeft") ? 3.0 : 1.4) * dt;
      if (this.keys.has("KeyW") || this.keys.has("ArrowUp")) this.walk.moveForward(speed);
      if (this.keys.has("KeyS") || this.keys.has("ArrowDown")) this.walk.moveForward(-speed);
      if (this.keys.has("KeyD") || this.keys.has("ArrowRight")) this.walk.moveRight(speed);
      if (this.keys.has("KeyA") || this.keys.has("ArrowLeft")) this.walk.moveRight(-speed);
      if (this.meta) {
        const b = this.roomBoundsWorld().expandByScalar(-0.15);
        this.camera.position.x = THREE.MathUtils.clamp(this.camera.position.x, b.min.x, b.max.x);
        this.camera.position.z = THREE.MathUtils.clamp(this.camera.position.z, b.min.z, b.max.z);
      }
      this.camera.position.y = EYE_HEIGHT;
    } else {
      this.orbit.update();
    }
    this.renderer.render(this.scene, this.camera);
  }
}
