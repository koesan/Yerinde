// Studio product shots for the catalog, rendered once in the browser from the product's GLB and cached.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const SIZE = 384;
const KEY = "oda3d.thumb.v2:";
let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene;
let cam: THREE.PerspectiveCamera;
const loader = new GLTFLoader();
let chain: Promise<unknown> = Promise.resolve();  // one at a time: a single small GL context
const memo = new Map<string, Promise<string>>();

function setup() {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(SIZE, SIZE);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  scene = new THREE.Scene();
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.9;
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(-2.5, 5, 4);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.radius = 6;
  key.shadow.bias = -0.0005;
  scene.add(key, key.target, new THREE.HemisphereLight(0xffffff, 0xd8d2c8, 0.5));
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(20, 20).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ opacity: 0.16 }));
  ground.receiveShadow = true;
  ground.name = "ground";
  scene.add(ground);
  cam = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
  (scene.userData as { key: THREE.DirectionalLight }).key = key;
}

async function render(url: string): Promise<string> {
  if (!renderer) setup();
  const gltf = await loader.loadAsync(url);
  const obj = gltf.scene;
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) m.castShadow = true;
  });
  const box = new THREE.Box3().setFromObject(obj);
  const c = box.getCenter(new THREE.Vector3());
  obj.position.sub(new THREE.Vector3(c.x, box.min.y, c.z));
  scene.add(obj);
  const size = box.getSize(new THREE.Vector3());
  const r = Math.max(size.x, size.y, size.z) || 1;
  // 3/4 view from slightly above, like a shop photo
  const dir = new THREE.Vector3(0.62, 0.42, 1).normalize();
  const target = new THREE.Vector3(0, size.y * 0.45, 0);
  const sphere = 0.5 * Math.hypot(size.x, size.y, size.z);
  const dist = (sphere / Math.sin(THREE.MathUtils.degToRad(cam.fov / 2))) * 1.02;
  cam.position.copy(target).addScaledVector(dir, dist);
  cam.near = dist / 50;
  cam.far = dist * 5;
  cam.updateProjectionMatrix();
  cam.lookAt(target);
  const key = (scene.userData as { key: THREE.DirectionalLight }).key;
  const sc = key.shadow.camera as THREE.OrthographicCamera;
  sc.left = sc.bottom = -r * 1.5;
  sc.right = sc.top = r * 1.5;
  sc.near = 0.1;
  sc.far = 30;
  key.position.set(-2.5 * r, 5 * r, 4 * r);
  sc.updateProjectionMatrix();
  renderer!.setClearColor(0x000000, 0);
  renderer!.render(scene, cam);
  const data = renderer!.domElement.toDataURL("image/webp", 0.86);
  scene.remove(obj);
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    m.geometry.dispose();
    for (const mat of ([] as THREE.Material[]).concat(m.material)) {
      for (const v of Object.values(mat)) if (v instanceof THREE.Texture) v.dispose();
      mat.dispose();
    }
  });
  return data;
}

/** Data URL of a studio shot of the model (cached in localStorage by model URL). */
export function productShot(modelUrl: string): Promise<string> {
  const hit = memo.get(modelUrl);
  if (hit) return hit;
  const k = KEY + modelUrl;
  const stored = localStorage.getItem(k);
  if (stored) {
    const p = Promise.resolve(stored);
    memo.set(modelUrl, p);
    return p;
  }
  const p = (chain = chain.catch(() => {}).then(() => render(modelUrl))) as Promise<string>;
  p.then((d) => {
    try {
      localStorage.setItem(k, d);
    } catch { /* storage full: still shown this session */ }
  }).catch(() => memo.delete(modelUrl));
  memo.set(modelUrl, p);
  return p;
}
