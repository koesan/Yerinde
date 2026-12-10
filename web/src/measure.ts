// Measuring tool: click two points on the collider surface -> distance. Used for calibration too.
import * as THREE from "three";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import type { RoomViewer } from "./viewer";

export class MeasureTool {
  active = false;
  onChange?: (distance: number | null) => void;
  private points: THREE.Vector3[] = [];
  private group = new THREE.Group();
  private labelRenderer = new CSS2DRenderer();
  private down = new THREE.Vector2();

  constructor(private viewer: RoomViewer, container: HTMLElement) {
    viewer.scene.add(this.group);
    this.labelRenderer.domElement.className = "label-layer";
    container.appendChild(this.labelRenderer.domElement);
    new ResizeObserver(() =>
      this.labelRenderer.setSize(container.clientWidth, container.clientHeight),
    ).observe(container);

    const el = viewer.renderer.domElement;
    el.addEventListener("pointerdown", (e) => this.down.set(e.clientX, e.clientY));
    el.addEventListener("pointerup", (e) => {
      if (!this.active || viewer.mode !== "orbit") return;
      if (this.down.distanceTo(new THREE.Vector2(e.clientX, e.clientY)) > 5) return; // it was a drag
      const hit = viewer.pick(e.clientX, e.clientY);
      if (hit) this.addPoint(hit.point);
    });

    const loop = () => {
      this.labelRenderer.render(viewer.scene, viewer.camera);
      requestAnimationFrame(loop);
    };
    loop();
  }

  setActive(v: boolean): void {
    this.active = v;
    this.viewer.renderer.domElement.style.cursor = v ? "crosshair" : "";
    if (!v) this.clear();
  }

  get distance(): number | null {
    return this.points.length === 2 ? this.points[0].distanceTo(this.points[1]) : null;
  }

  clear(): void {
    for (const c of [...this.group.children]) {
      c.removeFromParent();
      if (c instanceof CSS2DObject) c.element.remove();
      const m = c as THREE.Mesh | THREE.Line;
      if (m.geometry) m.geometry.dispose();
      const mat = m.material;
      if (mat) {
        for (const mt of Array.isArray(mat) ? mat : [mat]) mt.dispose();
      }
    }
    this.points = [];
    this.onChange?.(null);
  }

  private addPoint(p: THREE.Vector3): void {
    if (this.points.length === 2) this.clear();
    this.points.push(p.clone());
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xffd166, depthTest: false }),
    );
    dot.renderOrder = 10;
    dot.position.copy(p);
    this.group.add(dot);
    if (this.points.length === 2) {
      const [a, b] = this.points;
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([a, b]),
        new THREE.LineBasicMaterial({ color: 0xffd166, depthTest: false }),
      );
      line.renderOrder = 10;
      this.group.add(line);
      const div = document.createElement("div");
      div.className = "measure-label";
      div.textContent = formatLength(a.distanceTo(b));
      const label = new CSS2DObject(div);
      label.position.copy(a).add(b).multiplyScalar(0.5);
      this.group.add(label);
    }
    this.onChange?.(this.distance);
  }
}

export function formatLength(m: number): string {
  return m < 1 ? `${(m * 100).toFixed(1)} cm` : `${m.toFixed(2)} m`;
}
