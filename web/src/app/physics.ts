// Room "physics" without a physics engine: an occupancy grid built from the reconstructed room mesh
// (walls, cabinets, real furniture) plus oriented boxes for placed products.
//
// - collides(): would a product at this pose cut into a wall/real object/another product?
// - support():  height of the surface under a footprint (floor, table top, counter, another product)
// - clearance(): free distance from each side of a product to the nearest obstacle
//
// The grid lives in room coordinates (meters before calibration); callers pass world coordinates
// and the calibration factor.
import * as THREE from "three";

export interface Pose { x: number; y: number; z: number; ry: number }
export interface Box { pose: Pose; size: THREE.Vector3 }  // size: x = width, y = height, z = depth

const CELL = 0.05;     // m, horizontal grid resolution
const SLICE = 0.05;    // m, vertical resolution of the occupancy
const MIN_HITS = 2;    // vertices per (cell, slice) to count as solid (ignores floaters)
const TOP_SKIP = 0.03; // m below the product top that is ignored (estimates are a few cm off)
const FLOOR_SKIP = 0.1;  // m above the product base that is ignored (floor noise, rugs, skirting)
const TOUCH = 0.01;    // m: footprints are shrunk by this, so touching a wall is allowed
const BASE_SKIP = 0.05;  // m above the base ignored by the solid-space test (the surface it stands on)

export class RoomPhysics {
  private nx = 0; private nz = 0; private ny = 0;
  private x0 = 0; private z0 = 0;
  private occ = new Uint8Array(0);
  private tops = new Map<number, number[]>();  // cell -> heights of up-facing surface samples
  scale = 1;
  ready = false;
  // solid-space voxels from the server (walls, cabinet and furniture interiors); preferred when present
  private vol: { data: Uint8Array; origin: number[]; dims: number[]; voxel: number } | null = null;

  setVolume(data: Uint8Array | null, origin: number[] = [0, 0, 0], dims: number[] = [0, 0, 0], voxel = 0.05) {
    this.vol = data ? { data, origin, dims, voxel } : null;
  }

  get hasVolume() { return !!this.vol; }

  /** Any solid voxel in the column at world (x, z) between heights y0..y1 (world)? */
  private volumeAt(x: number, z: number, y0: number, y1: number): boolean {
    const v = this.vol!;
    const s = this.scale, [nx, ny, nz] = v.dims;
    const ix = Math.floor((x / s - v.origin[0]) / v.voxel), iz = Math.floor((z / s - v.origin[2]) / v.voxel);
    // Out of the room's occupancy bounds = solid wall (products cannot escape outside the room)
    if (ix < 0 || iz < 0 || ix >= nx || iz >= nz) return true;
    const a = Math.max(0, Math.floor((y0 / s - v.origin[1]) / v.voxel));
    const b = Math.min(ny - 1, Math.floor((y1 / s - v.origin[1]) / v.voxel));
    const base = ix * ny * nz + iz;
    for (let k = a; k <= b; k++) if (v.data[base + k * nz]) return true;
    return false;
  }

  /** geometry: room mesh in room coordinates. */
  build(g: THREE.BufferGeometry, lo: THREE.Vector3, hi: THREE.Vector3) {
    const pad = 0.4;
    this.x0 = lo.x - pad; this.z0 = lo.z - pad;
    this.nx = Math.ceil((hi.x - lo.x + 2 * pad) / CELL);
    this.nz = Math.ceil((hi.z - lo.z + 2 * pad) / CELL);
    this.ny = Math.ceil((hi.y + 0.3) / SLICE);
    this.occ = new Uint8Array(this.nx * this.nz * this.ny);
    this.tops.clear();
    const pos = g.getAttribute("position");
    for (let i = 0; i < pos.count; i++) {
      const c = this.cell(pos.getX(i), pos.getZ(i));
      const s = Math.floor(pos.getY(i) / SLICE);
      if (c < 0 || s < 0 || s >= this.ny) continue;
      const k = c * this.ny + s;
      if (this.occ[k] < 255) this.occ[k]++;
    }
    // up-facing triangles -> support heights
    const idx = g.getIndex();
    const tri = idx ? idx.count / 3 : pos.count / 3;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c3 = new THREE.Vector3(), n = new THREE.Vector3();
    for (let t = 0; t < tri; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3, i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1, i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c3.fromBufferAttribute(pos, i2);
      n.subVectors(b, a).cross(c3.clone().sub(a));
      const len = n.length();
      if (len < 1e-9 || n.y / len < 0.85) continue;
      const cx = (a.x + b.x + c3.x) / 3, cy = (a.y + b.y + c3.y) / 3, cz = (a.z + b.z + c3.z) / 3;
      const cell = this.cell(cx, cz);
      if (cell < 0) continue;
      let list = this.tops.get(cell);
      if (!list) this.tops.set(cell, (list = []));
      list.push(cy);
    }
    this.ready = true;
  }

  private cell(x: number, z: number): number {
    const ix = Math.floor((x - this.x0) / CELL), iz = Math.floor((z - this.z0) / CELL);
    if (ix < 0 || iz < 0 || ix >= this.nx || iz >= this.nz) return -1;
    return iz * this.nx + ix;
  }

  /** Is the room solid at world point (x, z) anywhere between heights y0..y1 (world)? */
  private solidAt(x: number, z: number, y0: number, y1: number): boolean {
    if (this.vol) return this.volumeAt(x, z, y0, y1);
    const s = this.scale;
    const c = this.cell(x / s, z / s);
    if (c < 0) return false;
    const a = Math.max(0, Math.floor(y0 / s / SLICE)), b = Math.min(this.ny - 1, Math.floor(y1 / s / SLICE));
    for (let k = a; k <= b; k++) if (this.occ[c * this.ny + k] >= MIN_HITS) return true;
    return false;
  }

  /** Sample points covering a footprint (world), shrunk by `inset`. */
  private footprint(b: Box, inset: number, step = CELL * 0.8): THREE.Vector2[] {
    const hx = Math.max(0.005, b.size.x / 2 - inset), hz = Math.max(0.005, b.size.z / 2 - inset);
    const cos = Math.cos(b.pose.ry), sin = Math.sin(b.pose.ry);
    const nx = Math.max(2, Math.ceil((2 * hx) / step) + 1), nz = Math.max(2, Math.ceil((2 * hz) / step) + 1);
    const pts: THREE.Vector2[] = [];
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < nz; j++) {
        const lx = -hx + (2 * hx * i) / (nx - 1), lz = -hz + (2 * hz * j) / (nz - 1);
        // three.js rotation.y: x' = x cos + z sin, z' = -x sin + z cos
        pts.push(new THREE.Vector2(b.pose.x + lx * cos + lz * sin, b.pose.z - lx * sin + lz * cos));
      }
    }
    return pts;
  }

  /** Does the box cut into the room (walls, cabinets, real furniture) or one of `others`? */
  collides(b: Box, others: Box[]): boolean {
    if (this.vol) {
      // the whole product volume (bounding box) must be in free space: no part may enter anything
      const y0 = b.pose.y + BASE_SKIP, y1 = b.pose.y + Math.max(BASE_SKIP + 0.05, b.size.y - TOP_SKIP);
      for (const p of this.footprint(b, TOUCH, this.vol.voxel * this.scale * 0.5)) {
        if (this.volumeAt(p.x, p.y, y0, y1)) return true;
      }
    } else {
      const y0 = b.pose.y + FLOOR_SKIP, y1 = b.pose.y + b.size.y - TOP_SKIP;
      if (this.ready && y1 > y0) {
        for (const p of this.footprint(b, TOUCH)) if (this.solidAt(p.x, p.y, y0, y1)) return true;
      }
    }
    return others.some((o) => boxesOverlap(b, o));
  }

  /**
   * Height of the highest surface under the footprint that is not above `fromY` (world):
   * floor, a real table top / counter (from the room mesh), or the top of another product.
   */
  support(b: Box, fromY: number, others: Box[]): number {
    const s = this.scale;
    let best = 0;
    if (this.ready) {
      const cand: number[] = [];
      const seen = new Set<number>();
      for (const p of this.footprint(b, 0.03, CELL)) {
        const c = this.cell(p.x / s, p.y / s);
        if (c < 0 || seen.has(c)) continue;
        seen.add(c);
        for (const h of this.tops.get(c) ?? []) if (h * s <= fromY + 0.005) cand.push(h * s);
      }
      // highest height carried by enough samples (a few noisy triangles are not a table)
      cand.sort((p, q) => q - p);
      const need = Math.max(4, Math.min(12, Math.round(seen.size * 0.15)));
      for (let i = 0; i < cand.length; i++) {
        let j = i;
        while (j < cand.length && cand[i] - cand[j] < 0.03) j++;
        if (j - i >= need) {
          best = cand[Math.floor((i + j) / 2)];
          break;
        }
      }
    }
    for (const o of others) {
      const top = o.pose.y + o.size.y;
      if (top <= fromY + 0.005 && top > best && footprintsOverlap(b, o, 0.02)) best = top;
    }
    return best < 0.04 ? 0 : best;  // floor noise -> exactly on the floor
  }

  /**
   * Free distance (world m) from the 4 sides of the box to the nearest obstacle, up to `max`.
   * Order: +x (right), -x (left), +z (front), -z (back), in the product's own frame.
   */
  clearance(b: Box, others: Box[], max = 3): (number | null)[] {
    const cos = Math.cos(b.pose.ry), sin = Math.sin(b.pose.ry);
    const toWorld = (lx: number, lz: number) => new THREE.Vector2(b.pose.x + lx * cos + lz * sin, b.pose.z - lx * sin + lz * cos);
    const skip = this.vol ? BASE_SKIP : FLOOR_SKIP;
    const y0 = b.pose.y + skip, y1 = b.pose.y + Math.max(b.size.y, skip + 0.05);
    const sides: [number, number, number, number][] = [  // dir x, dir z (local), half extent, half width
      [1, 0, b.size.x / 2, b.size.z / 2], [-1, 0, b.size.x / 2, b.size.z / 2],
      [0, 1, b.size.z / 2, b.size.x / 2], [0, -1, b.size.z / 2, b.size.x / 2],
    ];
    const probe = new THREE.Vector3(0.02, b.size.y, 0.02);
    return sides.map(([dx, dz, ext, half]) => {
      const w = Math.max(0, half - 0.04);
      for (let t = 0.01; t <= max; t += 0.02) {
        for (let k = -2; k <= 2; k++) {
          const off = (w * k) / 2;
          const lx = dx * (ext + t) + (dz !== 0 ? off : 0);
          const lz = dz * (ext + t) + (dx !== 0 ? off : 0);
          const p = toWorld(lx, lz);
          if ((this.ready || this.vol) && this.solidAt(p.x, p.y, y0, y1)) return t;
          const pb: Box = { pose: { x: p.x, y: b.pose.y, z: p.y, ry: 0 }, size: probe };
          if (others.some((o) => boxesOverlap(pb, o))) return t;
        }
      }
      return null;
    });
  }
}

// ------------------------------------------------------------------ oriented boxes

function corners(b: Box, grow = 0): THREE.Vector2[] {
  const hx = b.size.x / 2 + grow, hz = b.size.z / 2 + grow;
  const cos = Math.cos(b.pose.ry), sin = Math.sin(b.pose.ry);
  return [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]].map(([lx, lz]) =>
    new THREE.Vector2(b.pose.x + lx * cos + lz * sin, b.pose.z - lx * sin + lz * cos));
}

/** 2D separating-axis test of two rotated rectangles (grow < 0 shrinks them). */
export function footprintsOverlap(a: Box, b: Box, grow = -TOUCH): boolean {
  const ca = corners(a, grow), cb = corners(b, grow);
  for (const poly of [ca, cb]) {
    for (let i = 0; i < 2; i++) {
      const e = poly[i + 1].clone().sub(poly[i]);
      const axis = new THREE.Vector2(-e.y, e.x).normalize();
      const pa = ca.map((p) => p.dot(axis)), pb = cb.map((p) => p.dot(axis));
      if (Math.max(...pa) <= Math.min(...pb) || Math.max(...pb) <= Math.min(...pa)) return false;
    }
  }
  return true;
}

export function boxesOverlap(a: Box, b: Box): boolean {
  const vy = Math.min(a.pose.y + a.size.y, b.pose.y + b.size.y) - Math.max(a.pose.y, b.pose.y);
  if (vy <= 0.01) return false;  // stacked (one on top of the other) is fine
  return footprintsOverlap(a, b);
}
