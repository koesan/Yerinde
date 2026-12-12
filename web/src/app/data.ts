// Photo-room and product data: types + loading (server folder or a zip from Colab).
import { unzipSync } from "fflate";

export interface PhotoMeta {
  file: string;
  depth: string;
  width: number;
  height: number;
  depth_width: number;
  depth_height: number;
  depth_format: "uint16le";
  depth_unit: number;
  K: number[][];          // 3x3, pixels of the stored photo
  c2w: number[][];        // 4x4 OpenCV camera -> room (meters, +Y up, floor y=0)
  depth_range: [number, number];
}

export interface RoomMeta {
  format: "oda3d-photoroom";
  version: number;
  name: string;
  created: string;
  photos: PhotoMeta[];
  mesh: { file: string; triangles: number };
  room: {
    size_m: number[];
    bounds_min: number[];
    bounds_max: number[];
    ceiling_height_m: number | null;
    floor_found: boolean;
    walls_found: number;
  };
  quality: { metric_scale_spread: number | null; photos: number; warnings: string[] };
  build_3d?: boolean;
  surface?: { file: string; triangles?: number };
  occupancy?: { file: string; voxel: number; origin: number[]; dims: number[]; order: "xyz"; floor_seen?: string };
  edits?: { id: string; view: number; size_cm: number[] | null; created: number }[];
  texture?: { file: string; pages: number; page_size: number; texels_per_m: number; seen_fraction: number; photo_gains?: number[][]; version?: number };
  splat?: { file: string; count: number; model: string };
  completion?: {
    file: string; model: string; seconds: number; walls?: Record<string, number>;
    planes: { name: string; seen: number; filled: number; skipped?: boolean }[];
    objects?: { faces: number; area_m2?: number; seen_fraction?: number };
  };
  timings_s: Record<string, number>;
}

/** True if the room has 3D reconstruction assets (not photo-only mode). */
export function has3dRoom(meta: RoomMeta | null | undefined): boolean {
  if (!meta) return false;
  if (meta.build_3d === false) return false;
  return !!(meta.surface || meta.texture || meta.splat || meta.completion);
}

/** A loaded room: metadata + a resolver from relative file names to URLs. */
export interface Room {
  id: string;            // stable key for saved layouts / calibration
  meta: RoomMeta;
  url: (rel: string) => string;
  dispose?: () => void;
}

export interface Product {
  id: string;
  name: string;
  category: string;
  price_try?: number;
  model: string;         // URL (absolute or relative to /products/)
  size_m: number[];      // [width, height, depth]
  source?: string;
  placement?: "floor" | "surface";  // surface = small item for tables/counters
  custom?: boolean;
  // products made from a shop link (server: data/products/<id>)
  thumb?: string;
  stage?: "proxy" | "3d" | "retailer";
  model_status?: "queued" | "running" | "done" | "quota" | "failed";
  model_note?: string;
  source_url?: string;
  site?: string;
  subcategory?: string;
  provider?: string | null;
  dims?: { known: Record<string, number>; estimated: Record<string, string>; raw: string[]; source?: Record<string, string> };
}

export async function fetchJSON<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export async function loadRoomFromServer(slug: string): Promise<Room> {
  const base = `/photorooms/${encodeURIComponent(slug)}/`;
  const meta = await fetchJSON<RoomMeta>(base + "room.json");
  checkMeta(meta);
  return { id: "srv:" + slug, meta, url: (rel) => base + rel };
}

export async function loadRoomFromZip(file: File | Blob, name = "zip"): Promise<Room> {
  const files = unzipSync(new Uint8Array(await file.arrayBuffer()));
  // the zip may contain a top-level folder
  const jsonKey = Object.keys(files).find((k) => k.endsWith("room.json"));
  if (!jsonKey) throw new Error("room.json not found in the zip (is this an oda3d photo-room package?)");
  const prefix = jsonKey.slice(0, -"room.json".length);
  const meta = JSON.parse(new TextDecoder().decode(files[jsonKey])) as RoomMeta;
  checkMeta(meta);
  const urls = new Map<string, string>();
  const types: Record<string, string> = {
    jpg: "image/jpeg",
    jpeg: "image/jpeg",
    png: "image/png",
    webp: "image/webp",
    glb: "model/gltf-binary",
    json: "application/json",
    splat: "application/octet-stream",
    spz: "application/octet-stream",
    u16: "application/octet-stream",
    u8: "application/octet-stream",
  };
  for (const [k, data] of Object.entries(files)) {
    if (!k.startsWith(prefix) || k.endsWith("/")) continue;
    const ext = k.split(".").pop() ?? "";
    urls.set(k.slice(prefix.length), URL.createObjectURL(new Blob([data as BlobPart], { type: types[ext] ?? "application/octet-stream" })));
  }
  return {
    id: `zip:${meta.name}:${meta.created}`,
    meta,
    url: (rel) => {
      const u = urls.get(rel);
      if (!u) throw new Error(`missing in zip: ${rel} (${name})`);
      return u;
    },
    dispose: () => urls.forEach((u) => URL.revokeObjectURL(u)),
  };
}

function checkMeta(meta: RoomMeta) {
  if (meta.format !== "oda3d-photoroom") throw new Error(`Not a photo room (format: ${meta.format})`);
  if (!meta.photos?.length) throw new Error("The room has no photos");
}

export async function loadDepth(room: Room, p: PhotoMeta): Promise<Float32Array> {
  const r = await fetch(room.url(p.depth));
  if (!r.ok) throw new Error(`depth ${p.depth}: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  const n = p.depth_width * p.depth_height;
  if (buf.byteLength !== n * 2) throw new Error(`depth ${p.depth}: ${buf.byteLength} bytes, expected ${n * 2}`);
  const dv = new DataView(buf);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = dv.getUint16(i * 2, true) * p.depth_unit;
  return out;
}

export async function loadCatalog(): Promise<Product[]> {
  const data = await fetchJSON<{ products: Product[] }>("/products/products.json");
  return data.products.map((p) => ({ ...p, model: p.model.includes("/") ? p.model : `/products/${p.model}` }));
}

// ------------------------------------------------------------------ products from shop links

export async function loadServerProducts(): Promise<Product[]> {
  try {
    return (await fetchJSON<{ products: Product[] }>("/api/products")).products;
  } catch {
    return [];
  }
}

async function postJSON<T>(url: string, body: unknown, method = "POST"): Promise<T> {
  const r = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const txt = await r.text();
  if (!r.ok) throw new Error(safeDetail(txt) ?? `HTTP ${r.status}`);
  return JSON.parse(txt) as T;
}

/** Starts the job: the product is usable after the fast stage (stand-in model), the 3D model follows. */
export async function productFromUrl(url: string, sizeCm?: number[], force = false): Promise<string> {
  return (await postJSON<{ job: string }>("/api/products/from-url", { url, size_cm: sizeCm, force })).job;
}

export interface ProductJob {
  id: string; url: string; status: "queued" | "running" | "ready" | "done" | "error"; stage: string;
  error: string | null; model_status: Product["model_status"] | null; log: string[];
  steps: { name: string; t: number }[]; product?: Product | null;
}

export const productJob = (id: string) => fetchJSON<ProductJob>(`/api/products/jobs/${encodeURIComponent(id)}`);
export const patchProduct = (id: string, body: { size_cm?: number[]; name?: string }) =>
  postJSON<Product>(`/api/products/${encodeURIComponent(id)}`, body, "PATCH");
export const regenerateProduct = (id: string) => postJSON<{ job: string }>(`/api/products/${encodeURIComponent(id)}/regenerate`, {});
export async function deleteProduct(id: string): Promise<void> {
  const r = await fetch(`/api/products/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
}

export interface Providers {
  api: string[]; free: string[]; colab: boolean; local: boolean; hf_token: boolean; order: string[];
  keys: Record<string, boolean>;
}
export const getProviders = () => fetchJSON<Providers>("/api/products/providers");
export const saveProviderKeys = (keys: Record<string, string>) => postJSON<Providers>("/api/products/providers", keys);

// ------------------------------------------------------------------ server API

export interface ServerRoom { slug: string; name: string; created: string; photos: number; size_m: number[]; thumb: string }

export async function serverAvailable(): Promise<boolean> {
  // a server busy building a room answers slowly: don't call it "off" after one short try
  for (const ms of [3000, 8000, 15000]) {
    try {
      const r = await fetch("/api/health", { signal: AbortSignal.timeout(ms) });
      if (r.ok) return true;
    } catch {
      /* retry */
    }
  }
  return false;
}

export const MAX_UPLOAD_FILES = 40;

export async function listServerRooms(): Promise<ServerRoom[]> {
  return (await fetchJSON<{ rooms: ServerRoom[] }>("/api/rooms")).rooms;
}

export async function deleteServerRoom(slug: string): Promise<void> {
  const r = await fetch(`/api/rooms/${encodeURIComponent(slug)}`, { method: "DELETE" });
  if (!r.ok) {
    const txt = await r.text().catch(() => "");
    throw new Error(safeDetail(txt) ?? `HTTP ${r.status}`);
  }
}

/** Upload with progress; resolves with the job id. */
/** New room, or (addTo = server room slug) the room rebuilt with its photos + these. */
export function uploadRoom(name: string, files: File[], onProgress: (f: number) => void, quality = "auto",
                           addTo: string | null = null, difix = false, build3d = true): Promise<string> {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    if (!addTo) {
      fd.append("name", name);
      fd.append("quality", quality);
      fd.append("build_3d", build3d ? "true" : "false");
      if (build3d && difix) fd.append("difix", "true");
    }
    for (const f of files) fd.append("files", f, f.name);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", addTo ? `/api/rooms/${encodeURIComponent(addTo)}/photos` : "/api/rooms");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText).job);
      else reject(new Error(safeDetail(xhr.responseText) ?? `HTTP ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error("Sunucuya ulaşılamadı"));
    xhr.send(fd);
  });
}

function safeDetail(text: string): string | null {
  try {
    return JSON.parse(text).detail ?? null;
  } catch {
    return null;
  }
}

export interface JobStatus { id: string; status: "queued" | "running" | "done" | "error"; log: string[]; room: string | null; error: string | null; queue_position: number; seconds?: number;
  progress?: number; eta_s?: number; total_s?: number; stage?: string }

export async function jobStatus(id: string): Promise<JobStatus> {
  return fetchJSON<JobStatus>(`/api/jobs/${id}`);
}

/** Solid-space voxels (1 = wall/cabinet/furniture interior), C-order [nx, ny, nz]. */
export async function loadOccupancy(room: Room): Promise<Uint8Array | null> {
  const o = room.meta.occupancy;
  if (!o) return null;
  const r = await fetch(room.url(o.file));
  if (!r.ok) return null;
  const a = new Uint8Array(await r.arrayBuffer());
  return a.length === o.dims[0] * o.dims[1] * o.dims[2] ? a : null;
}

export async function loadFloorSeen(room: Room): Promise<Uint8Array | null> {
  const o = room.meta.occupancy;
  if (!o?.floor_seen) return null;
  const r = await fetch(room.url(o.floor_seen));
  if (!r.ok) return null;
  const a = new Uint8Array(await r.arrayBuffer());
  return a.length === o.dims[0] * o.dims[2] ? a : null;
}

// ------------------------------------------------------------------ removing real objects

export interface SegOption { overlay: string; score: number; size_cm: number[] | null; floor: number; wall: number }
export const segmentObject = (slug: string, body: { view: number; points: number[][]; labels: number[]; stroke?: number[][] | null }) =>
  postJSON<{ best: number; mode: "click" | "lasso" | "scribble"; options: SegOption[] }>(`/api/rooms/${encodeURIComponent(slug)}/segment`, body);
export const removeObject = (slug: string, body: { view: number; points: number[][]; labels: number[]; stroke?: number[][] | null; option: number }) =>
  postJSON<{ job: string }>(`/api/rooms/${encodeURIComponent(slug)}/remove`, body);
export interface EditJob { id: string; status: "queued" | "running" | "done" | "error"; error: string | null; log: string[]; result: { size_cm: number[] | null } | null }
export const editJob = (id: string) => fetchJSON<EditJob>(`/api/edits/${encodeURIComponent(id)}`);
export const undoEdit = (slug: string) => postJSON<{ undone: string[]; remaining: number }>(`/api/rooms/${encodeURIComponent(slug)}/edits/undo`, {});
