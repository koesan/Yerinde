// Loading room packages: from a folder (public/rooms/<name>/), a zip, or selected files.
import { unzipSync } from "fflate";

export interface CameraPose {
  p: [number, number, number];
  q: [number, number, number, number]; // xyzw, three.js camera convention
}

export interface SceneMeta {
  format: "oda3d-room";
  version: number;
  name: string;
  created: string;
  splat: { file: string; count: number; matrix_rowmajor: number[][] };
  collider: { file: string; vertices?: number; triangles?: number };
  units: string;
  scale_source: string;
  calibration_scale?: number; // user measurement correction (1 = none)
  room: {
    size_m: [number, number, number];
    bounds_min: [number, number, number];
    bounds_max: [number, number, number];
    ceiling_height_m: number | null;
    floor_found: boolean;
    walls_found: number;
  };
  camera_path: CameraPose[];
  quality?: { psnr?: number | null; ssim?: number | null; gaussians?: number | null; train_minutes?: number | null };
  sfm?: Record<string, unknown>;
}

export interface RoomSource {
  id: string;
  meta: SceneMeta;
  splat: { url?: string; bytes?: Uint8Array; fileName: string };
  collider: { url?: string; bytes?: Uint8Array };
  previews: { name: string; url: string }[];
}

export interface RoomListEntry {
  id: string;
  name: string;
  path: string;
}

function checkMeta(meta: SceneMeta): SceneMeta {
  if (meta?.format !== "oda3d-room") throw new Error("scene.json is not an oda3d room file.");
  return meta;
}

export async function listRooms(): Promise<RoomListEntry[]> {
  try {
    const res = await fetch("rooms/index.json", { cache: "no-store" });
    if (!res.ok) return [];
    return (await res.json()) as RoomListEntry[];
  } catch {
    return [];
  }
}

export async function loadFromFolder(baseUrl: string, id: string): Promise<RoomSource> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const res = await fetch(base + "scene.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`Could not read ${base}scene.json (${res.status}).`);
  const meta = checkMeta(await res.json());
  const previews = ["dollhouse.jpg", "top_view.jpg", "inside_4_directions.jpg"].map((n) => ({
    name: n,
    url: base + "previews/" + n,
  }));
  return {
    id,
    meta,
    splat: { url: base + meta.splat.file, fileName: meta.splat.file },
    collider: { url: base + meta.collider.file },
    previews,
  };
}

function fromFileMap(files: Map<string, Uint8Array>, id: string): RoomSource {
  // inside a zip the files may sit in a subfolder: match by name
  const find = (name: string) => {
    for (const [k, v] of files) if (k === name || k.endsWith("/" + name)) return v;
    return undefined;
  };
  const sceneBytes = find("scene.json");
  if (!sceneBytes) throw new Error("scene.json not found in the package.");
  const meta = checkMeta(JSON.parse(new TextDecoder().decode(sceneBytes)));
  const splat = find(meta.splat.file);
  if (!splat) throw new Error(`${meta.splat.file} not found in the package.`);
  const collider = find(meta.collider.file);
  const previews: { name: string; url: string }[] = [];
  for (const [k, v] of files) {
    if (k.includes("previews/") && k.endsWith(".jpg")) {
      const blob = new Blob([v.slice()], { type: "image/jpeg" });
      previews.push({ name: k.split("/").pop()!, url: URL.createObjectURL(blob) });
    }
  }
  return { id, meta, splat: { bytes: splat, fileName: meta.splat.file }, collider: { bytes: collider }, previews };
}

export async function loadFromZip(file: File): Promise<RoomSource> {
  const buf = new Uint8Array(await file.arrayBuffer());
  const entries = unzipSync(buf);
  return fromFileMap(new Map(Object.entries(entries)), "zip:" + file.name);
}

export async function loadFromFiles(list: FileList | File[]): Promise<RoomSource> {
  const files = Array.from(list);
  const zip = files.find((f) => f.name.toLowerCase().endsWith(".zip"));
  if (zip) return loadFromZip(zip);
  const map = new Map<string, Uint8Array>();
  for (const f of files) {
    const path = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
    map.set(path, new Uint8Array(await f.arrayBuffer()));
  }
  return fromFileMap(map, "files:" + files.map((f) => f.name).join(","));
}

// --- calibration: the user's real measurement is stored per room
const CAL_KEY = (id: string, meta: SceneMeta) => `oda3d:cal:${id}:${meta.created}`;

export function loadCalibration(src: RoomSource): number {
  const stored = localStorage.getItem(CAL_KEY(src.id, src.meta));
  const v = stored == null ? NaN : Number(stored);
  if (Number.isFinite(v) && v > 0) return v;
  return src.meta.calibration_scale ?? 1;
}

export function saveCalibration(src: RoomSource, factor: number): void {
  localStorage.setItem(CAL_KEY(src.id, src.meta), String(factor));
}

/** scene.json with the calibration factor written in (to download). Splat and collider are scaled together at load time. */
export function calibratedMeta(meta: SceneMeta, k: number): SceneMeta {
  const m = structuredClone(meta);
  m.calibration_scale = +k.toFixed(6);
  m.scale_source = "user";
  return m;
}
