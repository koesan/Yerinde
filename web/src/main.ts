import { formatLength, MeasureTool } from "./measure";
import {
  calibratedMeta,
  listRooms,
  loadCalibration,
  loadFromFiles,
  loadFromFolder,
  type RoomSource,
  saveCalibration,
} from "./room";
import { RoomViewer, type ViewName } from "./viewer";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const stage = $("stage");
const viewer = new RoomViewer(stage);
const measure = new MeasureTool(viewer, stage);
let current: RoomSource | null = null;

// ------------------------------------------------------------------ messages
function toast(msg: string, ok = false): void {
  const t = document.createElement("div");
  t.className = "toast" + (ok ? " ok" : "");
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), ok ? 3500 : 8000);
}

const progress = $("progress");
viewer.onProgress = (f, label) => {
  progress.hidden = !label;
  progress.classList.toggle("indeterminate", f == null);
  (progress.querySelector(".bar i") as HTMLElement).style.width = f == null ? "" : `${Math.round(f * 100)}%`;
  progress.querySelector("span")!.textContent = label;
};

// ------------------------------------------------------------------ loading a room
async function openRoom(getSource: () => Promise<RoomSource>): Promise<void> {
  try {
    viewer.onProgress?.(null, "Reading package…");
    const src = await getSource();
    measure.setActive(false);
    setMeasureBtn(false);
    await viewer.load(src, loadCalibration(src));
    current = src;
    document.body.classList.add("has-room");
    ($("t-ceiling") as HTMLInputElement).checked = true;
    renderInfo();
    renderPreviews();
  } catch (err) {
    console.error(err);
    viewer.onProgress?.(null, "");
    toast("Could not load the room: " + (err instanceof Error ? err.message : String(err)));
  }
}

async function refreshRoomList(selectId?: string): Promise<void> {
  const sel = $<HTMLSelectElement>("room-select");
  const rooms = await listRooms();
  sel.innerHTML = '<option value="">— pick a room —</option>';
  for (const r of rooms) {
    const o = document.createElement("option");
    o.value = r.id;
    o.textContent = r.name;
    o.dataset.path = r.path;
    sel.appendChild(o);
  }
  const want = selectId ?? new URLSearchParams(location.search).get("room") ?? undefined;
  if (want && rooms.some((r) => r.id === want)) {
    sel.value = want;
    sel.dispatchEvent(new Event("change"));
  }
}

$<HTMLSelectElement>("room-select").addEventListener("change", (e) => {
  const sel = e.target as HTMLSelectElement;
  const opt = sel.selectedOptions[0];
  if (!opt?.value) return;
  history.replaceState(null, "", `?room=${encodeURIComponent(opt.value)}`);
  void openRoom(() => loadFromFolder(opt.dataset.path!, opt.value));
});

$<HTMLInputElement>("file-input").addEventListener("change", (e) => {
  const files = (e.target as HTMLInputElement).files;
  if (files?.length) void openRoom(() => loadFromFiles(files));
});

// drag & drop
const drop = $("drop");
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; drop.hidden = false; });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; drop.hidden = true; } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  drop.hidden = true;
  const files = e.dataTransfer?.files;
  if (files?.length) void openRoom(() => loadFromFiles(files));
});

// ------------------------------------------------------------------ view
document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach((b) =>
  b.addEventListener("click", () => {
    viewer.setView(b.dataset.view as ViewName);
    ($("t-ceiling") as HTMLInputElement).checked = viewer.ceilingHidden;
  }),
);
$("walk-btn").addEventListener("click", () => viewer.setMode("walk"));
viewer.onModeChange = (m) => {
  $("help").textContent =
    m === "walk"
      ? "W A S D: move · Shift: fast · Mouse: look · Esc: exit"
      : "Drag: rotate · Right-drag: pan · Wheel: zoom";
  if (m === "walk") {
    viewer.setCeilingHidden(false);
    ($("t-ceiling") as HTMLInputElement).checked = false;
  }
};

const bindToggle = (id: string, fn: (v: boolean) => void) =>
  $<HTMLInputElement>(id).addEventListener("change", (e) => fn((e.target as HTMLInputElement).checked));
bindToggle("t-ceiling", (v) => viewer.setCeilingHidden(v));
bindToggle("t-grid", (v) => viewer.setGrid(v));
bindToggle("t-wire", (v) => viewer.setWire(v));
bindToggle("t-bounds", (v) => viewer.setBounds(v));
bindToggle("t-quality", (v) => viewer.setQuality(v));

// ------------------------------------------------------------------ measure / calibrate
function setMeasureBtn(on: boolean): void {
  $("measure-btn").classList.toggle("active", on);
  $("measure-out").textContent = on ? "Click two points." : "Turn on the measure mode, then click two points.";
  $("calib").hidden = true;
}

$("measure-btn").addEventListener("click", () => {
  const on = !measure.active;
  measure.setActive(on);
  setMeasureBtn(on);
});

measure.onChange = (d) => {
  if (d == null) {
    $("calib").hidden = true;
    if (measure.active) $("measure-out").textContent = "Click two points.";
    return;
  }
  $("measure-out").innerHTML = `Distance: <b>${formatLength(d)}</b>`;
  $("calib").hidden = false;
};

$("calib-btn").addEventListener("click", () => {
  const real = Number($<HTMLInputElement>("real-cm").value) / 100;
  const d = measure.distance;
  if (!current || !d || !(real > 0)) {
    toast("Measure two points first, then enter the real length in cm.");
    return;
  }
  const k = viewer.calibrationFactor * (real / d);
  viewer.setCalibration(k);
  saveCalibration(current, k);
  measure.clear();
  renderInfo();
  toast(`Scale updated (×${k.toFixed(3)}). Measure again to check.`, true);
});

$("calib-reset").addEventListener("click", () => {
  if (!current) return;
  viewer.setCalibration(1);
  saveCalibration(current, 1);
  measure.clear();
  renderInfo();
});

$("dl-scene").addEventListener("click", () => {
  if (!current) return;
  const meta = calibratedMeta(current.meta, viewer.calibrationFactor);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(meta, null, 2)], { type: "application/json" }));
  a.download = "scene.json";
  a.click();
});

// ------------------------------------------------------------------ info
function qualityText(psnr?: number | null): [string, boolean] {
  if (psnr == null) return ["unmeasured", false];
  if (psnr >= 28) return [`very good (${psnr} dB)`, false];
  if (psnr >= 25) return [`good (${psnr} dB)`, false];
  if (psnr >= 22) return [`fair (${psnr} dB)`, true];
  return [`weak (${psnr} dB): film again`, true];
}

function renderInfo(): void {
  if (!current) return;
  const m = current.meta;
  const size = viewer.roomSize();
  const k = viewer.calibrationFactor;
  const userScale = k !== 1 || m.scale_source === "user";
  const [q, qWarn] = qualityText(m.quality?.psnr);
  const rows: [string, string, boolean?][] = [
    ["Name", m.name],
    ["Width × depth", `${size.x.toFixed(2)} × ${size.z.toFixed(2)} m`],
    ["Height", `${size.y.toFixed(2)} m`],
    ["Scale", userScale ? `calibrated (×${k.toFixed(3)})` : "estimated: measure and calibrate", !userScale],
    ["Splats", m.splat.count.toLocaleString("en-US")],
    ["Quality", q, qWarn],
    ["Floor / walls", `${m.room.floor_found ? "found" : "not found"} / ${m.room.walls_found}`, !m.room.floor_found],
    ["Created", m.created.replace("T", " ")],
  ];
  $("info").innerHTML = rows
    .map(([a, b, w]) => `<dt>${a}</dt><dd${w ? ' class="warn"' : ""}>${escapeHtml(b)}</dd>`)
    .join("");
}

function renderPreviews(): void {
  const box = $("previews");
  box.innerHTML = "";
  for (const p of current?.previews ?? []) {
    const img = new Image();
    img.alt = p.name;
    img.src = p.url;
    img.onerror = () => a.remove();
    const a = document.createElement("a");
    a.href = p.url;
    a.target = "_blank";
    a.appendChild(img);
    box.appendChild(a);
  }
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

void refreshRoomList();
