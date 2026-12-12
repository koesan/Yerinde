// "Try it in your room": rooms (photos + depth from the server or a zip), a product catalog, products from shop links.
import {
  MAX_UPLOAD_FILES, type Product, type ProductJob, type Room, type ServerRoom, deleteProduct, deleteServerRoom,
  getProviders, has3dRoom, jobStatus, listServerRooms, loadCatalog, loadRoomFromServer, loadRoomFromZip,
  loadServerProducts, patchProduct, productFromUrl, productJob, regenerateProduct, saveProviderKeys, serverAvailable,
  uploadRoom, type SegOption, editJob, removeObject, segmentObject, undoEdit,
} from "./data";
import { hydrateIcons, icon } from "./icons";
import { type Placed, Stage } from "./stage";
import { productShot } from "./thumbs";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
hydrateIcons();

const stage = new Stage($("stage"));
let catalog: Product[] = [];
let rooms: ServerRoom[] = [];
let hasServer = false;
let difixAvail = false;
(window as unknown as { stage: Stage }).stage = stage;  // handy for debugging in the console

// ------------------------------------------------------------------ helpers

function toast(msg: string, ms = 3800) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout((toast as unknown as { h: number }).h);
  (toast as unknown as { h: number }).h = window.setTimeout(() => (t.hidden = true), ms);
}
const busy = (on: boolean) => ($("busy").hidden = !on);
const cm = (m: number) => Math.round(m * 100);
const fmt = (m: number) => `${cm(m)} cm`;
const dimsTxt = (s: { x: number; y: number; z: number } | number[]) =>
  Array.isArray(s) ? `G ${cm(s[0])} × D ${cm(s[2])} × Y ${cm(s[1])} cm` : `G ${cm(s.x)} × D ${cm(s.z)} × Y ${cm(s.y)} cm`;
const tl = (n: number) => `${n.toLocaleString("tr-TR")} ₺`;
const price = (p: Product) => (p.price_try ? tl(p.price_try) : "");
function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}
function fmtTime(s: number): string {
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s} sn` : `${Math.floor(s / 60)} dk ${String(s % 60).padStart(2, "0")} sn`;
}
/** Product picture: the shop photo for link products, a studio render of the 3D model otherwise. */
function imageOf(p: Product): Promise<string> {
  return p.thumb ? Promise.resolve(p.thumb) : productShot(p.model);
}
function fillImg(img: HTMLImageElement, p: Product) {
  img.classList.toggle("photo", !!p.thumb);
  imageOf(p).then((src) => (img.src = src)).catch(() => (img.alt = p.name));
}

function setRoomUI(on: boolean) {
  document.body.classList.toggle("has-room", on);
  $("empty").hidden = on;
}

// ------------------------------------------------------------------ menus & popovers

function closePopovers(except?: string) {
  for (const id of ["room-menu", "light-pop", "measure-box"]) if (id !== except) $(id).hidden = true;
  $("room-btn").setAttribute("aria-expanded", String($("room-menu").hidden !== true));
  $("light-btn").classList.toggle("on", $("light-pop").hidden !== true);
  if (except !== "measure-box" && stage.measuring) toggleMeasure(false);
}
document.addEventListener("pointerdown", (e) => {
  const t = e.target as HTMLElement;
  if (t.closest(".menu, .popover, #room-btn, #light-btn, #measure, #stage")) return;
  closePopovers();
});
$("room-btn").onclick = () => {
  const open = $("room-menu").hidden === true;
  closePopovers(open ? "room-menu" : undefined);
  $("room-menu").hidden = !open;
  $("room-btn").setAttribute("aria-expanded", String(open));
};
$("light-btn").onclick = () => {
  const open = $("light-pop").hidden === true;
  closePopovers(open ? "light-pop" : undefined);
  $("light-pop").hidden = !open;
  $("light-btn").classList.toggle("on", open);
};
$("light-close").onclick = () => closePopovers();

// ------------------------------------------------------------------ rooms

const roomLabel = (r: ServerRoom) => `${r.photos} fotoğraf${r.size_m?.[0] ? ` · ${r.size_m[0].toFixed(1)} × ${r.size_m[2].toFixed(1)} m` : ""}`;
const currentSlug = () => (stage.room?.id.startsWith("srv:") ? stage.room.id.slice(4) : "");

async function refreshRooms() {
  hasServer = await serverAvailable();
  document.body.classList.toggle("has-server", hasServer);
  if (hasServer) fetch("/api/health").then((r) => r.json()).then((h) => (difixAvail = !!h.difix)).catch(() => {});
  const note = $("server-note");
  note.hidden = hasServer;
  if (!hasServer) {
    note.innerHTML = "İşlem sunucusu kapalı. Odanı Colab'da oluşturup <b>zip</b> olarak açabilir ya da <code>python -m oda3d.server</code> ile sunucuyu başlatabilirsin.";
    return;
  }
  rooms = await listServerRooms().catch(() => []);
  renderRoomLists();
}

function renderRoomLists() {
  const cur = currentSlug();
  $("room-list").innerHTML = rooms.length
    ? rooms.map((r) => `<button class="room-item${r.slug === cur ? " on" : ""}" data-slug="${escapeHtml(r.slug)}">
        <span class="rthumb" style="background-image:url('${escapeHtml(r.thumb)}')"></span>
        <span><b>${escapeHtml(r.name)}</b><small>${roomLabel(r)}</small></span></button>`).join("")
    : '<div class="room-empty">Henüz oda yok. İlk odanı oluştur.</div>';
  $("room-list").querySelectorAll<HTMLButtonElement>(".room-item").forEach((b) => (b.onclick = () => {
    closePopovers();
    void openServerRoom(b.dataset.slug!);
  }));
  $("landing-rooms").hidden = !rooms.length;
  $("landing-room-list").innerHTML = rooms.map((r) => `<button class="room-card" data-slug="${escapeHtml(r.slug)}">
      <div class="rc-img" style="background-image:url('${escapeHtml(r.thumb)}')"></div>
      <div class="rc-body"><b>${escapeHtml(r.name)}</b><small>${roomLabel(r)}</small></div></button>`).join("");
  $("landing-room-list").querySelectorAll<HTMLButtonElement>(".room-card").forEach((b) => (b.onclick = () => void openServerRoom(b.dataset.slug!)));
  const r = rooms.find((x) => x.slug === cur);
  $("room-btn-name").textContent = stage.room ? (r?.name ?? stage.room.meta.name ?? "Oda") : "Oda seç";
  $("room-btn-thumb").style.backgroundImage = r ? `url('${r.thumb}')` : "";
}

let openToken = 0;
async function openRoom(room: Room) {
  const token = ++openToken;
  busy(true);
  try {
    await stage.setRoom(room);
    if (token !== openToken) return;
    setRoomUI(true);
    syncModeUI();
    renderInfo(room);
    renderThumbs(room);
    for (const it of stage.savedLayout()) {
      const p = catalog.find((c) => c.id === it.id);
      if (p) await stage.add(p, it, { save: false, select: false });
      if (token !== openToken) return;
    }
    stage.select(null);
    stage.resetHistory();
    if (room.id.startsWith("srv:")) localStorage.setItem("oda3d.lastRoom", room.id.slice(4));
    history.replaceState(null, "", room.id.startsWith("srv:") ? `?room=${encodeURIComponent(room.id.slice(4))}` : location.pathname);
    renderRoomLists();
    if (!room.id.startsWith("srv:")) $("room-btn-name").textContent = room.meta.name ?? "Oda";
    renderInRoom();
    syncUndoErase();
  } catch (e) {
    toast(`Oda açılamadı: ${(e as Error).message}`, 6000);
    console.error(e);
  } finally {
    busy(false);
  }
}

async function openServerRoom(slug: string) {
  busy(true);
  try {
    await openRoom(await loadRoomFromServer(slug));
  } catch (e) {
    toast(`Oda yüklenemedi: ${(e as Error).message}`, 6000);
    busy(false);
  }
}

function renderInfo(room: Room) {
  const m = room.meta;
  const s = stage.scale;
  const [w, h, d] = m.room.size_m;
  const rows: [string, string][] = [
    ["Oda ölçüsü", `${(w * s).toFixed(2)} × ${(d * s).toFixed(2)} m`],
    ["Tavan yüksekliği", `${((m.room.ceiling_height_m ?? h) * s).toFixed(2)} m`],
    ["Fotoğraf", String(m.photos.length)],
    ["Ölçek", s === 1 ? "Otomatik" : `Düzeltildi (×${s.toFixed(3)})`],
    ["3D oda", has3dRoom(m) ? "Var" : "Yalnızca fotoğraf modu"],
  ];
  if (m.texture) rows.push(["Görülen yüzey", `%${Math.round(m.texture.seen_fraction * 100)}`]);
  rows.push(["İşlem süresi", `${["load", "da3", "align", "mesh", "texture", "splat"].reduce((t, k) => t + (m.timings_s[k] ?? 0), 0).toFixed(0)} sn`]);
  $("info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("warnings").innerHTML = (m.quality.warnings ?? []).map((w) => `<li>${escapeHtml(w)}</li>`).join("");
  const srv = room.id.startsWith("srv:");
  $("add-photos").hidden = $("delete-room").hidden = !srv;
}

function renderThumbs(room: Room) {
  const box = $("thumbs");
  box.innerHTML = "";
  room.meta.photos.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "thumb";
    b.style.backgroundImage = `url("${room.url(p.file)}")`;
    b.title = `Fotoğraf ${i + 1}`;
    b.setAttribute("aria-label", b.title);
    b.onclick = () => stage.showPhoto(i);
    box.appendChild(b);
  });
}

function markThumb() {
  document.querySelectorAll<HTMLElement>(".thumb").forEach((t, k) => {
    const on = stage.mode === "photo" && k === stage.photoIndex;
    t.classList.toggle("on", on);
    if (on) t.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
}
stage.addEventListener("photo", markThumb);
stage.addEventListener("loading", (e) => busy((e as CustomEvent<boolean>).detail));

$("delete-room").onclick = async () => {
  const slug = currentSlug();
  if (!slug) return;
  const name = stage.room?.meta.name ?? slug;
  if (!confirm(`"${name}" odası silinsin mi? (Çöp klasörüne taşınır, geri alınabilir.)`)) return;
  busy(true);
  try {
    await deleteServerRoom(slug);
    $<HTMLDialogElement>("settings-dlg").close();
    stage.clearRoom();
    setRoomUI(false);
    history.replaceState(null, "", location.pathname);
    await refreshRooms();
    toast(`"${name}" silindi.`);
  } catch (e) {
    toast(`Oda silinemedi: ${(e as Error).message}`, 6000);
  } finally {
    busy(false);
  }
};

async function openZip(f: File | undefined) {
  if (!f) return;
  closePopovers();
  try {
    await openRoom(await loadRoomFromZip(f, f.name));
  } catch (err) {
    toast((err as Error).message, 6000);
  }
}
for (const id of ["zip-input", "zip-input2"]) {
  $(id).addEventListener("change", async (e) => {
    const inp = e.target as HTMLInputElement;
    await openZip(inp.files?.[0]);
    inp.value = "";
  });
}

// ------------------------------------------------------------------ new room / add photos

const dlg = $<HTMLDialogElement>("upload-dlg");
let addTo: string | null = null;
function syncUploadOptions() {
  const build3d = $<HTMLInputElement>("room-build-3d").checked;
  const difixInput = $<HTMLInputElement>("room-difix");
  $("room-build-3d-row").hidden = !!addTo;
  $("room-difix-row").hidden = !!addTo || !difixAvail || !build3d;
  difixInput.disabled = !build3d;
  if (!build3d) difixInput.checked = false;
}
function openUpload(target: string | null = null) {
  closePopovers();
  if (!hasServer) return toast("Oda oluşturmak için işlem sunucusu çalışmalı (python -m oda3d.server) ya da Colab'dan zip aç.", 6000);
  addTo = target;
  $("upload-title").textContent = addTo ? "Odaya fotoğraf ekle" : "Yeni oda";
  $("upload-add-note").hidden = !addTo;
  $("room-name-row").hidden = $("room-quality-row").hidden = !!addTo;
  if (!addTo) $<HTMLInputElement>("room-build-3d").checked = true;
  syncUploadOptions();
  $<HTMLInputElement>("room-name").required = !addTo;
  $("upload-go").textContent = addTo ? "Ekle ve yeniden işle" : "Odayı oluştur";
  $("upload-progress").hidden = true;
  $<HTMLButtonElement>("upload-go").disabled = false;
  dlg.showModal();
}
$("new-room").onclick = () => openUpload();
$("empty-new").onclick = () => openUpload();
$("add-photos").onclick = () => {
  const slug = currentSlug();
  if (!slug) return toast("Zip'ten açılan odalara fotoğraf eklenemez.");
  $<HTMLDialogElement>("settings-dlg").close();
  openUpload(slug);
};
$("upload-cancel").onclick = $("upload-x").onclick = () => dlg.close();

const filesInput = $<HTMLInputElement>("room-files");
async function showEstimate() {
  const fs = [...(filesInput.files ?? [])];
  if (!fs.length) {
    $("drop-text").textContent = "Fotoğrafları veya videoyu seç";
    return;
  }
  const info = `${fs.length} dosya seçildi · ${(fs.reduce((a, f) => a + f.size, 0) / 1e6).toFixed(1)} MB`;
  $("drop-text").textContent = info;
  const n = fs.filter((f) => !f.type.startsWith("video/")).length + 24 * fs.filter((f) => f.type.startsWith("video/")).length
    + (addTo ? (stage.room?.meta.photos.length ?? 0) : 0);
  const q = addTo ? "auto" : $<HTMLSelectElement>("room-quality").value;
  try {
    const build3d = addTo ? has3dRoom(stage.room?.meta) : $<HTMLInputElement>("room-build-3d").checked;
    const dfx = !addTo && build3d && $<HTMLInputElement>("room-difix").checked;
    const r = await fetch(`/api/estimate?photos=${n}&quality=${encodeURIComponent(q)}&difix=${dfx}&build_3d=${build3d}`);
    if (r.ok) {
      const e = await r.json();
      $("drop-text").textContent = `${info} · yaklaşık ${fmtTime(e.total_s)}`;
    }
  } catch { /* estimate is optional */ }
}
filesInput.addEventListener("change", showEstimate);
$("room-quality").addEventListener("change", showEstimate);
$("room-build-3d").addEventListener("change", () => { syncUploadOptions(); void showEstimate(); });
$("room-difix").addEventListener("change", showEstimate);
const dz = $("drop-zone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("over"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("over");
  if (e.dataTransfer?.files.length) {
    filesInput.files = e.dataTransfer.files;
    filesInput.dispatchEvent(new Event("change"));
  }
});

const STAGE_TR: Record<string, string> = {
  "depth + cameras": "Derinlik ve kameralar", "depth alignment": "Derinlik hizalama", "multi-view check": "Çok görüş kontrolü",
  "room mesh": "Oda modeli", "gaussian splats": "Gaussian splat", "pose refinement": "Kamera iyileştirme",
  "solid-space map": "Dolu alan haritası", "view surface": "Yüzeyler", "texture": "Doku ve tamamlama",
  "AI completion": "Zemin ve duvar tamamlama", "room ≈": "Bitiriliyor",
};

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = [...(filesInput.files ?? [])];
  if (!files.length) return toast("Önce fotoğraf veya video seç.");
  const existing = addTo ? (stage.room?.meta.photos.length ?? 0) : 0;
  if (existing + files.length > MAX_UPLOAD_FILES) return toast(`En fazla ${MAX_UPLOAD_FILES} dosya yüklenebilir.`, 6000);
  const images = files.filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name));
  const videos = files.filter((f) => f.type.startsWith("video/"));
  if (!addTo && !videos.length && images.length < 2) return toast("En az 2 fotoğraf gerekli (15–30 önerilir).");
  const name = $<HTMLInputElement>("room-name").value.trim() || "Oda";
  const bar = $("upload-progress").querySelector("i") as HTMLElement;
  const head = $("upload-head");
  const log = $("upload-log");
  $("upload-progress").hidden = false;
  $<HTMLButtonElement>("upload-go").disabled = true;
  head.textContent = "Fotoğraflar yükleniyor…";
  log.textContent = "";
  try {
    const build3d = $<HTMLInputElement>("room-build-3d").checked;
    const job = await uploadRoom(name, files, (f) => (bar.style.width = `${(f * 8).toFixed(0)}%`),
      $<HTMLSelectElement>("room-quality").value, addTo, build3d && $<HTMLInputElement>("room-difix").checked, build3d);
    bar.style.width = "8%";
    const t0 = performance.now();
    for (;;) {
      await new Promise((r) => setTimeout(r, 1000));
      const st = await jobStatus(job);
      const secs = (performance.now() - t0) / 1000;
      head.textContent = st.status === "queued" ? `Sırada (${st.queue_position})…` : `Oda hazırlanıyor · ${fmtTime(secs)}`;
      if (st.status === "running" && st.progress !== undefined) {
        head.textContent = `%${Math.round(st.progress * 100)} · ${STAGE_TR[st.stage ?? ""] ?? "İşleniyor"} · kalan yaklaşık ${fmtTime(st.eta_s ?? 0)}`;
        bar.style.width = `${8 + 92 * st.progress}%`;
      }
      log.textContent = st.log.join("\n");
      if (st.status === "done" && st.room) {
        bar.style.width = "100%";
        dlg.close();
        await refreshRooms();
        await openServerRoom(st.room);
        toast(addTo ? "Oda yeni fotoğraflarla güncellendi." : "Odan hazır. Sağdan bir ürün seç ya da mağaza linki yapıştır.", 5000);
        break;
      }
      if (st.status === "error") throw new Error(st.error ?? "İşlem başarısız");
    }
  } catch (err) {
    head.textContent = `Olmadı: ${(err as Error).message}`;
    $<HTMLButtonElement>("upload-go").disabled = false;
  }
});

// drag & drop onto the stage: photos/video -> new room, zip -> open, glb -> own model
$("main").addEventListener("dragover", (e) => e.preventDefault());
$("main").addEventListener("drop", async (e) => {
  e.preventDefault();
  const fs = [...(e.dataTransfer?.files ?? [])];
  const zip = fs.find((f) => f.name.toLowerCase().endsWith(".zip"));
  if (zip) return openZip(zip);
  const glb = fs.find((f) => /\.glb$/i.test(f.name));
  if (glb) return addCustomGlb(glb);
  if (fs.length) {
    openUpload();
    const dt = new DataTransfer();
    fs.forEach((f) => dt.items.add(f));
    filesInput.files = dt.files;
    filesInput.dispatchEvent(new Event("change"));
  }
});

// ------------------------------------------------------------------ catalog

let category = "";
let query = "";
const cardEls = new Map<string, HTMLElement>();

/** A link product is shown in the room only with its final model (shop GLB or generated 3D), never the
 * quick cut-out stand-in. */
const modelReady = (p: Product) => !p.source_url || p.stage === "retailer" || p.stage === "3d";
const modelPending = (p: Product) => !modelReady(p) && (p.model_status === "running" || p.model_status === "queued");

const stageBadge = (p: Product) =>
  p.stage === "retailer" || p.stage === "3d" ? `<span class="badge b3d">${icon("cube")}3D</span>`
  : p.model_status === "running" || p.model_status === "queued" ? '<span class="badge bproxy"><i class="dot"></i>3D hazırlanıyor</span>'
  : '<span class="badge bproxy">3D yok</span>';

function renderCatalog() {
  const cats = [...new Set(catalog.map((p) => p.category))];
  if (category && !cats.includes(category)) category = "";
  $("cats").innerHTML = ["", ...cats].map((c) => `<button class="chip${c === category ? " on" : ""}" data-cat="${escapeHtml(c)}">${c ? escapeHtml(c) : "Tümü"}</button>`).join("");
  $("cats").querySelectorAll<HTMLButtonElement>(".chip").forEach((b) => (b.onclick = () => { category = b.dataset.cat ?? ""; renderCatalog(); }));
  const grid = $("catalog");
  grid.innerHTML = "";
  cardEls.clear();
  const q = query.toLocaleLowerCase("tr");
  const list = catalog.filter((p) => (!category || p.category === category) && (!q || `${p.name} ${p.category} ${p.site ?? ""}`.toLocaleLowerCase("tr").includes(q)));
  if (!list.length) grid.innerHTML = `<div class="empty-cat">${q ? "Aramana uygun ürün bulunamadı." : "Bu kategoride ürün yok."}</div>`;
  for (const p of list) {
    const card = document.createElement("div");
    card.className = "pcard" + (modelPending(p) ? " pending" : "");
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", `${p.name}, odaya ekle`);
    card.innerHTML = `
      <div class="pcard-img"><img alt="" loading="lazy"><span class="ph"></span>
        ${p.source === "url" ? `<span class="pcard-badge">${stageBadge(p)}</span>` : ""}
        <button class="pcard-more" title="Ürün bilgisi" aria-label="Ürün bilgisi">${icon("info")}</button>
        <span class="pcard-add">${modelPending(p) ? "3D hazırlanıyor…" : modelReady(p) ? `${icon("plus")}Odaya ekle` : "Bilgi ve seçenekler"}</span></div>
      <div class="pcard-body">
        <span class="pcard-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</span>
        <span class="pcard-dims">${p.custom ? "Kendi modelin" : `${cm(p.size_m[0])} × ${cm(p.size_m[2])} × ${cm(p.size_m[1])} cm`}</span>
        ${p.price_try ? `<span class="pcard-price">${price(p)}</span>` : ""}
      </div>`;
    const img = card.querySelector("img")!;
    img.onload = () => card.querySelector(".ph")?.remove();
    fillImg(img, p);
    card.onclick = (e) => {
      if ((e.target as HTMLElement).closest(".pcard-more")) return openProduct(p.id);
      void addProduct(catalog.find((x) => x.id === p.id) ?? p);
    };
    card.onkeydown = (e) => { if (e.key === "Enter") void addProduct(p); };
    cardEls.set(p.id, card);
    grid.appendChild(card);
  }
  markInRoom();
}
$<HTMLInputElement>("search").addEventListener("input", (e) => { query = (e.target as HTMLInputElement).value.trim(); renderCatalog(); });

function markInRoom() {
  const ids = new Set(stage.placed.map((p) => p.product.id));
  for (const [id, el] of cardEls) el.classList.toggle("in-room", ids.has(id));
}

// tabs (catalog / in the room)
function showTab(t: string) {
  document.querySelectorAll<HTMLElement>(".tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
  $("tab-catalog").hidden = t !== "catalog";
  $("tab-inroom").hidden = t !== "inroom";
}
document.querySelectorAll<HTMLElement>(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab!)));
document.querySelectorAll<HTMLElement>("[data-tab-go]").forEach((b) => (b.onclick = () => showTab(b.dataset.tabGo!)));

function renderInRoom() {
  const placed = stage.placed.filter((p) => p !== stage.carrying);
  $("inroom-count").textContent = String(placed.length);
  $("inroom-empty").hidden = !!placed.length;
  $("inroom-total").hidden = $("clear-layout").hidden = !placed.length;
  const list = $("inroom-list");
  list.innerHTML = "";
  let sum = 0;
  for (const p of placed) {
    sum += p.product.price_try ?? 0;
    const b = document.createElement("button");
    b.className = "inroom-item" + (p === stage.selected ? " on" : "");
    b.innerHTML = `<img alt=""><span class="ii-text"><b>${escapeHtml(p.product.name)}</b><small>${dimsTxt(p.size)}</small></span>
      ${p.red ? '<span class="warn-dot" title="Sığmıyor"></span>' : ""}<span class="ii-price">${price(p.product)}</span>`;
    fillImg(b.querySelector("img")!, p.product);
    b.onclick = () => stage.select(p);
    list.appendChild(b);
  }
  $("inroom-sum").textContent = tl(sum);
  markInRoom();
}
for (const ev of ["layout", "history", "carry", "fit"]) stage.addEventListener(ev, () => renderInRoom());

$("clear-layout").onclick = () => {
  if (!stage.placed.length || !confirm("Odadaki tüm ürünler kaldırılsın mı?")) return;
  [...stage.placed].forEach((p) => stage.remove(p, false));
  stage.saveLayout();
};

// ------------------------------------------------------------------ placing products

const canHover = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

async function addProduct(p: Product, opts: { allowProxy?: boolean } = {}) {
  if (!modelReady(p) && !opts.allowProxy) {
    if (modelPending(p)) toast("Bu ürünün 3D modeli hazırlanıyor. Hazır olunca odaya kendiliğinden gelecek.", 5000);
    else openProduct(p.id);  // the model could not be made: the product sheet offers retry / simple model
    return;
  }
  if (!stage.room) {
    toast("Önce bir oda aç ya da yeni oda oluştur.");
    return openUpload();
  }
  stage.cancelCarry();
  document.body.classList.remove("shop-open");
  busy(true);
  try {
    const placed = await stage.add(p, undefined, { save: !canHover, select: !canHover });
    if (placed && canHover) stage.startCarry(placed);
    showCoach();
  } catch (e) {
    toast(`Model yüklenemedi: ${(e as Error).message}`);
  } finally {
    busy(false);
  }
}

async function addCustomGlb(f: File) {
  const url = URL.createObjectURL(f);
  const p: Product = { id: "custom-" + f.name, name: f.name.replace(/\.(glb|gltf)$/i, ""), category: "Kendi modellerim", model: url, size_m: [0, 0, 0], custom: true };
  catalog = catalog.filter((x) => x.id !== p.id);
  catalog.unshift(p);
  renderCatalog();
  await addProduct(p);
}
$("glb-input").addEventListener("change", (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) void addCustomGlb(f);
  (e.target as HTMLInputElement).value = "";
});

function showCoach() {
  if (localStorage.getItem("oda3d.coach") === "1") return;
  $("coach").hidden = false;
}
$("coach-close").onclick = () => {
  $("coach").hidden = true;
  localStorage.setItem("oda3d.coach", "1");
};

// ------------------------------------------------------------------ products from shop links

function upsertCatalog(p: Product) {
  const i = catalog.findIndex((c) => c.id === p.id);
  if (i >= 0) catalog[i] = p;
  else catalog.unshift(p);
  renderCatalog();
  if (openPid === p.id) renderProduct(p);
}

const pendingSwap = new Set<string>();
async function swapPlaced(p: Product) {
  if (!stage.room) return;
  const skipped = await stage.replaceProduct(p);
  if (skipped) pendingSwap.add(p.id);
  renderInRoom();
}
stage.addEventListener("carry", (e) => {
  if ((e as CustomEvent).detail) return;
  for (const id of [...pendingSwap]) {
    pendingSwap.delete(id);
    const p = catalog.find((c) => c.id === id);
    if (p) void swapPlaced(p);
  }
});

const FAST_STEPS = ["Ürün sayfası okunuyor", "Ürün görselleri inceleniyor", "Arka plan siliniyor", "Önizleme modeli hazırlanıyor"];
interface JobCard { el: HTMLElement; added: boolean; model?: string; autoAdd: boolean; timer?: number; done?: number }
const jobs = new Map<string, JobCard>();

function closeJob(jid: string) {
  const c = jobs.get(jid);
  if (!c) return;
  clearTimeout(c.timer);
  clearTimeout(c.done);
  c.el.remove();
  jobs.delete(jid);
}

function renderJob(jid: string, c: JobCard, job: ProductJob) {
  const p = job.product ?? null;
  const failed = job.status === "error";
  const fastIdx = FAST_STEPS.indexOf(job.stage);
  const ms = p?.model_status ?? job.model_status;
  const site = (() => { try { return new URL(job.url).hostname.replace(/^www\./, ""); } catch { return ""; } })();
  let body = "";
  if (failed) body = `<div class="pjob-err">${escapeHtml(job.error ?? "Bu ürün okunamadı.")}</div>`;
  else if (!p) body = `<div class="pbar"><i style="width:${fastIdx >= 0 ? 14 + fastIdx * 22 : 6}%"></i></div><div class="pjob-stage">${escapeHtml(job.stage || "Sırada")}</div>`;
  else if (modelReady(p)) body = `<div class="pjob-ok">${icon("check")} 3D model hazır · gerçek ölçüsünde odada</div>`;
  else if (ms === "running" || ms === "queued" || !ms) body = `<div class="pbar indet"><i></i></div><div class="pjob-stage">Gerçek ölçülerde 3D model hazırlanıyor (birkaç dakika sürebilir). Hazır olunca odaya kendiliğinden gelecek.</div>`;
  else if (ms === "quota" || ms === "failed") body = `<div class="pjob-err">3D model şu an oluşturulamadı. ${escapeHtml(p.model_note ?? "")}</div>`;
  c.el.className = "pjob" + (failed ? " err" : "");
  c.el.innerHTML = `
    <div class="pjob-top">
      ${p?.thumb ? `<img class="pthumb" src="${escapeHtml(p.thumb)}" alt="">` : '<div class="pthumb empty"></div>'}
      <div><b>${escapeHtml(p?.name ?? "Ürün bilgileri alınıyor")}</b>
        <small>${escapeHtml([p?.site ?? site, p ? price(p) : "", p ? dimsTxt(p.size_m) : ""].filter(Boolean).join(" · "))}</small></div>
      <button class="icon-btn sm x" aria-label="Kapat">${icon("x")}</button>
    </div>
    ${body}
    ${p ? `<div class="pjob-actions"><button class="btn outline detail">Ölçüler ve bilgi</button>${
      failed ? "" : modelReady(p) ? '<button class="btn ghost-btn add">Tekrar ekle</button>'
      : ms === "quota" || ms === "failed" ? '<button class="btn ghost-btn retry">Tekrar dene</button><button class="btn ghost-btn proxy">Basit modelle ekle</button>' : ""}</div>` : ""}`;
  c.el.querySelector<HTMLButtonElement>(".x")!.onclick = () => closeJob(jid);
  if (p) {
    c.el.querySelector<HTMLButtonElement>(".detail")!.onclick = () => openProduct(p.id);
    const cur = () => catalog.find((x) => x.id === p.id) ?? p;
    const add = c.el.querySelector<HTMLButtonElement>(".add");
    if (add) add.onclick = () => addProduct(cur());
    const proxy = c.el.querySelector<HTMLButtonElement>(".proxy");
    if (proxy) proxy.onclick = () => addProduct(cur(), { allowProxy: true });
    const retry = c.el.querySelector<HTMLButtonElement>(".retry");
    if (retry) retry.onclick = async () => {
      try {
        closeJob(jid);
        trackProductJob((await regenerateProduct(p.id)).job);
      } catch (e) { toast((e as Error).message); }
    };
  }
}

/** Follows a product job: card in the panel, product into the room as soon as it is usable, 3D model swapped in later. */
function trackProductJob(jid: string, autoAdd = true) {
  let c = jobs.get(jid);
  if (!c) {
    const el = document.createElement("div");
    $("link-jobs").prepend(el);
    c = { el, added: false, autoAdd };
    jobs.set(jid, c);
  }
  const card = c;
  let fails = 0;
  const tick = async () => {
    let st: ProductJob;
    try {
      st = await productJob(jid);
      fails = 0;
    } catch {
      if (++fails <= 20) card.timer = window.setTimeout(tick, 2000);
      return;
    }
    if (!jobs.has(jid)) return;
    renderJob(jid, card, st);
    const p = st.product ?? null;
    if (p && (st.status === "ready" || st.status === "done")) {
      const known = catalog.find((x) => x.id === p.id);
      const modelChanged = !known || known.model !== p.model;
      upsertCatalog(p);
      const placed = stage.placed.filter((x) => x.product.id === p.id);
      if (modelReady(p)) {
        if (placed.length) {
          // already in the room (e.g. a regenerated model): swap in place
          if (modelChanged || placed.some((x) => x.product.model !== p.model)) {
            await swapPlaced(p);
            if (card.added) toast(`${p.name.slice(0, 48)}: yeni 3D model odada yerine geçti.`, 5000);
          }
          card.added = true;
        } else if (!card.added) {
          card.added = true;
          if (card.autoAdd && stage.room) {
            await addProduct(p);
            toast(`${p.name.slice(0, 48)} gerçek ölçüsünde hazır. ${canHover ? "Yerleştirmek istediğin yere tıkla." : "Sürükleyerek yerleştir."}`, 6000);
          } else if (card.autoAdd) {
            toast(`${p.name.slice(0, 48)} ürünlerine eklendi. Bir oda açınca yerleştirebilirsin.`, 6000);
          }
        }
        if (!card.done) card.done = window.setTimeout(() => closeJob(jid), 9000);
      }
    }
    const active = st.status === "queued" || st.status === "running" || st.status === "ready" || st.model_status === "queued" || st.model_status === "running";
    if (active && st.status !== "error") card.timer = window.setTimeout(tick, st.status === "ready" ? 1500 : 700);
  };
  void tick();
}

$("link-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = $<HTMLInputElement>("link-url");
  const url = inp.value.trim();
  if (!url) return inp.focus();
  if (!/^(https?:\/\/)?[^\s/]+\.[^\s]+/.test(url)) return toast("Bu bir ürün linkine benzemiyor. Ürün sayfasının adresini kopyalayıp yapıştır.");
  if (!hasServer) return toast("Linkten ürün eklemek için işlem sunucusu çalışmalı.");
  const btn = $<HTMLButtonElement>("link-go");
  btn.disabled = true;
  try {
    trackProductJob(await productFromUrl(url));
    inp.value = "";
    inp.blur();
  } catch (err) {
    toast((err as Error).message);
  } finally {
    btn.disabled = false;
  }
});
$<HTMLInputElement>("link-url").addEventListener("paste", () => {
  setTimeout(() => {
    const v = $<HTMLInputElement>("link-url").value.trim();
    if (/^https?:\/\/\S+\.\S+/.test(v)) $("link-form").dispatchEvent(new Event("submit", { cancelable: true }));
  }, 0);
});

// ------------------------------------------------------------------ product detail

const productDlg = $<HTMLDialogElement>("product-dlg");
let openPid: string | null = null;
productDlg.addEventListener("close", () => (openPid = null));
productDlg.addEventListener("click", (e) => { if (e.target === productDlg) productDlg.close(); });

function openProduct(pid: string) {
  const p = catalog.find((c) => c.id === pid) ?? stage.placed.find((x) => x.product.id === pid)?.product;
  if (!p) return;
  openPid = p.id;
  renderProduct(p);
  if (!productDlg.open) productDlg.showModal();
}

function renderProduct(p: Product) {
  const linked = p.source === "url";
  const est = p.dims?.estimated ?? {};
  const [w, h, d] = p.size_m;
  const v = (m: number) => (m ? Math.round(m * 1000) / 10 : "");
  const estNames: Record<string, string> = { width: "genişlik", height: "yükseklik", depth: "derinlik" };
  const estTxt = Object.keys(est).map((k) => estNames[k] ?? k);
  const ms = p.model_status;
  let status = "";
  if (linked) {
    if (ms === "done") status = `<span class="ok">${p.stage === "retailer" ? "Satıcının kendi 3D modeli" : "Gerçek 3D model"}</span>`;
    else if (ms === "running" || ms === "queued") status = "<span>Gerçek ölçülerde 3D model hazırlanıyor. Hazır olunca odaya ekleyebilirsin.</span>";
    else if (ms === "quota" || ms === "failed") status = `<span class="warn">${escapeHtml(p.model_note || "3D model üretilemedi.")}</span>`;
  }
  const inRoom = stage.placed.some((x) => x.product.id === p.id);
  $("product-body").innerHTML = `
    <div class="pd">
      <div class="pd-img"><img alt=""></div>
      <div class="pd-body">
        <div class="pd-top">
          <div><div class="pd-site">${escapeHtml(linked ? p.site ?? "Mağaza" : p.custom ? "Kendi modelin" : p.category)}</div>
            <h2>${escapeHtml(p.name)}</h2></div>
          <button class="icon-btn close" aria-label="Kapat">${icon("x")}</button>
        </div>
        ${p.price_try ? `<div class="pd-price">${price(p)}</div>` : ""}
        ${p.custom ? "" : `<div class="pd-dims">
          <div class="pd-dims-head"><span>Ölçüler</span>${linked ? '<button class="link-btn apply" hidden>Kaydet</button>' : ""}</div>
          <div class="dims-edit">
            <label>Genişlik (cm)<input data-k="0" type="number" min="1" max="800" step="0.5" value="${v(w)}" class="${est.width ? "est" : ""}" ${linked ? "" : "readonly"}></label>
            <label>Derinlik (cm)<input data-k="2" type="number" min="1" max="800" step="0.5" value="${v(d)}" class="${est.depth ? "est" : ""}" ${linked ? "" : "readonly"}></label>
            <label>Yükseklik (cm)<input data-k="1" type="number" min="1" max="800" step="0.5" value="${v(h)}" class="${est.height ? "est" : ""}" ${linked ? "" : "readonly"}></label>
          </div>
          ${estTxt.length ? `<div class="dims-note">Sitede ${estTxt.join(", ")} bulunamadı, tahmin edildi. Biliyorsan düzelt, model hemen yeniden boyutlanır.</div>` : ""}
        </div>`}
        ${status ? `<div class="pd-status">${status}${ms === "quota" || ms === "failed" ? '<button class="link-btn retry">Yeniden dene</button>' : ""}</div>` : ""}
        <div class="pd-actions">
          ${modelReady(p) ? `<button class="btn primary add">${icon("plus")}${inRoom ? "Bir tane daha ekle" : "Odaya ekle"}</button>`
            : modelPending(p) ? `<button class="btn primary add" disabled>3D model hazırlanıyor…</button>`
            : `<button class="btn primary add proxy">${icon("plus")}Basit modelle ekle</button>`}
          ${linked && p.source_url ? `<a class="btn outline" href="${escapeHtml(p.source_url)}" target="_blank" rel="noopener">${icon("ext")}Mağazada gör</a>` : ""}
          ${p.custom ? "" : `<a class="btn outline" href="/ar.html?p=${encodeURIComponent(p.id)}" target="_blank" title="Telefonda canlı AR">${icon("phone")}AR</a>`}
        </div>
        ${linked ? '<button class="link-btn danger-text del">Ürünü listeden sil</button>' : ""}
      </div>
    </div>`;
  const body = $("product-body");
  fillImg(body.querySelector("img")!, p);
  body.querySelector<HTMLButtonElement>(".close")!.onclick = () => productDlg.close();
  body.querySelector<HTMLButtonElement>(".add")!.onclick = (e) => {
    productDlg.close();
    void addProduct(catalog.find((x) => x.id === p.id) ?? p, { allowProxy: (e.currentTarget as HTMLElement).classList.contains("proxy") });
  };
  body.querySelector<HTMLButtonElement>(".del")?.addEventListener("click", async () => {
    if (!confirm(`"${p.name}" silinsin mi?`)) return;
    for (const q of stage.placed.filter((q) => q.product.id === p.id)) stage.remove(q);
    await deleteProduct(p.id).catch(() => {});
    catalog = catalog.filter((x) => x.id !== p.id);
    renderCatalog();
    productDlg.close();
    toast("Ürün silindi.");
  });
  body.querySelector<HTMLButtonElement>(".retry")?.addEventListener("click", async (e) => {
    const b = e.currentTarget as HTMLButtonElement;
    b.disabled = true;
    try {
      trackProductJob((await regenerateProduct(p.id)).job, false);
      toast("3D model yeniden hazırlanıyor.");
    } catch (err) {
      toast((err as Error).message);
      b.disabled = false;
    }
  });
  if (!linked) return;
  const inputs = [...body.querySelectorAll<HTMLInputElement>(".dims-edit input")];
  const apply = body.querySelector<HTMLButtonElement>(".apply")!;
  inputs.forEach((i) => {
    i.oninput = () => (apply.hidden = false);
    i.onkeydown = (e) => { if (e.key === "Enter") apply.click(); };
  });
  apply.onclick = async () => {
    const vals = [0, 1, 2].map((k) => Number(inputs.find((i) => i.dataset.k === String(k))!.value));
    if (vals.some((x) => !(x >= 1 && x <= 800))) return toast("Ölçüler 1 ile 800 cm arasında olmalı.");
    apply.disabled = true;
    try {
      const np = await patchProduct(p.id, { size_cm: vals });
      upsertCatalog(np);
      await swapPlaced(np);
      toast(`Ölçüler güncellendi: ${vals[0]} × ${vals[2]} × ${vals[1]} cm.`);
    } catch (err) {
      toast((err as Error).message);
      apply.disabled = false;
    }
  };
}

// ------------------------------------------------------------------ selected product toolbar

const wrapDeg = (r: number) => Math.round((((-r * 180) / Math.PI + 540) % 360) - 180);  // clockwise on screen
function syncSelBar(p: Placed | null) {
  $("sel-bar").hidden = !p || !!stage.carrying;
  document.body.classList.toggle("has-sel", !$("sel-bar").hidden);
  if (!p) return;
  $("sel-name").textContent = p.product.name;
  $("sel-dims").textContent = `${dimsTxt(p.size)}${p.root.position.y > 0.01 ? ` · ${fmt(p.root.position.y)} yukarıda` : ""}`;
  const deg = wrapDeg(p.root.rotation.y);
  $("sel-rot-out").textContent = `${deg}°`;
  $("dial-arrow").style.transform = `rotate(${deg}deg)`;
  const ar = $<HTMLAnchorElement>("sel-ar");
  ar.hidden = !!p.product.custom;
  ar.href = `/ar.html?p=${encodeURIComponent(p.product.id)}`;
  $("sel-scale-row").hidden = !p.product.custom;
  if (p.product.custom) {
    $<HTMLInputElement>("sel-scale").value = String(p.modelScale);
    $("sel-scale-out").textContent = `${p.modelScale.toFixed(2)}×`;
  }
}
let selThumbFor = "";
stage.addEventListener("select", (e) => {
  const p = (e as CustomEvent<Placed | null>).detail;
  if (p && selThumbFor !== p.product.id + p.product.model) {
    selThumbFor = p.product.id + p.product.model;
    fillImg($<HTMLImageElement>("sel-thumb"), p.product);
  }
  syncSelBar(p);
  renderInRoom();
});
stage.addEventListener("selection-moved", (e) => syncSelBar((e as CustomEvent<Placed | null>).detail));
stage.addEventListener("carry", () => syncSelBar(stage.selected));
$("sel-close").onclick = () => stage.select(null);
$("sel-detail").onclick = () => stage.selected && openProduct(stage.selected.product.id);

// rotation dial: drag around it to turn the product (magnetic every 45°)
{
  const dial = $("dial");
  let st: { cx: number; cy: number; a0: number; ry0: number } | null = null;
  const ang = (e: PointerEvent) => Math.atan2(e.clientX - st!.cx, -(e.clientY - st!.cy));
  dial.addEventListener("pointerdown", (e) => {
    const p = stage.selected;
    if (!p) return;
    const r = dial.querySelector(".dial-face")!.getBoundingClientRect();
    st = { cx: r.left + r.width / 2, cy: r.top + r.height / 2, a0: 0, ry0: p.root.rotation.y };
    st.a0 = ang(e);
    dial.setPointerCapture(e.pointerId);
  });
  dial.addEventListener("pointermove", (e) => {
    if (!st || !stage.selected) return;
    let deg = ((-(st.ry0) + (ang(e) - st.a0)) * 180) / Math.PI;  // clockwise degrees
    const near = Math.round(deg / 45) * 45;
    if (Math.abs(deg - near) < 5) deg = near;
    stage.setRotation(stage.selected, (-deg * Math.PI) / 180, false);
  });
  const end = () => {
    if (st) stage.saveLayout();
    st = null;
  };
  dial.addEventListener("pointerup", end);
  dial.addEventListener("pointercancel", end);
}

const scaleInput = $<HTMLInputElement>("sel-scale");
scaleInput.addEventListener("input", () => {
  const f = Number(scaleInput.value);
  stage.setProductScale(stage.selected, f, false);
  $("sel-scale-out").textContent = `${f.toFixed(2)}×`;
  syncSelBar(stage.selected);
});
scaleInput.addEventListener("change", () => { stage.saveLayout(); scaleInput.blur(); });

$("rot-left").onclick = () => stage.rotateSelected(15);
$("rot-right").onclick = () => stage.rotateSelected(-15);
$("up").onclick = () => stage.nudgeHeight(0.05);
$("down").onclick = () => stage.nudgeHeight(-0.05);
function dropSelected() {
  const y = stage.dropToSurface();
  if (y === null) return;
  toast(y > 0 ? `Altındaki yüzeye oturtuldu (${fmt(y)} yükseklikte).` : "Zemine oturtuldu.");
}
$("drop").onclick = dropSelected;
function toWall() {
  if (!(stage.physics.ready || stage.physics.hasVolume)) return toast("Oda geometrisi henüz yükleniyor.");
  if (!stage.pushToWall()) toast("Arkasında 3 m içinde duvar ya da eşya bulunamadı.");
}
$("to-wall").onclick = toWall;
$("del").onclick = () => stage.selected && stage.remove(stage.selected);
$("dup").onclick = () => stage.duplicate();

let lastNofit: Placed | null = null;
let carried: Placed | null = null;
stage.addEventListener("carry", (e) => {
  const p = (e as CustomEvent<Placed | null>).detail;
  // just put down: select it, so the turn ring and the toolbar are right there
  if (!p && carried && stage.placed.includes(carried)) stage.select(carried);
  carried = p;
  if (p && p === lastNofit) return;
  if (p) toast(`Yerleştirmek istediğin yere tıkla · Q / E ile döndür · Esc ile vazgeç`, 5000);
  else if (!lastNofit) $("toast").hidden = true;
  lastNofit = null;
});
stage.addEventListener("nofit", (e) => {
  const { p, elsewhere } = (e as CustomEvent<{ p: Placed; elsewhere: boolean }>).detail;
  lastNofit = p;
  toast(elsewhere
    ? `${p.product.name} (${dimsTxt(p.size)}) bu fotoğrafta görünen boş alana sığmıyor. Odanın başka bir yerine sığıyor: ${stage.has3d ? "başka fotoğrafa geç ya da 3D görünümde taşı." : "başka fotoğrafa geç."}`
    : `${p.product.name} (${dimsTxt(p.size)}) bu odada boş bir yere sığmıyor. Kırmızı silüeti gezdirip bakabilir, Esc ile vazgeçebilirsin.`, 8000);
});

stage.addEventListener("collisions", (e) => ($<HTMLInputElement>("t-walls").checked = (e as CustomEvent<boolean>).detail));
stage.addEventListener("fit", (e) => {
  const bad = (e as CustomEvent<Placed[]>).detail;
  const names = [...new Set(bad.map((p) => p.product.name))];
  $("fit-badge").hidden = !bad.length;
  $("fit-badge").textContent = bad.length ? `${names.length > 1 ? `${names.length} ürün` : names[0]} duvara ya da eşyaya giriyor` : "";
  const sel = stage.selected;
  $("fit-warn").hidden = !(sel && sel.red) || !!stage.carrying;
  $("fit-warn").textContent = "Bu ürün bir duvara, eşyaya ya da başka bir ürüne giriyor. Taşı, döndür ya da «Duvara» / «Oturt» kullan.";
});
let blockedToast = 0;
stage.addEventListener("drop-refused", (e) => {
  const p = (e as CustomEvent<Placed>).detail;
  blockedToast = performance.now();
  toast(`${p.product.name} buraya sığmıyor (kırmızı çerçeve). Biraz kaydırıp tekrar tıkla ya da Esc ile vazgeç.`, 5000);
});
stage.addEventListener("blocked", () => {
  if (performance.now() - blockedToast < 4000) return;
  blockedToast = performance.now();
  toast("Ürün duvara ya da bir eşyaya çarpıyor. Ayarlar'dan «Gerçekçi yerleşim»i kapatabilirsin.");
});

// undo / redo
const undo = () => stage.undo();
const redo = () => stage.redo();
$("undo").onclick = undo;
$("redo").onclick = redo;
stage.addEventListener("history", () => {
  $<HTMLButtonElement>("undo").disabled = !stage.canUndo();
  $<HTMLButtonElement>("redo").disabled = !stage.canRedo();
});

window.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).closest("input, textarea, select, dialog")) return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); void (e.shiftKey ? redo() : undo()); return; }
  if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); void redo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Delete" || e.key === "Backspace") stage.selected && stage.remove(stage.selected);
  else if (k === "q") stage.rotateSelected(15);
  else if (k === "e") stage.rotateSelected(-15);
  else if (e.key === "PageUp") { e.preventDefault(); stage.nudgeHeight(0.05); }
  else if (e.key === "PageDown") { e.preventDefault(); stage.nudgeHeight(-0.05); }
  else if (k === "g") dropSelected();
  else if (k === "b") stage.selected && toWall();
  else if (k === "d" && stage.mode === "photo") setView(stage.view === "photo" ? "depth" : stage.view === "depth" ? "blend" : "photo");
  else if (k === "h") toggleBeforeAfter();
  else if (e.key === "ArrowRight" && stage.mode === "photo") stage.showPhoto(stage.photoIndex + 1);
  else if (e.key === "ArrowLeft" && stage.mode === "photo") stage.showPhoto(stage.photoIndex - 1);
  else if (e.key === "Escape" && stage.carrying) stage.cancelCarry();
  else if (e.key === "Escape") { stage.select(null); closePopovers(); }
});

// ------------------------------------------------------------------ photo / 3D

function syncModeUI() {
  const d3 = stage.mode === "3d" && stage.has3d;
  if (d3 && erase.on) setErase(false);
  document.body.classList.toggle("mode-3d", d3);
  document.querySelectorAll<HTMLButtonElement>("#mode-seg button").forEach((b) => {
    b.classList.toggle("on", b.dataset.mode === (d3 ? "3d" : "photo"));
    if (b.dataset.mode === "3d") {
      b.disabled = !stage.has3d;
      b.title = stage.has3d ? "Odayı 3D gez" : "Bu oda yalnızca fotoğraf modunda oluşturuldu";
    }
  });
  $("view3d-tools").hidden = !d3;
  $("aifill").hidden = !d3 || !stage.look.hasFill;
  $("aifill").classList.toggle("on", stage.look.fillOn);
  $("markers").classList.toggle("on", stage.markersShown);
  if (d3) syncLook3d();
  markThumb();
  updateLegend();
}
stage.addEventListener("mode", syncModeUI);
document.querySelectorAll<HTMLButtonElement>("#mode-seg button").forEach((b) => (b.onclick = () => {
  if (b.dataset.mode === "3d") {
    if (!stage.has3d) return toast("Bu oda yalnızca fotoğraf modunda oluşturuldu.");
    if (stage.mode !== "3d") {
      stage.setMode("3d");
      stage.frame3d();
    }
  } else if (stage.mode !== "photo") {
    void stage.showPhoto(stage.photoIndex);
  }
}));

$("prev").onclick = () => stage.showPhoto(stage.photoIndex - 1);
$("next").onclick = () => stage.showPhoto(stage.photoIndex + 1);
$("plan").onclick = () => stage.frame3d(true);
$("aifill").onclick = () => {
  stage.look.setFill(!stage.look.fillOn);
  $("aifill").classList.toggle("on", stage.look.fillOn);
  toast(stage.look.fillOn ? "Görünmeyen yüzeyler fotoğraflara göre tamamlandı (tahmini yerler ölçüme katılmaz)." : "Yalnızca fotoğraflardan gelen gerçek veri gösteriliyor.", 4000);
};
$("markers").onclick = () => {
  stage.setMarkersShown(!stage.markersShown);
  $("markers").classList.toggle("on", stage.markersShown);
};
function syncLook3d() {
  const meta = stage.room?.meta;
  $("look3d").querySelector<HTMLElement>('[data-look="splat"]')!.hidden = !meta?.splat;
  $("look3d").querySelectorAll<HTMLElement>("button").forEach((b) => b.classList.toggle("on", b.dataset.look === stage.look.look));
  $("blind-add").hidden = !(stage.look.look === "coverage" && stage.room?.id.startsWith("srv:"));
}
$("blind-add").onclick = () => $("add-photos").click();
$("look3d").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = async () => {
  const l = b.dataset.look as "texture" | "coverage" | "splat";
  busy(true);
  try {
    await stage.setLook(l);
  } finally {
    busy(false);
  }
  const meta = stage.room?.meta;
  if (l === "coverage" && meta?.texture) {
    toast(`Odanın %${Math.round(meta.texture.seen_fraction * 100)}'i fotoğraflarda görünüyor. Turuncu yerleri hiçbir fotoğraf görmedi; o yönlere bakan fotoğraflar ekleyebilirsin.`, 7000);
  }
  syncLook3d();
}));

function setView(v: "photo" | "depth" | "blend") {
  stage.setView(v);
  document.querySelectorAll<HTMLButtonElement>("#view-seg button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  updateLegend();
}
document.querySelectorAll<HTMLButtonElement>("#view-seg button").forEach((b) => (b.onclick = () => setView(b.dataset.view as "photo")));
function updateLegend() {
  const show = stage.view !== "photo" && stage.mode === "photo" && !!stage.room;
  $("legend").hidden = !show;
  const r = show ? stage.depthRangeNow() : null;
  if (!r) return;
  $("lg-near").textContent = `${r[0].toFixed(1)} m`;
  $("lg-far").textContent = `${r[1].toFixed(1)} m`;
}
stage.addEventListener("photo", updateLegend);

const probeEl = $("probe");
$("stage").addEventListener("pointermove", (e) => {
  if (stage.view === "photo" && !stage.measuring) return void (probeEl.hidden = true);
  const r = stage.probe(e);
  if (!r) return void (probeEl.hidden = true);
  probeEl.hidden = false;
  probeEl.style.left = `${r.x}px`;
  probeEl.style.top = `${r.y}px`;
  probeEl.textContent = `${r.dist.toFixed(2)} m uzakta · yerden ${Math.max(0, r.height * 100).toFixed(0)} cm`;
});
$("stage").addEventListener("pointerleave", () => (probeEl.hidden = true));
$("stage").addEventListener("click", (e) => {
  const i = stage.pickMarker(e);
  if (i !== null) stage.showPhoto(i);
});

let hidden = false;
function toggleBeforeAfter() {
  hidden = !hidden;
  stage.setProductsVisible(!hidden);
  const b = $("before-after");
  b.classList.toggle("on", hidden);
  b.innerHTML = icon(hidden ? "eyeoff" : "eye");
  b.title = hidden ? "Ürünleri göster (H)" : "Önce / Sonra (H)";
  if (hidden) toast("Odanın şu anki hâli. Ürünleri geri getirmek için tekrar bas.", 2500);
}
$("before-after").onclick = toggleBeforeAfter;

// light
const lightInputs = { exposure: "l-exp", shadow: "l-shadow", azimuth: "l-az", elevation: "l-el" } as const;
const LIGHT_DEFAULT = { ...stage.light };
for (const [key, id] of Object.entries(lightInputs)) {
  $<HTMLInputElement>(id).addEventListener("input", (e) => {
    stage.setLight({ [key]: Number((e.target as HTMLInputElement).value) });
    localStorage.setItem("oda3d.light", JSON.stringify(stage.light));
  });
}
function syncLightInputs() {
  for (const [key, id] of Object.entries(lightInputs)) $<HTMLInputElement>(id).value = String(stage.light[key as keyof typeof stage.light]);
}
$("l-reset").onclick = () => {
  stage.setLight({ exposure: LIGHT_DEFAULT.exposure, shadow: LIGHT_DEFAULT.shadow }, false);
  stage.resetAutoLight();
  localStorage.removeItem("oda3d.light");
  syncLightInputs();
};
stage.addEventListener("light-auto", () => syncLightInputs());
try {
  const saved = JSON.parse(localStorage.getItem("oda3d.light") ?? "null");
  if (saved) stage.setLight(saved);
} catch { /* ignore */ }
syncLightInputs();

// measure
function toggleMeasure(on = !stage.measuring) {
  stage.setMeasuring(on);
  $("measure").classList.toggle("on", on);
  $("measure-box").hidden = !on;
  $("measure-out").textContent = "İki noktaya dokun";
}
$("measure").onclick = () => {
  const on = !stage.measuring;
  closePopovers(on ? "measure-box" : undefined);
  toggleMeasure(on);
};
$("measure-close").onclick = () => toggleMeasure(false);
stage.addEventListener("measure", (e) => {
  const d = (e as CustomEvent<number | null>).detail;
  $("measure-out").textContent = d ? `${(d * 100).toFixed(1)} cm` : "İkinci noktaya dokun";
});
$("calibrate").onclick = () => {
  const d = stage.measured();
  const real = parseFloat($<HTMLInputElement>("real-cm").value) / 100;
  if (!d || !(real > 0)) return toast("Önce iki nokta ölç ve gerçek uzunluğu yaz.");
  const s = (stage.scale * real) / d;
  if (s < 0.5 || s > 2) return toast(`Bu düzeltme çok büyük (×${s.toFixed(2)}); ölçümü kontrol et.`);
  stage.setCalibration(s);
  renderInfo(stage.room!);
  updateLegend();
  toast(`Ölçek düzeltildi (×${s.toFixed(3)}).`);
};
$("calib-reset").onclick = () => {
  stage.setCalibration(1);
  renderInfo(stage.room!);
  toast("Ölçek otomatik değere döndü.");
};

$("snapshot").onclick = async () => {
  const blob = await stage.snapshot();
  if (!blob) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `oda3d-${stage.room?.meta.name ?? "oda"}-${stage.mode === "3d" ? "3d" : stage.photoIndex + 1}.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast("Görüntü PNG olarak indirildi.");
};

// ------------------------------------------------------------------ settings drawer

const settingsDlg = $<HTMLDialogElement>("settings-dlg");
$("settings-btn").onclick = () => {
  closePopovers();
  const code = `(()=>{const s=${JSON.stringify(location.origin)};const u=location.href;fetch(s+'/api/products/from-page',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:u,html:document.documentElement.outerHTML})}).then(r=>r.json()).then(j=>{window.open(s+(j.job?'/?product_job='+j.job:'/?product_url='+encodeURIComponent(u)),'oda3d')}).catch(()=>window.open(s+'/?product_url='+encodeURIComponent(u),'oda3d'))})()`;
  $<HTMLAnchorElement>("bookmarklet").href = "javascript:" + encodeURIComponent(code);
  if (hasServer) void refreshProviders();
  settingsDlg.showModal();
};
$("settings-close").onclick = () => settingsDlg.close();
settingsDlg.addEventListener("click", (e) => { if (e.target === settingsDlg) settingsDlg.close(); });
$("bookmarklet").addEventListener("click", (e) => { e.preventDefault(); toast("Bu düğmeyi yer imleri çubuğuna sürükle; ürün sayfasındayken tıkla."); });
$<HTMLInputElement>("t-walls").onchange = (e) => stage.setCollisions((e.target as HTMLInputElement).checked);
$<HTMLInputElement>("t-clear").onchange = (e) => stage.setClearance((e.target as HTMLInputElement).checked);

const KEY_IDS = ["HF_TOKEN", "ODA3D_COLAB_URL", "TRIPO_API_KEY", "MESHY_API_KEY", "FAL_KEY"];
for (const k of KEY_IDS) {
  const i = $<HTMLInputElement>("key-" + k);
  i.dataset.ph = i.placeholder;
}
async function refreshProviders() {
  try {
    const pv = await getProviders();
    $("prov-status").innerHTML = `<b>Şu anki sıra</b><br>${pv.order.length ? pv.order.map((n, i) => `${i + 1}. ${escapeHtml(n)}`).join("<br>") : "—"}`
      + (pv.local ? "" : "<br><small>Bu bilgisayarda üretim için Hunyuan3D-2mini kurulu değil (README).</small>");
    for (const k of KEY_IDS) {
      const i = $<HTMLInputElement>("key-" + k);
      i.value = "";
      i.placeholder = pv.keys[k] ? "Kayıtlı ✓ (silmek için - yaz)" : i.dataset.ph ?? "";
    }
  } catch {
    $("prov-status").textContent = "Sunucuya ulaşılamadı.";
  }
}
$("prov-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body: Record<string, string> = {};
  for (const k of KEY_IDS) {
    const v = $<HTMLInputElement>("key-" + k).value.trim();
    if (v) body[k] = v === "-" ? "" : v;
  }
  try {
    await saveProviderKeys(body);
    await refreshProviders();
    toast("Kaydedildi.");
  } catch (err) {
    toast((err as Error).message);
  }
});

// mobile: product sheet
$("shop-toggle").onclick = () => document.body.classList.toggle("shop-open");
$("fab-shop").onclick = () => document.body.classList.add("shop-open");
document.addEventListener("pointerdown", (e) => {  // tap outside the sheet closes it
  if (document.body.classList.contains("shop-open") && !(e.target as HTMLElement).closest(".shop, #shop-toggle, #fab-shop, dialog")) {
    document.body.classList.remove("shop-open");
  }
});

// ------------------------------------------------------------------ removing a real object from the room

const erase = {
  on: false, view: 0, points: [] as number[][], labels: [] as number[], options: [] as SegOption[], idx: -1,
  label: 1, busy: false, req: 0, stroke: null as number[][] | null,
};
const slugOf = () => (stage.room?.id.startsWith("srv:") ? stage.room.id.slice(4) : null);

function placeEraseOverlay() {
  const b = stage.photoBox();
  for (const id of ["erase-ov", "erase-pts", "erase-draw"]) {
    Object.assign($(id).style, { left: `${b.left}px`, top: `${b.top}px`, width: `${b.width}px`, height: `${b.height}px` });
  }
}

function renderErase() {
  const o = erase.idx >= 0 ? erase.options[erase.idx] ?? null : null;
  $("erase-ov").hidden = !o;
  if (o) $<HTMLImageElement>("erase-ov").src = o.overlay;
  const p = stage.room?.meta.photos[erase.view];
  drawStroke(erase.stroke, !o);
  $("erase-pts").hidden = !erase.points.length;
  $("erase-pts").innerHTML = p ? erase.points.map(([x, y], k) =>
    `<i class="${erase.labels[k] ? "pos" : "neg"}" style="left:${(x / p.width) * 100}%;top:${(y / p.height) * 100}%"></i>`).join("") : "";
  placeEraseOverlay();
  const edits = stage.room?.meta.edits?.length ?? 0;
  $("eb-undo").hidden = erase.busy || !!o || !edits;
  $("eb-title").textContent = erase.busy ? "Eşya kaldırılıyor…"
    : o ? (o.size_cm ? `Seçilen eşya · yaklaşık ${o.size_cm[0]} × ${o.size_cm[2]} × ${o.size_cm[1]} cm` : "Seçilen alan")
    : "Kaldırmak istediğin eşyanın etrafını çiz";
  if (!erase.busy) {
    $("eb-sub").textContent = o
      ? (o.floor > 0.25 ? "Bu seçim zemine benziyor: eşyanın üstüne tıkla."
        : o.wall > 0.35 ? "Bu seçim duvara benziyor: eşyanın üstüne tıkla."
        : "Yanlışsa yeniden çiz; eksik ya da fazla yeri tıklayarak düzelt (Ekle / Çıkar). Hazırsa Kaldır.")
      : "Parmağınla ya da fareyle eşyanın çevresini çiz (üstünü karalamak ya da tıklamak da olur). Eşya bütün fotoğraflardan silinir, yeri boşalır.";
  }
  $<HTMLButtonElement>("eb-go").disabled = erase.busy || !o;
  $<HTMLButtonElement>("eb-clear").disabled = erase.busy || (!erase.points.length && !erase.stroke);
  $<HTMLButtonElement>("eb-smaller").disabled = erase.busy || !o || erase.idx <= 0;
  $<HTMLButtonElement>("eb-bigger").disabled = erase.busy || !o || erase.idx >= erase.options.length - 1;
  $("eb-progress").hidden = !erase.busy;
  $("eb-actions").classList.toggle("busy", erase.busy);
  document.querySelectorAll<HTMLButtonElement>("#eb-mode button").forEach((b) => b.classList.toggle("on", Number(b.dataset.l) === erase.label));
}

function resetSelection() {
  erase.stroke = null;
  erase.points = [];
  erase.labels = [];
  erase.options = [];
  erase.idx = -1;
}

function setErase(on: boolean) {
  if (on && (!slugOf() || stage.mode !== "photo")) {
    toast("Eşya kaldırma fotoğraf modunda ve sunucudaki odalarda çalışır.");
    return;
  }
  if (!on && erase.busy) return;
  erase.on = on;
  resetSelection();
  erase.label = 1;
  erase.view = stage.photoIndex;
  stage.inputLocked = on;
  if (on) {
    stage.cancelCarry();
    stage.select(null);
    closePopovers();
  }
  document.body.classList.toggle("erase-mode", on);
  $("erase-bar").hidden = !on;
  $("erase-btn").classList.toggle("on", on);
  renderErase();
}

async function runSegment(refine = false) {
  const slug = slugOf();
  if (!slug || (!erase.points.length && !erase.stroke)) return;
  const req = ++erase.req;
  $("eb-title").textContent = "Seçiliyor…";
  try {
    const r = await segmentObject(slug, { view: erase.view, points: erase.points, labels: erase.labels, stroke: erase.stroke });
    if (req !== erase.req || !erase.on) return;
    // a refining click keeps the granularity the user chose; a new stroke / first click takes the "whole object"
    const keep = refine && erase.idx >= 0 && r.options.length === erase.options.length;
    erase.options = r.options;
    erase.idx = keep ? Math.min(erase.idx, r.options.length - 1) : r.best;
  } catch (e) {
    toast((e as Error).message);
  }
  renderErase();
}

$("erase-btn").onclick = () => setErase(!erase.on);
$("eb-cancel").onclick = () => setErase(false);
$("eb-clear").onclick = () => { resetSelection(); renderErase(); };
$("eb-smaller").onclick = () => { erase.idx = Math.max(0, erase.idx - 1); renderErase(); };
$("eb-bigger").onclick = () => { erase.idx = Math.min(erase.options.length - 1, erase.idx + 1); renderErase(); };
document.querySelectorAll<HTMLButtonElement>("#eb-mode button").forEach((b) => (b.onclick = () => { erase.label = Number(b.dataset.l); renderErase(); }));
// a press that does not move is a click (refines the selection); a drag is a pen stroke: drawn around the object
// or scribbled over it, a new stroke starts a new selection
let pen: { id: number; pts: number[][]; sx: number; sy: number; moved: boolean } | null = null;
$("stage").addEventListener("pointerdown", (e) => {
  if (!erase.on || erase.busy || (e.pointerType === "mouse" && e.button !== 0)) return;
  if (stage.photoIndex !== erase.view) {  // another photo: start over there
    erase.view = stage.photoIndex;
    resetSelection();
  }
  const px = stage.photoPixel(e);
  if (!px) return;
  e.preventDefault();
  pen = { id: e.pointerId, pts: [[px.x, px.y]], sx: e.clientX, sy: e.clientY, moved: false };
  $("stage").setPointerCapture?.(e.pointerId);
});
$("stage").addEventListener("pointermove", (e) => {
  if (!pen || e.pointerId !== pen.id) return;
  if (!pen.moved && Math.hypot(e.clientX - pen.sx, e.clientY - pen.sy) < 8) return;
  pen.moved = true;
  const px = stage.photoPixel(e) ?? clampPixel(e);
  if (px) pen.pts.push([px.x, px.y]);
  drawStroke(pen.pts, true);
});
const endPen = (e: PointerEvent) => {
  if (!pen || e.pointerId !== pen.id) return;
  const p = pen;
  pen = null;
  if (p.moved && p.pts.length > 3) {
    resetSelection();
    erase.stroke = simplify(p.pts).map(([x, y]) => [Math.round(x), Math.round(y)]);
    renderErase();
    void runSegment(false);
  } else {
    const [x, y] = p.pts[0];
    erase.points.push([Math.round(x), Math.round(y)]);
    erase.labels.push(e.altKey ? 0 : erase.label);
    renderErase();
    void runSegment(erase.points.length + (erase.stroke ? 1 : 0) > 1);
  }
};
$("stage").addEventListener("pointerup", endPen);
$("stage").addEventListener("pointercancel", (e) => { if (pen && e.pointerId === pen.id) { pen = null; renderErase(); } });

/** Pointer outside the photo while drawing: the nearest photo pixel (a ring may pass the photo's edge). */
function clampPixel(e: PointerEvent): { x: number; y: number } | null {
  const p = stage.room?.meta.photos[stage.photoIndex];
  if (!p) return null;
  const r = stage.renderer.domElement.getBoundingClientRect();
  const u = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 0.9999);
  const v = Math.min(Math.max((e.clientY - r.top) / r.height, 0), 0.9999);
  return { x: u * p.width, y: v * p.height };
}

/** Drop points closer than ~4 px to the previous one (a fast hand sends many). */
function simplify(pts: number[][]): number[][] {
  const out = [pts[0]];
  for (const q of pts.slice(1)) {
    const l = out[out.length - 1];
    if (Math.hypot(q[0] - l[0], q[1] - l[1]) >= 4) out.push(q);
  }
  return out.slice(0, 1500);
}

function drawStroke(pts: number[][] | null, show: boolean) {
  const svg = $("erase-draw");
  const p = stage.room?.meta.photos[erase.view];
  svg.style.display = !pts || !show || !p ? "none" : "";  // an <svg> ignores .hidden
  if (!pts || !p) return;
  svg.setAttribute("viewBox", `0 0 ${p.width} ${p.height}`);
  $("erase-line").setAttribute("points", pts.map(([x, y]) => `${x.toFixed(0)},${y.toFixed(0)}`).join(" "));
  placeEraseOverlay();
}
new ResizeObserver(() => { if (erase.on) placeEraseOverlay(); }).observe($("stage"));

/** Friendly progress text from the server's log lines. */
function eraseStage(log: string[], secs: number): string {
  const last = log[log.length - 1] ?? "";
  const t = secs > 5 ? ` (${secs} sn)` : "";
  if (/object seen|candidate volume|no clean mask/.test(last)) return `Eşya diğer fotoğraflarda bulunuyor…${t}`;
  if (/object volume|seen in/.test(last)) return `Eşyanın 3B hacmi çıkarılıyor…${t}`;
  if (/cells under|real pixels/.test(last)) return `Zemin ve duvarlar diğer açılardan tamamlanıyor…${t}`;
  if (/removed in/.test(last)) return "Oda güncelleniyor…";
  return `Eşya kaldırılıyor, bu 1-3 dakika sürebilir…${t}`;
}

$("eb-go").onclick = async () => {
  const slug = slugOf();
  if (!slug || erase.idx < 0) return;
  erase.busy = true;
  renderErase();
  $("eb-sub").textContent = "Eşya bütün fotoğraflarda bulunuyor…";
  const view = erase.view;
  try {
    const jid = (await removeObject(slug, { view, points: erase.points, labels: erase.labels, stroke: erase.stroke, option: erase.idx })).job;
    const t0 = Date.now();
    let st = await editJob(jid);
    while (st.status === "queued" || st.status === "running") {
      await new Promise((r) => setTimeout(r, 1500));
      st = await editJob(jid);
      $("eb-sub").textContent = eraseStage(st.log, Math.round((Date.now() - t0) / 1000));
    }
    if (st.status === "error") throw new Error(st.error ?? "Kaldırılamadı");
    erase.busy = false;
    setErase(false);
    await reopenRoom(slug, view);
    toast("Eşya kaldırıldı. Yeri artık boş: oraya yeni ürün koyabilirsin.", 6000);
  } catch (e) {
    erase.busy = false;
    renderErase();
    toast((e as Error).message, 6000);
  }
};

async function reopenRoom(slug: string, view: number) {
  await openRoom(await loadRoomFromServer(slug));
  if (stage.room && view < stage.room.meta.photos.length) await stage.showPhoto(view);
  markThumb();
  syncUndoErase();
}

function syncUndoErase() {
  const n = stage.room?.meta.edits?.length ?? 0;
  $("undo-erase").hidden = !n || !slugOf();
  $("undo-erase").querySelector("span")!.textContent = n > 1 ? `Kaldırılan son eşyayı geri getir (${n} kaldırıldı)` : "Kaldırılan eşyayı geri getir";
}

async function undoLastErase() {
  const slug = slugOf();
  if (!slug) return;
  busy(true);
  try {
    await undoEdit(slug);
    const view = stage.photoIndex;
    if (erase.on) setErase(false);
    await reopenRoom(slug, view);
    toast("Eşya geri getirildi.");
  } catch (e) {
    toast((e as Error).message);
  } finally {
    busy(false);
  }
}
$("eb-undo").onclick = () => void undoLastErase();
$("undo-erase").onclick = () => void undoLastErase();
document.addEventListener("keydown", (e) => {
  if (!erase.on || (e.target as HTMLElement).closest("input, textarea")) return;
  if (e.key === "Escape") {
    e.stopPropagation();
    setErase(false);
  } else if (e.key === "Enter" && erase.idx >= 0 && !erase.busy) {
    e.stopPropagation();
    $<HTMLButtonElement>("eb-go").click();
  }
}, true);

// ------------------------------------------------------------------ start

(async () => {
  setRoomUI(false);
  try {
    catalog = await loadCatalog();
  } catch (e) {
    toast(`Ürün kataloğu yüklenemedi: ${(e as Error).message}`);
  }
  catalog = [...(await loadServerProducts()), ...catalog];
  $<HTMLInputElement>("link-url").value = "";
  renderCatalog();
  renderInRoom();
  await refreshRooms();
  const params = new URLSearchParams(location.search);
  const pj = params.get("product_job"), pu = params.get("product_url");
  const q = params.get("room") ?? (pj || pu ? localStorage.getItem("oda3d.lastRoom") : null);
  if (q && hasServer) await openServerRoom(q);
  if (pj && hasServer) trackProductJob(pj);
  else if (pu && hasServer) productFromUrl(pu).then((j) => trackProductJob(j)).catch((e) => toast((e as Error).message));
  if (pj || pu) history.replaceState(null, "", currentSlug() ? `?room=${encodeURIComponent(currentSlug())}` : location.pathname);
})();
