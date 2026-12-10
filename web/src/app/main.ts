// "Try it in your room" app: rooms (photos + depth from the server or a zip) and products.
import {
  MAX_UPLOAD_FILES, type Product, type Room, deleteServerRoom, has3dRoom, jobStatus, listServerRooms, loadCatalog,
  loadRoomFromServer, loadRoomFromZip, serverAvailable, uploadRoom,
} from "./data";
import { type Placed, Stage } from "./stage";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const stage = new Stage($("stage"));
let catalog: Product[] = [];
let hasServer = false;
let difixAvail = false;
(window as unknown as { stage: Stage }).stage = stage;  // handy for debugging in the console

// ------------------------------------------------------------------ helpers

function toast(msg: string, ms = 3500) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout((toast as unknown as { h: number }).h);
  (toast as unknown as { h: number }).h = window.setTimeout(() => (t.hidden = true), ms);
}

function busy(on: boolean) {
  $("busy").hidden = !on;
}

function setRoomUI(on: boolean) {
  document.body.classList.toggle("has-room", on);
  $("empty").hidden = on;
}

const fmt = (m: number) => `${(m * 100).toFixed(0)} cm`;
const price = (p: Product) => (p.price_try ? `${p.price_try.toLocaleString("tr-TR")} ₺` : "");

// ------------------------------------------------------------------ rooms

async function refreshRooms(select?: string) {
  const sel = $<HTMLSelectElement>("room-select");
  hasServer = await serverAvailable();
  if (hasServer) {  // Difix3D+ is offered only where the server has it installed
    fetch("/api/health").then((r) => r.json()).then((h) => (difixAvail = !!h.difix)).catch(() => {});
  }
  const note = $("server-note");
  if (!hasServer) {
    note.hidden = false;
    note.innerHTML = "İşlem sunucusu kapalı. Odayı Colab'da oluşturup <b>zip</b> olarak açabilir ya da <code>python -m oda3d.server</code> çalıştırabilirsin.";
    return;
  }
  note.hidden = true;
  const rooms = await listServerRooms();
  sel.innerHTML = `<option value="">— oda seç (${rooms.length}) —</option>` +
    rooms.map((r) => `<option value="${r.slug}">${escapeHtml(r.name)} · ${r.photos} foto · ${r.size_m?.[0]?.toFixed(1)}×${r.size_m?.[2]?.toFixed(1)} m</option>`).join("");
  if (select) sel.value = select;
}

let openToken = 0;
async function openRoom(room: Room) {
  const token = ++openToken;
  busy(true);
  try {
    await stage.setRoom(room);
    if (token !== openToken) return;  // another room was opened meanwhile
    setRoomUI(true);
    syncMode3dButton();
    renderInfo(room);
    renderThumbs(room);
    // restore the saved layout (saved once at the end, so an interrupted restore can't truncate it)
    const items = stage.savedLayout();
    for (const it of items) {
      const p = catalog.find((c) => c.id === it.id);
      if (p) await stage.add(p, it, { save: false, select: false });
      if (token !== openToken) return;
    }
    stage.select(null);
    stage.resetHistory();
    $<HTMLSelectElement>("room-select").value = room.id.startsWith("srv:") ? room.id.slice(4) : "";
    history.replaceState(null, "", room.id.startsWith("srv:") ? `?room=${encodeURIComponent(room.id.slice(4))}` : location.pathname);
  } catch (e) {
    toast(`Oda açılamadı: ${(e as Error).message}`, 6000);
    console.error(e);
  } finally {
    busy(false);
  }
}

function renderInfo(room: Room) {
  const m = room.meta;
  const s = stage.scale;
  const [w, h, d] = m.room.size_m;
  const rows: [string, string][] = [
    ["Oda (tahmini)", `${(w * s).toFixed(2)} × ${(d * s).toFixed(2)} m`],
    ["Tavan", m.room.ceiling_height_m ? `${(m.room.ceiling_height_m * s).toFixed(2)} m` : `${(h * s).toFixed(2)} m`],
    ["Fotoğraf", String(m.photos.length)],
    ["Ölçek", s === 1 ? "otomatik (metrik model)" : `kalibre edildi ×${s.toFixed(3)}`],
    ["İşlem süresi", `${["load", "da3", "align", "mesh", "texture", "splat"].reduce((t, k) => t + (m.timings_s[k] ?? 0), 0).toFixed(1)} sn`],
  ];
  if (!has3dRoom(m)) rows.push(["Mod", "Yalnızca Fotoğraf Modu (3D kapalı)"]);
  if (m.texture) rows.push(["3D doku", `${m.texture.pages}×4K · yüzeyin %${Math.round(m.texture.seen_fraction * 100)}'i görülmüş`]);
  if (m.completion) {
    const ps = m.completion.planes.filter((p) => !p.skipped);
    const f = ps.reduce((a, p) => a + p.filled, 0) / Math.max(1, ps.length);
    rows.push(["AI tamamlama", `${ps.length} yüzey · ortalama %${Math.round(f * 100)} tahmini (LaMa, yerel)`]);
    const o = m.completion.objects;
    if (o?.faces) rows.push(["Eşyalar kapatıldı", `${o.area_m2 ?? "?"} m² eksik yüzey · %${Math.round((o.seen_fraction ?? 0) * 100)}'i fotoğraf pikseli, gerisi en yakın görülen renk`]);
  }
  if (m.splat) rows.push(["Splat", `${(m.splat.count / 1e6).toFixed(2)} M Gaussian`]);
    $("add-photos").hidden = !room.id.startsWith("srv:");
    $("delete-room").hidden = !room.id.startsWith("srv:");
  $("info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  const warn = m.quality.warnings ?? [];
  $("warnings").innerHTML = warn.map((w) => `<li>⚠️ ${escapeHtml(w)}</li>`).join("");
}

function renderThumbs(room: Room) {
  const box = $("thumbs");
  box.innerHTML = "";
  room.meta.photos.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "thumb";
    b.style.backgroundImage = `url("${room.url(p.file)}")`;
    b.title = `Fotoğraf ${i + 1}`;
    b.onclick = () => stage.showPhoto(i);
    box.appendChild(b);
  });
}

stage.addEventListener("photo", (e) => {
  const i = (e as CustomEvent<number>).detail;
  document.querySelectorAll<HTMLElement>(".thumb").forEach((t, k) => t.classList.toggle("on", k === i && stage.mode === "photo"));
});
stage.addEventListener("mode", (e) => {
  const m = (e as CustomEvent<string>).detail;
  $("mode3d").classList.toggle("on", m === "3d");
  document.querySelectorAll<HTMLElement>(".thumb").forEach((t, k) => t.classList.toggle("on", m === "photo" && k === stage.photoIndex));
});
stage.addEventListener("loading", (e) => busy((e as CustomEvent<boolean>).detail));

async function openServerRoom(slug: string) {
  busy(true);
  try {
    const room = await loadRoomFromServer(slug);
    await openRoom(room);
  } catch (e) {
    toast(`Oda sunucudan yüklenemedi: ${(e as Error).message}`, 6000);
    console.error(e);
    busy(false);
  }
}

$("room-select").addEventListener("change", (e) => {
  const slug = (e.target as HTMLSelectElement).value;
  if (slug) void openServerRoom(slug);
});

$("delete-room").onclick = async () => {
  const id = stage.room?.id ?? "";
  if (!id.startsWith("srv:")) return;
  const slug = id.slice(4);
  const name = stage.room?.meta.name ?? slug;
  if (!confirm(`"${name}" odası silinsin mi? (Çöp klasörüne taşınır)`)) return;
  busy(true);
  try {
    await deleteServerRoom(slug);
    stage.clearRoom();
    setRoomUI(false);
    $("delete-room").hidden = true;
    history.replaceState(null, "", location.pathname);
    await refreshRooms();
    toast(`"${name}" silindi.`);
  } catch (e) {
    toast(`Oda silinemedi: ${(e as Error).message}`, 6000);
  } finally {
    busy(false);
  }
};

$("zip-input").addEventListener("change", async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    await openRoom(await loadRoomFromZip(f, f.name));
  } catch (err) {
    toast((err as Error).message, 6000);
  }
  (e.target as HTMLInputElement).value = "";
});

// ------------------------------------------------------------------ upload

const dlg = $<HTMLDialogElement>("upload-dlg");
let addTo: string | null = null;  // server room slug when adding photos to an existing room
function syncUploadOptions() {
  const build3d = $<HTMLInputElement>("room-build-3d").checked;
  const difixInput = $<HTMLInputElement>("room-difix");
  $("room-build-3d-row").hidden = !!addTo;
  $("room-difix-row").hidden = !!addTo || !difixAvail || !build3d;
  difixInput.disabled = !build3d;
  if (!build3d) difixInput.checked = false;
}
function openUpload(target: string | null = null) {
  if (!hasServer) {
    toast("İşlem sunucusu kapalı: önce `python -m oda3d.server` çalıştır (veya Colab'dan zip aç).", 6000);
    return;
  }
  addTo = typeof target === "string" ? target : null;
  $("upload-title").textContent = addTo ? `Odaya fotoğraf ekle: ${stage.room?.meta.name ?? ""}` : "Yeni oda";
  $("upload-add-note").hidden = !addTo;
  $("room-name-row").hidden = $("room-quality-row").hidden = !!addTo;
  if (!addTo) $<HTMLInputElement>("room-build-3d").checked = true;
  syncUploadOptions();
  $<HTMLInputElement>("room-name").required = !addTo;
  $<HTMLButtonElement>("upload-go").textContent = addTo ? "Ekle ve yeniden işle" : "Odayı oluştur";
  $("upload-progress").hidden = true;
  $<HTMLButtonElement>("upload-go").disabled = false;
  dlg.showModal();
}
$("new-room").onclick = () => openUpload();
$("empty-new").onclick = () => openUpload();
$("add-photos").onclick = () => {
  const id = stage.room?.id ?? "";
  if (!id.startsWith("srv:")) return toast("Fotoğraf eklemek için oda sunucuda olmalı (zip'ten açılan odalara eklenemez).");
  openUpload(id.slice(4));
};
$("upload-cancel").onclick = () => dlg.close();

const filesInput = $<HTMLInputElement>("room-files");
async function showEstimate() {
  const fs = [...(filesInput.files ?? [])];
  if (!fs.length) {
    $("drop-text").textContent = "Fotoğrafları / videoyu seç veya buraya sürükle";
    return;
  }
  const info = `${fs.length} dosya seçildi (${(fs.reduce((a, f) => a + f.size, 0) / 1e6).toFixed(1)} MB)`;
  $("drop-text").textContent = info;
  // estimated build time for this many photos (a video ~24 frames) at the chosen quality on this server
  const n = fs.filter((f) => !f.type.startsWith("video/")).length + 24 * fs.filter((f) => f.type.startsWith("video/")).length
    + (addTo ? (stage.room?.meta.photos.length ?? 0) : 0);
  const q = addTo ? "auto" : $<HTMLSelectElement>("room-quality").value;
  try {
    const build3d = addTo ? has3dRoom(stage.room?.meta) : $<HTMLInputElement>("room-build-3d").checked;
    const dfx = !addTo && build3d && $<HTMLInputElement>("room-difix").checked;
    const r = await fetch(`/api/estimate?photos=${n}&quality=${encodeURIComponent(q)}&difix=${dfx}&build_3d=${build3d}`);
    if (r.ok) {
      const e = await r.json();
      $("drop-text").textContent = `${info} · tahmini süre ≈ ${fmtTime(e.total_s)}${e.gpu ? "" : " (ekran kartı yok)"}`;
    }
  } catch { /* estimate is optional */ }
}
filesInput.addEventListener("change", showEstimate);
$("room-quality").addEventListener("change", showEstimate);
$("room-build-3d").addEventListener("change", () => {
  syncUploadOptions();
  void showEstimate();
});
$("room-difix").addEventListener("change", showEstimate);

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = [...(filesInput.files ?? [])];
  if (!files.length) return toast("Önce fotoğraf veya video seç.");
  const existing = addTo ? (stage.room?.meta.photos.length ?? 0) : 0;
  if (existing + files.length > MAX_UPLOAD_FILES) {
    return toast(`En fazla ${MAX_UPLOAD_FILES} dosya yüklenebilir (mevcut: ${existing}, seçili: ${files.length}).`, 6000);
  }
  const images = files.filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name));
  const videos = files.filter((f) => f.type.startsWith("video/"));
  if (!addTo && !videos.length && images.length < 2) return toast("En az 2 fotoğraf gerekli (15–30 önerilir).");
  const name = $<HTMLInputElement>("room-name").value.trim() || "Oda";
  const bar = $("upload-progress").querySelector("i") as HTMLElement;
  const log = $("upload-log");
  $("upload-progress").hidden = false;
  $<HTMLButtonElement>("upload-go").disabled = true;
  log.textContent = "Yükleniyor…";
  try {
    const quality = $<HTMLSelectElement>("room-quality").value;
    const build3d = $<HTMLInputElement>("room-build-3d").checked;
    const job = await uploadRoom(name, files, (f) => (bar.style.width = `${(f * 8).toFixed(0)}%`), quality, addTo,
      build3d && $<HTMLInputElement>("room-difix").checked, build3d);
    bar.style.width = "8%";
    const t0 = performance.now();
    for (;;) {
      await new Promise((r) => setTimeout(r, 1000));
      const st = await jobStatus(job);
      const secs = (performance.now() - t0) / 1000;
      let head = st.status === "queued" ? `Sırada (${st.queue_position})…` : `İşleniyor… ${fmtTime(secs)}`;
      if (st.status === "running" && st.progress !== undefined) {
        const pct = Math.round(st.progress * 100);
        head = `%${pct} · ${STAGE_TR[st.stage ?? ""] ?? "işleniyor"} · geçen ${fmtTime(secs)} · kalan ≈ ${fmtTime(st.eta_s ?? 0)}`
          + ` (toplam ≈ ${fmtTime(st.total_s ?? 0)})`;
        bar.style.width = `${8 + 92 * st.progress}%`;
      }
      log.textContent = [head, ...st.log].join("\n");
      if (st.status === "done" && st.room) {
        bar.style.width = "100%";
        dlg.close();
        await refreshRooms(st.room);
        await openServerRoom(st.room);
        toast(addTo ? `Oda yeni fotoğraflarla yeniden oluşturuldu (${st.seconds} sn).` : `Oda hazır (${st.seconds} sn). Ürün ekleyebilirsin.`);
        break;
      }
      if (st.status === "error") throw new Error(st.error ?? "İşlem başarısız");
    }
  } catch (err) {
    log.textContent += `\n\n❌ ${(err as Error).message}`;
    $<HTMLButtonElement>("upload-go").disabled = false;
  }
});

const STAGE_TR: Record<string, string> = {
  "depth + cameras": "derinlik ve kameralar (DA3)", "depth alignment": "derinlik hizalama",
  "multi-view check": "çok görüş kontrolü", "room mesh": "oda modeli", "gaussian splats": "gaussian splat",
  "pose refinement": "kamera iyileştirme", "solid-space map": "dolu alan haritası",
  "view surface": "kapalı yüzey", "texture": "doku + AI tamamlama", "AI completion": "zemin/duvar AI tamamlama",
  "room ≈": "bitiriliyor",
};
function fmtTime(s: number): string {
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s} sn` : `${Math.floor(s / 60)} dk ${String(s % 60).padStart(2, "0")} sn`;
}

// drag & drop: photos/video -> upload dialog, zip -> open
const main = $("main");
main.addEventListener("dragover", (e) => e.preventDefault());
main.addEventListener("drop", async (e) => {
  e.preventDefault();
  const fs = [...(e.dataTransfer?.files ?? [])];
  const zip = fs.find((f) => f.name.toLowerCase().endsWith(".zip"));
  if (zip) return openRoom(await loadRoomFromZip(zip, zip.name)).catch((err) => toast(err.message));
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

// ------------------------------------------------------------------ products

let category = "";
function renderCatalog() {
  const cats = [...new Set(catalog.map((p) => p.category))];
  $("cats").innerHTML = ["", ...cats].map((c) => `<button class="chip${c === category ? " on" : ""}" data-cat="${escapeHtml(c)}">${c ? escapeHtml(c) : "Tümü"}</button>`).join("");
  $("cats").querySelectorAll<HTMLButtonElement>(".chip").forEach((b) => (b.onclick = () => { category = b.dataset.cat ?? ""; renderCatalog(); }));
  $("catalog").innerHTML = "";
  for (const p of catalog) {
    if (category && p.category !== category) continue;
    const card = document.createElement("div");
    card.className = "card";
    const [w, h, d] = p.size_m;
    card.innerHTML = `
      <div class="card-top"><b>${escapeHtml(p.name)}</b><span>${price(p)}</span></div>
      <div class="dims">${fmt(w)} × ${fmt(d)} × ${fmt(h)}${p.placement === "surface" ? ' · <span class="tag">masa/tezgâh üstü</span>' : ""}</div>
      <div class="row"><button class="accent add">Odaya ekle</button><a class="btn ar" href="/ar.html?p=${encodeURIComponent(p.id)}" target="_blank" title="Canlı AR">AR</a></div>`;
    (card.querySelector(".add") as HTMLButtonElement).onclick = () => addProduct(p);
    $("catalog").appendChild(card);
  }
}

// with a mouse the new product sticks to the pointer until a click puts it down
const canHover = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

async function addProduct(p: Product) {
  if (!stage.room) return toast("Önce bir oda aç.");
  stage.cancelCarry();  // a product that was still being carried is replaced
  busy(true);
  try {
    // not selected at first: selection only when the user clicks the product
    const placed = await stage.add(p, undefined, { save: !canHover, select: false });
    if (placed && canHover) stage.startCarry(placed);
  } catch (e) {
    toast(`Model yüklenemedi: ${(e as Error).message}`);
  } finally {
    busy(false);
  }
}

async function addCustomGlb(f: File) {
  const url = URL.createObjectURL(f);
  const p: Product = { id: "custom-" + f.name, name: f.name.replace(/\.(glb|gltf)$/i, ""), category: "Özel", model: url, size_m: [0, 0, 0], custom: true };
  await addProduct(p);
  toast("Kendi modelin eklendi. Ölçüleri dosyadaki birime (metre) göre gösterilir.");
}

$("glb-input").addEventListener("change", (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) addCustomGlb(f);
  (e.target as HTMLInputElement).value = "";
});

stage.addEventListener("select", (e) => {
  const p = (e as CustomEvent<Placed | null>).detail;
  $("sec-selected").hidden = !p;
  if (!p) return;
  $("sel-name").innerHTML = `<b>${escapeHtml(p.product.name)}</b><br>${fmt(p.size.x)} × ${fmt(p.size.z)} × ${fmt(p.size.y)} <small>(G × D × Y)</small>`;
  const ar = $<HTMLAnchorElement>("sel-ar");
  ar.hidden = !!p.product.custom;
  ar.href = `/ar.html?p=${encodeURIComponent(p.product.id)}`;
  const scaleRow = $("sel-scale-row");
  scaleRow.hidden = !p.product.custom;
  if (p.product.custom) {
    const sc = $<HTMLInputElement>("sel-scale");
    sc.value = String(p.modelScale);
    $("sel-scale-out").textContent = `${p.modelScale.toFixed(2)}×`;
  }
});
// custom GLB scale slider
const scaleInput = $<HTMLInputElement>("sel-scale");
scaleInput.addEventListener("input", () => {
  const f = Number(scaleInput.value);
  stage.setProductScale(stage.selected, f, false);
  $("sel-scale-out").textContent = `${f.toFixed(2)}×`;
  if (stage.selected) {
    const p = stage.selected;
    $("sel-name").innerHTML = `<b>${escapeHtml(p.product.name)}</b><br>${fmt(p.size.x)} × ${fmt(p.size.z)} × ${fmt(p.size.y)} <small>(G × D × Y)</small>`;
  }
});
scaleInput.addEventListener("change", () => { stage.saveLayout(); scaleInput.blur(); });
// keep the rotation slider in sync with the selected product
const rot = $<HTMLInputElement>("sel-rot");
const wrapDeg = (r: number) => Math.round((((r * 180) / Math.PI + 540) % 360) - 180);
stage.addEventListener("selection-moved", (e) => {
  const p = (e as CustomEvent<Placed | null>).detail;
  if (!p || document.activeElement === rot) return;
  rot.value = String(wrapDeg(p.root.rotation.y));
  $("sel-rot-out").textContent = `${rot.value}°`;
});
rot.addEventListener("input", () => {
  if (stage.setRotation(stage.selected, (Number(rot.value) * Math.PI) / 180, false)) $("sel-rot-out").textContent = `${rot.value}°`;
  else if (stage.selected) rot.value = String(wrapDeg(stage.selected.root.rotation.y));
});
rot.addEventListener("change", () => { stage.saveLayout(); rot.blur(); });

$("rot-left").onclick = () => stage.rotateSelected(-15);
$("rot-right").onclick = () => stage.rotateSelected(15);
$("up").onclick = () => stage.nudgeHeight(0.05);
$("down").onclick = () => stage.nudgeHeight(-0.05);
function dropSelected() {
  const y = stage.dropToSurface();
  if (y === null) return;
  toast(y > 0 ? `Altındaki yüzeye oturtuldu (${(y * 100).toFixed(0)} cm yükseklikte).` : "Zemine oturtuldu.");
}
$("drop").onclick = dropSelected;
function toWall() {
  if (!(stage.physics.ready || stage.physics.hasVolume)) return toast("Oda geometrisi henüz yüklenmedi.");
  if (!stage.pushToWall()) toast("Arkasında 3 m içinde duvar/eşya bulunamadı.");
}
$("to-wall").onclick = toWall;
$("del").onclick = () => stage.selected && stage.remove(stage.selected);
$("dup").onclick = () => stage.duplicate();
let lastNofit: Placed | null = null;  // its warning must not be replaced by the carry hint
stage.addEventListener("carry", (e) => {
  const p = (e as CustomEvent<Placed | null>).detail;
  if (p && p === lastNofit) return;
  if (p) toast(`${p.product.name}: fareyle gezdir, yerleştirmek için tıkla · Q/E döndür · Esc iptal`, 6000);
  else if (!lastNofit) $("toast").hidden = true;
  lastNofit = null;
});
stage.addEventListener("nofit", (e) => {
  const { p, elsewhere } = (e as CustomEvent<{ p: Placed; elsewhere: boolean }>).detail;
  lastNofit = p;
  const dims = `${fmt(p.size.x)} × ${fmt(p.size.z)} × ${fmt(p.size.y)}`;
  toast(elsewhere
    ? `${p.product.name} (${dims}) bu fotoğrafta görünen boş alana sığmıyor (kırmızı). Odanın başka bir yerine sığıyor: ${stage.has3d ? "başka fotoğrafa geç ya da 3D/Plan görünümünde taşı." : "başka fotoğrafa geç."}`
    : `🔴 ${p.product.name} (${dims}) bu ODAYA SIĞMIYOR: boş zeminin hiçbir yerine (0° / 90°) girmiyor. Kırmızı silüeti gezdirip bakabilir, Esc ile iptal edebilirsin.`, 8000);
});

// realistic placement toggle (also in Tools) + red-silhouette status
function syncRealistic(on: boolean) {
  $<HTMLInputElement>("t-walls").checked = on;
  const b = $("realistic");
  b.classList.toggle("on", on);
  b.innerHTML = `🧱 Gerçekçi yerleşim: <b>${on ? "Açık" : "Kapalı"}</b>`;
}
$("realistic").onclick = () => stage.setCollisions(!stage.collisions);
stage.addEventListener("collisions", (e) => syncRealistic((e as CustomEvent<boolean>).detail));
stage.addEventListener("fit", (e) => {
  const bad = (e as CustomEvent<Placed[]>).detail;
  const names = [...new Set(bad.map((p) => p.product.name))].join(", ");
  const badge = $("fit-badge");
  badge.hidden = !bad.length;
  badge.textContent = bad.length ? `🔴 Sığmıyor: ${names} — duvara/eşyaya giriyor` : "";
  const sel = stage.selected;
  const w = $("fit-warn");
  w.hidden = !(sel && sel.red);
  w.textContent = sel && sel.red ? "Bu ürün bir duvara, dolaba, eşyaya ya da başka bir ürüne giriyor. Taşı, döndür ya da \"⇥ Duvara yasla\" / \"⤓ Yüzeye oturt\" kullan." : "";
});
let blockedToast = 0;
stage.addEventListener("drop-refused", (e) => {
  const p = (e as CustomEvent<Placed>).detail;
  blockedToast = performance.now();
  toast(`${p.product.name} buraya sığmıyor: bir duvara/eşyaya çarpıyor (kırmızı çerçeve). Biraz kaydırıp tekrar tıkla, Esc ile iptal et ya da «🧱 Gerçekçi yerleşim»i kapat.`, 6000);
});

stage.addEventListener("blocked", () => {
  if (performance.now() - blockedToast < 4000) return;
  blockedToast = performance.now();
  toast("Duvar modu: ürün duvara / eşyaya / başka ürüne çarpıyor. Kapatmak için «🧱 Gerçekçi yerleşim» düğmesi.");
});

// undo / redo
async function undo() { await stage.undo(); }
async function redo() { await stage.redo(); }
$("undo").onclick = undo;
$("redo").onclick = redo;
stage.addEventListener("history", () => {
  $<HTMLButtonElement>("undo").disabled = !stage.canUndo();
  $<HTMLButtonElement>("redo").disabled = !stage.canRedo();
});
$<HTMLInputElement>("t-walls").onchange = (e) => stage.setCollisions((e.target as HTMLInputElement).checked);
$<HTMLInputElement>("t-clear").onchange = (e) => stage.setClearance((e.target as HTMLInputElement).checked);
$("clear-layout").onclick = () => {
  if (!stage.placed.length) return;
  if (!confirm("Odadaki tüm ürünler kaldırılsın mı?")) return;
  // Remove all without per-item commits, then commit once (single undo step)
  [...stage.placed].forEach((p) => stage.remove(p, false));
  stage.saveLayout();
};

window.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).closest("input, textarea, select, dialog")) return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); return e.shiftKey ? redo() : undo(); }
  if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); return redo(); }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Delete" || e.key === "Backspace") stage.selected && stage.remove(stage.selected);
  else if (k === "q") stage.rotateSelected(-15);
  else if (k === "e") stage.rotateSelected(15);
  else if (e.key === "PageUp") { e.preventDefault(); stage.nudgeHeight(0.05); }
  else if (e.key === "PageDown") { e.preventDefault(); stage.nudgeHeight(-0.05); }
  else if (k === "g") dropSelected();
  else if (k === "b") stage.selected && toWall();
  else if (k === "d") setView(stage.view === "photo" ? "depth" : stage.view === "depth" ? "blend" : "photo");
  else if (k === "h") toggleBeforeAfter();
  else if (e.key === "ArrowRight" && stage.mode === "photo") stage.showPhoto(stage.photoIndex + 1);
  else if (e.key === "ArrowLeft" && stage.mode === "photo") stage.showPhoto(stage.photoIndex - 1);
  else if (e.key === "Escape" && stage.carrying) stage.cancelCarry();
  else if (e.key === "Escape") { stage.select(null); if (stage.measuring) toggleMeasure(false); }
});

// ------------------------------------------------------------------ views & tools

function syncMode3dButton() {
  const btn = $<HTMLButtonElement>("mode3d");
  const has3d = stage.has3d;
  btn.disabled = !has3d;
  btn.title = has3d ? "3D genel bakış" : "Bu oda yalnızca Fotoğraf Modu ile oluşturuldu";
  if (!has3d) {
    btn.classList.remove("on");
    $("plan").hidden = true;
    $("markers").hidden = true;
    $("aifill").hidden = true;
    $("look3d").hidden = true;
    $("blind-add").hidden = true;
  }
}

$("prev").onclick = () => stage.showPhoto(stage.photoIndex - 1);
$("next").onclick = () => stage.showPhoto(stage.photoIndex + 1);
// 3D stays 3D; the photo strip (thumbnails, ‹ ›) or a photo point (ball) goes back to a photo
$("mode3d").onclick = () => {
  if (!stage.has3d) {
    toast("Bu oda yalnızca Fotoğraf Modu ile oluşturuldu.", 3500);
    return;
  }
  if (stage.mode === "3d") {
    toast("3D görünümdesin. Fotoğrafa dönmek için alttaki bir fotoğrafa ya da 3D'deki bir topa tıkla.", 3500);
    return;
  }
  stage.setMode("3d");
  stage.frame3d();
};
$("plan").onclick = () => stage.frame3d(true);
$("aifill").onclick = () => {
  stage.look.setFill(!stage.look.fillOn);
  $("aifill").classList.toggle("on", stage.look.fillOn);
  toast(stage.look.fillOn
    ? "Görünmeyen zemin, duvarlar ve eşyaların eksik yüzleri fotoğraflara göre tamamlandı. Tahmini yerler ölçüm ve yerleşimde kullanılmaz (Kör noktalar görünümünde mor)."
    : "Yapay zekâ tamamlaması kapalı: yalnızca fotoğraflardan gelen gerçek veri.", 4500);
};
$("markers").onclick = () => {
  stage.setMarkersShown(!stage.markersShown);
  $("markers").classList.toggle("on", stage.markersShown);
  toast(stage.markersShown ? "Fotoğraf noktaları açık: bir topa tıklayınca o fotoğrafa geçer." : "Fotoğraf noktaları gizlendi: 3D'de serbestçe gezebilirsin.", 3500);
};

// 3D look: baked photo texture / blind spots / Gaussian splat
function syncLook3d() {
  const meta = stage.room?.meta;
  const seg = $("look3d");
  seg.querySelector<HTMLElement>('[data-look="splat"]')!.hidden = !meta?.splat;
  seg.querySelectorAll<HTMLElement>("button").forEach((b) => b.classList.toggle("on", b.dataset.look === stage.look.look));
  // blind-spot view: the way to fix them right there (re-processes the room with the new photos)
  $("blind-add").hidden = !(stage.look.look === "coverage" && !seg.hidden && stage.room?.id.startsWith("srv:"));
}
$("blind-add").onclick = () => $("add-photos").click();
$("look3d").querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
  b.onclick = async () => {
    const l = b.dataset.look as "texture" | "coverage" | "splat";
    const meta = stage.room?.meta;
    if (l !== "splat" && !meta?.texture) {
      toast("Bu odanın dokusu henüz hazır değil (eski sürümle yapılmış). Sunucu yeniden başlatıldığında arka planda hazırlanır.", 6000);
    }
    busy(true);
    try {
      await stage.setLook(l);
    } finally {
      busy(false);
    }
    if (l === "coverage" && meta?.texture) {
      const seen = Math.round(meta.texture.seen_fraction * 100);
      toast(`Odanın yüzeyinin %${seen}'ini en az bir fotoğraf görüyor. Turuncu zemin ve turuncu görünen delikler hiçbir fotoğrafın görmediği yerler; sarımsı yüzeyleri tek fotoğraf görmüş.${stage.look.hasFill && stage.look.fillOn ? " Mor yerler tahminle tamamlanan zemin, duvar ve eşya yüzleri." : ""} Bu yerlere bakan fotoğrafları \"📷 Bu odaya fotoğraf ekle\" ile ekle.`, 9000);
    }
    syncLook3d();
  };
});
stage.addEventListener("mode", (e) => {
  const m = (e as CustomEvent<string>).detail;
  const d3 = m === "3d" && stage.has3d;
  syncMode3dButton();
  $("plan").hidden = !d3;
  $("markers").hidden = !d3;
  $("aifill").hidden = !d3 || !stage.look.hasFill;
  $("aifill").classList.toggle("on", stage.look.fillOn);
  $("mode3d").classList.toggle("on", d3);
  $("markers").classList.toggle("on", stage.markersShown);
  $("look3d").hidden = !d3;
  if (d3) syncLook3d();
  else $("blind-add").hidden = true;
  $("view-seg").classList.toggle("disabled", m !== "photo");
  updateLegend();
});

// ------------------------------------------------------------------ view: photo / depth / blend

function setView(v: "photo" | "depth" | "blend") {
  stage.setView(v);
  document.querySelectorAll<HTMLButtonElement>("#view-seg button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  updateLegend();
}
document.querySelectorAll<HTMLButtonElement>("#view-seg button").forEach((b) => (b.onclick = () => setView(b.dataset.view as "photo")));
function updateLegend() {
  const show = stage.view !== "photo" && stage.mode === "photo" && !!stage.room;
  $("legend").hidden = !show;
  if (!show) return;
  const r = stage.depthRangeNow();
  if (!r) return;
  $("lg-near").textContent = `yakın ${r[0].toFixed(1)} m`;
  $("lg-far").textContent = `${r[1].toFixed(1)} m uzak`;
}
stage.addEventListener("photo", updateLegend);

// distance / height readout under the pointer (depth views and while measuring)
const probeEl = $("probe");
$("stage").addEventListener("pointermove", (e) => {
  if (stage.view === "photo" && !stage.measuring) return void (probeEl.hidden = true);
  const r = stage.probe(e);
  if (!r) return void (probeEl.hidden = true);
  probeEl.hidden = false;
  probeEl.style.left = `${r.x}px`;
  probeEl.style.top = `${r.y}px`;
  probeEl.textContent = `${r.dist.toFixed(2)} m uzakta · zeminden ${Math.max(0, r.height * 100).toFixed(0)} cm`;
});
$("stage").addEventListener("pointerleave", () => (probeEl.hidden = true));

let hidden = false;
function toggleBeforeAfter() {
  hidden = !hidden;
  stage.setProductsVisible(!hidden);
  $("before-after").classList.toggle("on", hidden);
  if (hidden) toast("Ürünler gizlendi (odanın şu anki hâli). Tekrar bas: ürünlerle.", 2500);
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
$("stage").addEventListener("click", (e) => {
  const i = stage.pickMarker(e);
  if (i !== null) stage.showPhoto(i);
});

function toggleMeasure(on = !stage.measuring) {
  stage.setMeasuring(on);
  $("measure").classList.toggle("on", on);
  $("measure-box").hidden = !on;
  $("measure-out").textContent = "İki noktaya dokun (ör. bir dolabın iki kenarı).";
}
$("measure").onclick = () => toggleMeasure();
stage.addEventListener("measure", (e) => {
  const d = (e as CustomEvent<number | null>).detail;
  $("measure-out").textContent = d ? `Ölçülen: ${(d * 100).toFixed(1)} cm` : "İkinci noktaya dokun.";
});
$("calibrate").onclick = () => {
  const d = stage.measured();
  const real = parseFloat($<HTMLInputElement>("real-cm").value) / 100;
  if (!d || !(real > 0)) return toast("Önce iki nokta ölç ve gerçek uzunluğu yaz.");
  const s = (stage.scale * real) / d;
  if (s < 0.5 || s > 2) return toast("Bu düzeltme çok büyük (×" + s.toFixed(2) + "); ölçümü kontrol et.");
  stage.setCalibration(s);
  renderInfo(stage.room!);
  updateLegend();
  toast(`Ölçek düzeltildi (×${s.toFixed(3)}).`);
};
$("calib-reset").onclick = () => {
  stage.setCalibration(1);
  renderInfo(stage.room!);
};

$("snapshot").onclick = async () => {
  const blob = await stage.snapshot();
  if (!blob) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  const tag = stage.mode === "3d" ? "3d" : String(stage.photoIndex + 1);
  a.download = `oda3d-${stage.room?.meta.name ?? "oda"}-${tag}.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast("Ekran görüntüsü PNG olarak indirildi.");
};

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

// ------------------------------------------------------------------ start

(async () => {
  setRoomUI(false);
  try {
    catalog = await loadCatalog();
    renderCatalog();
  } catch (e) {
    toast(`Ürün kataloğu yüklenemedi: ${(e as Error).message}`);
  }
  await refreshRooms();
  const q = new URLSearchParams(location.search).get("room");
  if (q && hasServer) void openServerRoom(q);
})();
