// Live AR product page (model-viewer: WebXR on Android Chrome, Scene Viewer fallback, Quick Look on iOS).
import "@google/model-viewer/dist/model-viewer.min.js";
import { type Product, loadCatalog, loadServerProducts } from "../app/data";

const $ = (id: string) => document.getElementById(id)!;

(async () => {
  const catalog: Product[] = [...(await loadCatalog()), ...(await loadServerProducts())];
  const id = new URLSearchParams(location.search).get("p") ?? catalog[0]?.id;
  const p = catalog.find((c) => c.id === id) ?? catalog[0];
  if (!p) {
    $("title").textContent = "Ürün bulunamadı";
    return;
  }
  document.title = `${p.name} — Oda3D AR`;
  $("title").textContent = p.name;
  $("price").textContent = p.price_try ? `${p.price_try.toLocaleString("tr-TR")} ₺` : "";
  const [w, h, d] = p.size_m.map((v) => Math.round(v * 100));
  $("dims").innerHTML = `Ölçüler: <b>${w} × ${d} × ${h} cm</b> (G × D × Y) — AR'da gerçek boyutunda gösterilir.`;
  const mv = $("mv") as HTMLElement & { canActivateAR?: boolean };
  mv.setAttribute("src", p.model);
  mv.setAttribute("alt", `${p.name} 3D modeli`);
  mv.addEventListener("load", () => {
    if (mv.canActivateAR === false) $("ar-hint").innerHTML = "Bu cihazda AR desteklenmiyor. Sayfayı <b>ARCore destekli Android</b> (Chrome) veya <b>iPhone</b> (Safari) ile aç.";
  });
  $("others").innerHTML = catalog
    .map((c) => `<a href="?p=${encodeURIComponent(c.id)}" class="${c.id === p.id ? "on" : ""}">${c.name}</a>`)
    .join("");
})();
