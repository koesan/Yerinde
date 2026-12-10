#!/usr/bin/env node
// Adds the zip (or folder) from Colab to public/rooms/<slug>/ and updates the room list.
//   npm run add-room -- ~/İndirilenler/salon.zip
//   npm run add-room -- ~/İndirilenler/salon.zip "Living room"
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { unzipSync } from "fflate";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const roomsDir = join(root, "public", "rooms");
const [input, nameArg] = process.argv.slice(2);
if (!input) {
  console.error("Usage: npm run add-room -- <oda.zip | folder> [display name]");
  process.exit(1);
}

const slugify = (s) =>
  s
    .toLocaleLowerCase("tr")
    .replace(/ı/g, "i").replace(/ğ/g, "g").replace(/ü/g, "u").replace(/ş/g, "s").replace(/ö/g, "o").replace(/ç/g, "c")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "") || "oda";

const src = resolve(input);
let files; // Map<relativePath, Uint8Array>
if (statSync(src).isDirectory()) {
  files = null;
} else {
  files = new Map(Object.entries(unzipSync(new Uint8Array(readFileSync(src)))));
}

// read scene.json
let metaText;
if (files) {
  const key = [...files.keys()].find((k) => k === "scene.json" || k.endsWith("/scene.json"));
  if (!key) throw new Error("scene.json is not in the zip");
  metaText = new TextDecoder().decode(files.get(key));
} else {
  metaText = readFileSync(join(src, "scene.json"), "utf8");
}
const meta = JSON.parse(metaText);
if (meta.format !== "oda3d-room") throw new Error("This is not an oda3d room package");

const name = nameArg || meta.name || basename(src).replace(/\.zip$/i, "");
let slug = slugify(name);
const dest = join(roomsDir, slug);
if (existsSync(dest)) rmSync(dest, { recursive: true });
mkdirSync(dest, { recursive: true });

if (files) {
  // the zip may contain a top folder: strip the folder that holds scene.json
  const sceneKey = [...files.keys()].find((k) => k === "scene.json" || k.endsWith("/scene.json"));
  const prefix = sceneKey.slice(0, sceneKey.length - "scene.json".length);
  for (const [k, v] of files) {
    if (k.endsWith("/") || !k.startsWith(prefix)) continue;
    const out = join(dest, k.slice(prefix.length));
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, v);
  }
} else {
  cpSync(src, dest, { recursive: true });
}

const indexPath = join(roomsDir, "index.json");
const index = existsSync(indexPath) ? JSON.parse(readFileSync(indexPath, "utf8")) : [];
const entry = { id: slug, name, path: `rooms/${slug}/` };
const i = index.findIndex((r) => r.id === slug);
if (i >= 0) index[i] = entry;
else index.push(entry);
writeFileSync(indexPath, JSON.stringify(index, null, 2) + "\n");

console.log(`✓ "${name}" added → public/rooms/${slug}/`);
console.log(`  Open: http://localhost:5173/splat.html?room=${slug}`);
