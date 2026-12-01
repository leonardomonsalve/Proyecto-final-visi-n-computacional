/* Service worker: guarda la app y el modelo en el celular para que funcione sin internet. */
const VERSION = 'retie-v3';
const ARCHIVOS = ['./', 'index.html', 'estilos.css', 'retie.js', 'app.js', 'manifest.json', 'config.json',
                  'modelo_retie.onnx', 'icono-192.png', 'icono-512.png',
                  'ort/ort.wasm.min.js', 'ort/ort-wasm-simd-threaded.mjs', 'ort/ort-wasm-simd-threaded.wasm'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(ARCHIVOS)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request)));
});
