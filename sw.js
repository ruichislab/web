// sw.js — Service Worker for Ruichis Lab (Network-first with offline cache)
const CACHE_NAME = 'ruichis-lab-v15';

const CORE_ASSETS = [
  '/',
  '/es/',
  '/books/',
  '/libros/',
  '/courses/',
  '/cursos/',
  '/mental-gym/',
  '/gimnasio-mental/',
  '/games/free-online-sudoku.html',
  '/juegos/sudoku-online-gratis.html',
  '/games/free-word-search.html',
  '/juegos/sopas-de-letras-gratis.html',
  '/guides/how-to-play-sudoku.html',
  '/guias/como-jugar-sudoku.html',
  '/guides/offline-brain-training-games.html',
  '/guias/juegos-mentales-sin-internet.html',
  '/games/ruichis-lab-mental-games.html',
  '/juegos/ruichis-lab-juegos-mentales.html',
  '/legal/privacy-policy.html',
  '/legal/politica-de-privacidad.html',
  '/legal/cookies.html',
  '/legal/politica-de-cookies.html',
  '/legal/terms.html',
  '/legal/terminos-y-condiciones.html',
  '/manifest.webmanifest',
  '/assets/icons/icon-192.png',
  '/assets/icons/icon-512.png',
  '/src/estilos/bundle.min.css',
  '/src/js/icons.js',
  '/src/js/catalogo-datos.js',
  '/src/js/enciclopedia-datos.js',
  '/src/js/juegos-mentales.js',
  '/src/js/consent-analytics.js',
  '/src/js/retention.js',
  '/src/js/site.js'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(CORE_ASSETS))
      .then(() => self.skipWaiting())
      .catch(() => {})
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith(
    fetch(event.request, { cache: 'no-cache' })
      .then((response) => {
        if (response && response.status === 200) {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy)).catch(() => {});
        }
        return response;
      })
      .catch(() => caches.match(event.request, { ignoreSearch: true }).then((cached) => cached || caches.match('/')))
  );
});
