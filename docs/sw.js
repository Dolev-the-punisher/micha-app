// Network first, so a new scan always shows; the cached copy keeps the app opening offline.
const CACHE = 'dolev-v6';
self.addEventListener('install', e => { self.skipWaiting(); e.waitUntil(caches.open(CACHE).then(c => c.addAll(['./', 'index.html', 'manifest.webmanifest', 'icon-192.png', 'icon-180.png', 'lw.js', 'micha20.js', 'ownchart.js']))); });
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  e.respondWith(fetch(e.request, {cache: 'no-cache'}).then(r => {
    const copy = r.clone(); caches.open(CACHE).then(c => c.put(u.pathname, copy)); return r;
  }).catch(() => caches.match(u.pathname)));
});

// Notifications from alerts.py (in the private journal repo).
self.addEventListener('push', e => {
  const d = e.data ? e.data.json() : {title: 'מיכה', body: ''};
  e.waitUntil(self.registration.showNotification(d.title, {body: d.body, tag: d.tag, dir: 'rtl', lang: 'he',
    icon: 'icon-192.png', badge: 'icon-192.png', data: {url: d.url || './'}}));
});
self.addEventListener('notificationclick', e => {
  e.notification.close();
  e.waitUntil(clients.matchAll({type: 'window', includeUncontrolled: true}).then(ws => {
    for (const w of ws) if ('focus' in w) return w.focus();
    return clients.openWindow(e.notification.data.url);
  }));
});
