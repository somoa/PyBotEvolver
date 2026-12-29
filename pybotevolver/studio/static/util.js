// Small helpers: making elements, talking to the server.
export const $ = id => document.getElementById(id);
export const h = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'class') e.className = v;
    else if (k in e && k !== 'list') e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter(x => x != null && x !== false));
  return e;
};
export const icon = (path, size = 14) => {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  s.setAttribute('viewBox', '0 0 14 14'); s.setAttribute('width', size); s.setAttribute('height', size); s.setAttribute('aria-hidden', 'true');
  p.setAttribute('d', path); s.append(p);
  return s;
};
export const PLAY = 'M3 1.5v11l9-5.5z', PAUSE = 'M3 1.5h3v11H3zM8 1.5h3v11H8z', STOP = 'M2.5 2.5h9v9h-9z';

export async function api(path, method = 'GET', body, signal) {
  let r;
  try {
    r = await fetch('/api/' + path, { method, signal, headers: { 'X-Studio': '1' }, body: body && JSON.stringify(body) });
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw Object.assign(new Error('The server is not answering. Check that “pybotevolver studio” is still running.'), { offline: true });
  }
  const data = await r.json();
  if (!r.ok) throw Object.assign(new Error(data.error), { status: r.status });
  return data;
}
export const store = {
  get: k => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } },
};
export const duration = s => s < 60 ? `${s < 10 ? +s.toFixed(1) : Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
