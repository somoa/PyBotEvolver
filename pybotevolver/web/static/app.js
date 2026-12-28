import { Arena } from './arena.js';
import { Chart, compact } from './chart.js';

const $ = id => document.getElementById(id);
const h = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'class') e.className = v;
    else if (k in e && k !== 'list') e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter(x => x != null && x !== false));
  return e;
};

// ---------------------------------------------------------------- server
const store = { get: k => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } } };
let visitor = store.get('swarm-visitor');
if (!visitor) {
  visitor = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
  store.set('swarm-visitor', visitor);
}
async function api(path, method = 'GET', body) {
  let r;
  try {
    r = await fetch('/api/' + path, { method, headers: { 'X-Visitor': visitor }, body: body && JSON.stringify(body) });
  } catch {
    throw new Error('The server is not answering. Check that “pybotevolver web” is still running.');
  }
  const data = await r.json();
  if (!r.ok) throw Object.assign(new Error(data.error), { status: r.status });
  return data;
}
let noticeKind = null;
function notice(text, kind = 'action') {
  noticeKind = text ? kind : null;
  $('notice').textContent = text || '';
  $('notice').hidden = !text;
}
const guard = fn => async (...a) => { try { notice(''); return await fn(...a); } catch (e) { notice(e.message); } };

// ---------------------------------------------------------------- state
let catalogue;
const setup = { robot: 'basic', task: 'light', method: 'evolution', world: {}, shared: {}, training: {} };
const memory = {};                      // settings of robots, tasks and methods that are not on screen
let runs = [];                          // the visitor's runs, newest first
let comparisons = [];                   // and their comparisons
const details = new Map();              // run id -> {rows, ...} of the runs on the chart
const slots = new Map();                // run id -> colour, fixed while the run is on the chart
let open = null;                        // id of the run being watched, or null for untrained robots
let moment = null, follow = true;       // checkpoint being watched; follow = jump to new ones
let cell = null;                        // [column, row] of the behaviour map being watched, or null for the best
let seed = 1, crowd = null, stopped = 0, blind = 0, axis = 'x', wanted = 0;
const tests = [];
const failing = () => (stopped ? `&stopped=${stopped}` : '') + (blind ? `&blind=${blind}` : '');

const arena = new Arena($('arena'));
const chart = new Chart($('curve'));
const taskOf = id => catalogue.tasks.find(t => t.id === id);
const robotOf = id => catalogue.robots.find(r => r.id === id);
const methodOf = id => catalogue.methods.find(m => m.id === id);
const format = (v, task) => v.toFixed(taskOf(task).score_max ? 2 : 1);
const momentName = (run, row) => run.method === 'evolution' ? `generation ${row.k + 1}` : `${compact(row.x)} steps`;
const runName = r => `${r.number}. ${r.name}`;
// some settings only matter with certain values of others
const applies = (p, values) => Object.entries(p.when || {}).every(([k, allowed]) => allowed.includes(values[k]));
const defaults = params => Object.fromEntries(params.map(p => [p.key, p.default]));

// ---------------------------------------------------------------- setup form
function control(p, values, changed) {
  const id = `set-${p.key}`, value = values[p.key];
  const help = p.help && h('p', { class: 'help', hidden: true, id: id + '-help' }, p.help);
  const why = p.help && h('button', {
    type: 'button', class: 'why', 'aria-label': `About ${p.label}`, 'aria-expanded': 'false', 'aria-controls': id + '-help',
    onclick: () => { help.hidden = !help.hidden; why.setAttribute('aria-expanded', String(!help.hidden)); },
  }, '?');
  const label = h('label', { htmlFor: id }, p.label);
  const set = v => { const old = values[p.key]; values[p.key] = v; changed(old); };
  if (p.type === 'switch') {
    return h('div', { class: 'setting' }, h('div', { class: 'top' }, label, why, h('input', { id, type: 'checkbox', checked: value, onchange: e => set(e.target.checked) })), help);
  }
  if (p.type === 'choice') {
    const pick = h('select', { id, onchange: e => set(p.options[e.target.selectedIndex].value) }, ...p.options.map(o => h('option', { selected: o.value === value }, o.label)));
    return h('div', { class: 'setting' }, h('div', { class: 'top' }, label, why), pick, help);
  }
  if (p.max > 1000) {
    const field = h('input', { id, type: 'number', min: p.min, max: p.max, step: p.step, value, onchange: e => {
      e.target.value = Math.min(p.max, Math.max(p.min, Math.round(+e.target.value) || p.default)); set(+e.target.value); } });
    if (p.key === 'seed') return h('div', { class: 'setting' }, h('div', { class: 'top' }, label, why, field), help);
  }
  const text = v => p.unit === 'thousand steps' ? compact(v * 1000) + ' steps' : p.unit ? `${v} ${p.unit}` : v;
  const out = h('output', {}, text(value));
  const slider = h('input', { id, type: 'range', min: p.min, max: p.max, step: p.step, value, 'aria-valuetext': text(value), oninput: e => {
    out.textContent = text(+e.target.value); e.target.setAttribute('aria-valuetext', text(+e.target.value)); set(+e.target.value); } });
  return h('div', { class: 'setting' }, h('div', { class: 'top' }, label, why, out), slider, help);
}

const unfolded = new Set();            // which "More settings" the visitor has opened
function controls(box, params, values, changed) {
  const make = p => control(p, values, old => changed(p, old)), more = params.filter(p => p.more);
  const fold = more.length && h('details', { class: 'more', open: unfolded.has(box), ontoggle: e => unfolded[e.target.open ? 'add' : 'delete'](box) },
    h('summary', {}, 'More settings'), ...more.map(make));
  $(box).replaceChildren(...params.filter(p => !p.more).map(make), ...(fold ? [fold] : []));
}

const tile = (name, item, checked, pick, disabled = false) =>
  h('label', {}, h('input', { type: 'radio', name, value: item.id, checked, disabled, onchange: () => pick(item.id) }), item.name);

const worldKey = () => `world-${setup.robot}-${setup.task}`;
function change(what, id) {              // another robot or task, with the settings it had before
  memory[worldKey()] = setup.world;
  setup[what] = id;
  if (!taskOf(setup.task).params[setup.robot]) setup.task = catalogue.tasks.find(t => t.params[setup.robot]).id;
  setup.world = memory[worldKey()] || defaults(taskOf(setup.task).params[setup.robot]);
  drawForm(); worldChanged(); refocus(what);
}

function drawForm() {
  const t = taskOf(setup.task), m = methodOf(setup.method);
  $('robots').replaceChildren(...catalogue.robots.map(x => tile('robot', x, x.id === setup.robot, id => change('robot', id))));
  $('robot-about').textContent = robotOf(setup.robot).about;
  $('tasks').replaceChildren(...catalogue.tasks.filter(x => x.params[setup.robot]).map(x => tile('task', x, x.id === t.id, id => change('task', id))));
  $('about').textContent = t.about;
  controls('world', t.params[setup.robot], setup.world, worldChanged);
  $('methods').replaceChildren(...catalogue.methods.map(x => tile('method', x, x.id === m.id, id => {
    memory['training-' + setup.method] = setup.training;
    setup.method = id;
    setup.training = memory['training-' + id] || defaults(methodOf(id).params);
    drawForm(); refocus('method');
  }, x.id === 'rl' && !catalogue.rl)));
  $('method-about').textContent = m.about + (catalogue.rl ? '' : ' Deep RL is off because PyTorch is not installed on the server (pip install torch).');
  // one list with the settings of the method and the shared ones, each saved where it belongs
  const values = new Proxy({}, {
    get: (_, k) => (k in setup.shared ? setup.shared : setup.training)[k],
    set: (_, k, v) => { (k in setup.shared ? setup.shared : setup.training)[k] = v; return true; },
  });
  const all = [...m.params, ...catalogue.shared];
  controls('training', all.filter(p => applies(p, values)), values, (p, old) => {
    if (p.suits) {                         // settings that suit this choice, unless the visitor has changed them
      const usual = (choice, q) => p.suits[choice]?.[q.key] ?? q.default;
      for (const q of all) if (q !== p && values[q.key] === usual(old, q)) values[q.key] = usual(values[p.key], q);
    }
    if (p.key === 'controllers') worldChanged();
    if (all.some(q => q.when && p.key in q.when)) { drawForm(); $(`set-${p.key}`).focus(); }
  });
}
const refocus = name => document.querySelector(`input[name=${name}]:checked`).focus();

let previewTimer;
function worldChanged() {              // the arena shows the new world, with untrained robots
  if (open) leaveRun();
  showIdeas();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(guard(load), 200);
}

$('setup').addEventListener('submit', guard(async e => {
  e.preventDefault();
  const button = e.target.querySelector('.primary');
  button.disabled = true;
  try {
    const run = await api('runs', 'POST', { setup });
    await refreshRuns();
    await openRun(run.id);
    if (innerWidth <= 760) $('stage').scrollIntoView({ behavior: 'smooth' });
  } finally { button.disabled = false; }
}));

// ---------------------------------------------------------------- arena
async function load(keepTime = false) {     // fetch and show what should be on the arena
  clearTimeout(previewTimer);
  const ticket = ++wanted, run = open && details.get(open);
  if (open && moment === null) { describeStage(); return; }
  let data;
  try {
    data = open
      ? await api(`runs/${open}/replay?checkpoint=${moment}&seed=${seed}${crowd ? `&robots=${crowd}` : ''}${cell ? `&cell=${cell}` : ''}${failing()}`)
      : await api('preview', 'POST', { setup, seed });
  } catch (e) { if (ticket === wanted) throw e; return; }
  if (ticket !== wanted) return;            // something newer was asked for meanwhile
  data.task = run ? run.task : setup.task;
  meters = null;                            // this swarm may have other sensors
  arena.show(data, keepTime);
  $('time').max = data.seconds;
  $('crowd').value = data.robots;
  showFailures();
  drawWho();
  describeStage();
}

function describeStage() {
  const run = open && details.get(open);
  $('moment-bar').hidden = !run || !run.rows.length;
  $('crowd-label').hidden = $('failures').hidden = !run;
  showFailures();
  $('test').disabled = !run || moment === null;
  if (!run) {
    $('watching').textContent = 'Untrained robots';
    $('watching-detail').textContent = `${robotOf(setup.robot).name}: ${taskOf(setup.task).name.toLowerCase()}, driven by a random network. Train them to see them improve.`;
    return;
  }
  $('watching').textContent = runName(run);
  const row = run.rows.find(r => r.k === moment);
  if (!row) {
    $('watching-detail').textContent = run.state === 'queued' ? waiting(run) : run.state === 'running' ? 'Training has started. The first result will appear here.' : ended(run);
    return;
  }
  const latest = run.rows.at(-1).k === moment;
  $('watching-detail').textContent = `${cell ? `Network that was ${cellName(run.task)}, from the map` : 'Controller'} after ${momentName(run, row)}${latest && run.state === 'running' ? ', still training' : ''}`;
  $('moment').max = run.rows.length - 1;
  $('moment').value = run.rows.indexOf(row);
  $('moment-label').textContent = run.method === 'evolution' ? 'Generation' : 'Training';
  $('moment').setAttribute('aria-label', 'Moment of the training to watch');
  $('moment-value').textContent = run.method === 'evolution' ? `${row.k + 1} of ${run.rows.length}` : `${compact(row.x)} of ${compact(run.rows.at(-1).x)}`;
  $('latest').disabled = latest;
}

const ICON = { pause: 'M3 2h4v12H3zM9 2h4v12H9z', play: 'M4 2l10 6-10 6z' };
function drawPlay() {
  $('play').innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="${ICON[arena.playing ? 'pause' : 'play']}"/></svg>`;
  $('play').setAttribute('aria-label', arena.playing ? 'Pause' : 'Play');
}
$('play').onclick = () => { arena.playing = !arena.playing; drawPlay(); };
$('time').oninput = e => arena.seek(+e.target.value);
$('rate').onchange = e => { arena.rate = +e.target.value; };

// the flat view, or the 3D one, whose code is only loaded when it is needed
let view = store.get('swarm-view') === '3d' ? '3d' : 'flat', space = null, moved = false;
const showView = guard(async () => {
  const deep = view === '3d';
  if (deep && !space) {
    try {
      const { Arena3D } = await import('./arena3d.js');
      space ||= new Arena3D($('arena3d'), arena);
    } catch {
      view = 'flat'; drawView();
      throw new Error('This browser cannot show the 3D view. It needs WebGL, which may be switched off in its settings.');
    }
    space.onmove = () => { moved = true; drawCamera(); };
  }
  if (deep !== (view === '3d')) return;     // the visitor changed their mind while it loaded
  $('arena').hidden = deep; $('arena3d').hidden = !deep;
  arena.look(deep ? space : null);
  drawCamera();
});
function drawView() {
  $('view').replaceChildren(...[['flat', '2D'], ['3d', '3D']].map(([v, name]) => h('label', {}, h('input', { type: 'radio', name: 'view', value: v, checked: v === view, onchange: () => { view = v; store.set('swarm-view', v); showView(); } }), name)));
}
function drawCamera() {
  const deep = !$('arena3d').hidden;
  $('camera').hidden = !deep;
  $('camera-help').hidden = !deep || moved;    // it has been read once somebody turns the view
  $('follow-label').hidden = arena.selected < 0;
}
$('follow').onchange = e => { space.follow = e.target.checked; arena.draw(); };
$('reset-view').onclick = () => { space.follow = $('follow').checked = false; space.reset(); };
$('layout').onclick = guard(() => { seed = 1 + Math.floor(Math.random() * 1e6); return load(); });
$('crowd').onchange = guard(e => {
  const n = Math.min(40, Math.max(1, Math.round(+e.target.value) || 1));
  e.target.value = n; crowd = n;
  stopped = Math.min(stopped, n); blind = Math.min(blind, n);
  return load();
});
function showFailures() {
  $('stopped').value = stopped; $('blind').value = blind;
  $('failures-key').hidden = !open || !(stopped || blind);
}
const failField = set => guard(e => {
  const robots = crowd || details.get(open).setup.world.robots;
  set(Math.min(robots, Math.max(0, Math.round(+e.target.value) || 0)));
  showFailures();
  return load(true);
});
$('stopped').onchange = failField(n => { stopped = n; });
$('blind').onchange = failField(n => { blind = n; });
let slide;
$('moment').oninput = e => watch(details.get(open).rows[+e.target.value].k, false);
$('latest').onclick = () => watch(details.get(open).rows.at(-1).k, true);
function watch(k, keepFollowing, square = null) {
  moment = k; follow = keepFollowing && !square; cell = square;
  describeStage(); drawChart(); drawMap(); drawNet();
  clearTimeout(slide);
  slide = setTimeout(guard(() => load(true)), 120);
}
chart.onpick = k => watch(k, k === details.get(open).rows.at(-1).k);

arena.onframe = () => {
  const d = arena.data;
  if (document.activeElement !== $('time') || arena.playing) $('time').value = arena.t;
  $('clock').textContent = `${arena.t.toFixed(0)} of ${d.seconds.toFixed(0)} s`;
  $('score').firstElementChild.textContent = format(arena.score(), d.task);
  $('score').lastElementChild.textContent = `${d.score_name} so far`;
  drawInside();
};
arena.onend = () => {                       // between two plays, move on to what was learned meanwhile
  const run = open && details.get(open);
  if (run && follow && run.rows.length && run.rows.at(-1).k !== moment) { moment = run.rows.at(-1).k; drawChart(); drawMap(); drawNet(); guard(load)(); }
};

// ---------------------------------------------------------------- inside a robot
function drawWho() {
  $('who').replaceChildren(h('option', { value: -1 }, 'Choose'), ...Array.from({ length: arena.data.robots }, (_, i) => h('option', { value: i }, `Robot ${i + 1}`)));
  $('who').value = arena.selected;
  meters = null;
}
$('who').onchange = e => arena.select(+e.target.value);
arena.onselect = i => { $('who').value = i; meters = null; drawCamera(); };

let meters = null;
function drawInside() {
  const n = arena.selected;
  if (n < 0) {
    if (meters !== false) { meters = false; $('inside').replaceChildren(h('p', { class: 'empty' }, 'Click a robot in the arena to see what it senses and what it does.')); }
    return;
  }
  const d = arena.data;
  if (!meters) {
    meters = [];
    const meter = (signed, name) => { const bar = h('i'), num = h('span', { class: 'num' }); meters.push([bar, num, signed]); return [h('div', { class: signed ? 'meter two' : 'meter', title: name }, bar), num]; };
    const rows = x => h('div', { class: 'cells' }, ...x.labels.flatMap((name, i) => [h('span', {}, name), ...meter(x.signed[i], name)]));
    const layers = s => {                    // a row for each direction, with a bar for each height
      const out = ['below', 'level', 'above'].map(x => h('span', { class: 'soft' }, x));
      for (let i = 0; i < s.n; i += s.layers) out.push(h('span', {}, s.labels[i].split(' ')[0]), ...s.labels.slice(i, i + s.layers).map(name => meter(false, name)[0]));
      return h('div', { class: 'cells layers' }, h('span'), ...out);
    };
    $('inside').replaceChildren(...[...d.sensors, ...d.actions].map(x => h('div', { class: 'sense' }, h('h3', {}, x.name), x.layers > 1 ? layers(x) : rows(x))));
  }
  const now = arena.inside(n);
  [...now.sensors, ...now.actions].flat().forEach((x, i) => {
    const [bar, num, signed] = meters[i], size = Math.min(1, Math.abs(x)) * (signed ? 50 : 100);
    if (signed) bar.style.left = (x < 0 ? 50 - size : 50) + '%';
    bar.style.width = size + '%'; num.textContent = x.toFixed(2);
  });
}

// ---------------------------------------------------------------- runs
const waiting = r => r.ahead ? `Waiting for ${r.ahead} other run${r.ahead > 1 ? 's' : ''}` : 'Waiting to start';
const ended = r => r.state === 'failed' ? `Failed. ${r.reason}` : r.reason === 'time limit' ? `Stopped at the ${catalogue.max_minutes} minute limit` : r.reason === 'server stopped' ? 'Stopped when the server closed' : r.state === 'stopped' ? 'Stopped' : `Trained in ${Math.round(r.seconds)} s`;
const share = r => !r.last ? 0 : r.method === 'evolution' ? (r.last.k + 1) / r.setup.training.generations : Math.min(1, r.last.x / (r.setup.training.experience * 1000));

function changes(r) {                     // what makes this run different from the default one
  const t = taskOf(r.task), m = methodOf(r.method), out = [];
  for (const [params, values] of [[t.params[r.setup.robot], r.setup.world], [m.params, r.setup.training], [catalogue.shared, r.setup.shared]])
    for (const p of params) {
      const v = values[p.key];
      if (v === p.default || !applies(p, values)) continue;
      const shown = p.type === 'switch' ? (v ? 'on' : 'off') : p.type === 'choice' ? p.options.find(o => o.value === v).label : p.unit === 'thousand steps' ? compact(v * 1000) : `${v}${p.unit ? ' ' + p.unit : ''}`;
      out.push(`${p.label.toLowerCase()}: ${shown.toLowerCase()}`);
    }
  return out.join(', ');
}

async function refreshRuns() {
  const all = await api('runs'), mine = all.filter(r => r.method !== 'comparison');
  comparisons = all.filter(r => r.method === 'comparison');
  const guests = runs.filter(r => !r.mine && !mine.some(m => m.id === r.id)); // opened from a link
  runs = [...mine, ...guests];
  drawRuns(); drawComparisons();
}

let drawn = '';
function drawRuns() {
  const state = JSON.stringify([runs, open, [...slots]]);
  if (state === drawn) return;
  drawn = state;
  const focus = document.activeElement?.dataset?.key;
  $('runs').replaceChildren(...runs.map(r => {
    const busy = r.state === 'running' || r.state === 'queued', diff = changes(r), slot = slots.get(r.id);
    const current = open && details.get(open), same = current && current.task === r.task && r.id !== open;
    return h('li', {},
      h('button', { type: 'button', class: 'run-open', 'data-key': r.id, 'aria-current': String(r.id === open), onclick: guard(() => openRun(r.id)) },
        h('span', {}, slot && h('i', { class: 'key', style: `background:var(--series-${slot})` }), h('b', {}, runName(r))),
        r.last && h('span', { class: 'num' }, format(r.last.score, r.task))),
      diff && h('p', { class: 'soft' }, diff[0].toUpperCase() + diff.slice(1)),
      r.state === 'running' && h('div', { class: 'track' }, h('i', { style: `width:${share(r) * 100}%` })),
      h('p', { class: r.state === 'failed' ? 'failed' : 'soft' }, r.state === 'running' ? `Training, ${Math.round(share(r) * 100)}%` : r.state === 'queued' ? waiting(r) : ended(r)),
      h('div', { class: 'run-actions' },
        same && r.last && h('label', {}, h('input', { type: 'checkbox', 'data-key': 'c' + r.id, checked: slots.has(r.id), disabled: !slots.has(r.id) && slots.size >= 3, onchange: guard(() => compare(r.id)) }), 'Compare'),
        r.mine && busy && h('button', { type: 'button', class: 'link', 'data-key': 's' + r.id, onclick: guard(async () => { await api(`runs/${r.id}/stop`, 'POST'); await refreshRuns(); }) }, 'Stop'),
        h('button', { type: 'button', class: 'link', 'data-key': 'l' + r.id, onclick: guard(e => copyLink(r, e.target)) }, 'Copy link'),
        h('a', { class: 'link', href: `/api/runs/${r.id}/experiment`, download: '' }, 'Download experiment'),
        r.mine && !busy && h('button', { type: 'button', class: 'link', 'data-key': 'd' + r.id, onclick: e => confirmDelete(r, e.target) }, 'Delete')));
  }));
  if (!runs.length) $('runs').append(h('li', { class: 'empty' }, 'Nothing yet. Choose a task and press Train.'));
  if (focus) document.querySelector(`[data-key="${focus}"]`)?.focus();
}

async function copyLink(r, button) {
  const url = `${location.origin}/#run=${r.id}`;
  try { await navigator.clipboard.writeText(url); button.textContent = 'Copied'; setTimeout(() => { button.textContent = 'Copy link'; }, 1500); }
  catch { notice(`Copy this link: ${url}`); }
}
function confirmDelete(r, button) {        // a second press deletes
  if (button.textContent === 'Delete') { button.textContent = 'Press again to delete'; setTimeout(() => { if (button.isConnected) button.textContent = 'Delete'; }, 3000); return; }
  guard(async () => {
    await api(`runs/${r.id}`, 'DELETE');
    details.delete(r.id); slots.delete(r.id);
    if (open === r.id) { leaveRun(); await load(); }
    await refreshRuns(); drawChart();
  })();
}

// ---------------------------------------------------------------- comparisons
let drawnComparisons = '';
function drawComparisons() {
  const state = JSON.stringify(comparisons);
  if (state === drawnComparisons) return;
  drawnComparisons = state;
  const focus = document.activeElement?.dataset?.key;
  $('comparisons-box').hidden = !comparisons.length;
  $('comparisons').replaceChildren(...comparisons.map(c => {
    const busy = c.state === 'running' || c.state === 'queued', total = c.setup.runs * c.setup.methods.length, done = c.last ? c.last.k : 0;
    const status = c.state === 'queued' ? waiting(c) : c.state === 'running' ? `${done} of ${total} runs done` : c.state === 'failed' ? ended(c)
      : c.state === 'done' ? `${total} runs in ${c.seconds < 90 ? `${Math.round(c.seconds)} s` : `${Math.round(c.seconds / 60)} min`}` : `${ended(c)} after ${done} of ${total} runs`;
    const ready = !busy && c.state !== 'failed' && done > 0;
    return h('li', {}, h('b', {}, c.setup.methods.map(m => m.name).join(' vs ')),
      c.state === 'running' && h('div', { class: 'track' }, h('i', { style: `width:${done / total * 100}%` })),
      h('p', { class: c.state === 'failed' ? 'failed' : 'soft' }, status),
      h('div', { class: 'run-actions' },
        ready && h('a', { class: 'link', href: `/api/runs/${c.id}/report`, target: '_blank', rel: 'noopener', 'data-key': 'r' + c.id }, 'Open report'),
        ready && h('a', { class: 'link', href: `/api/runs/${c.id}/files`, download: '', 'data-key': 'f' + c.id }, 'Download charts and tables'),
        busy && h('button', { type: 'button', class: 'link', 'data-key': 's' + c.id, onclick: guard(async () => { await api(`runs/${c.id}/stop`, 'POST'); await refreshRuns(); }) }, 'Stop'),
        !busy && h('button', { type: 'button', class: 'link', 'data-key': 'd' + c.id, onclick: e => confirmDelete(c, e.target) }, 'Delete')));
  }));
  if (focus) document.querySelector(`#comparisons [data-key="${focus}"]`)?.focus();
}
function drawRepeat() {
  const chosen = [...slots.keys()].map(id => details.get(id)).filter(Boolean);
  $('repeat-box').hidden = chosen.length < 2;
  $('repeat-note').textContent = `${chosen.map(runName).join(', ')}. This can take many minutes. It keeps running if you close the page.`
    + (catalogue.max_minutes ? ` After ${catalogue.max_minutes} minutes it stops and reports the runs that are done.` : '');
}
$('repeat').onclick = guard(async () => {
  $('repeat').disabled = true;
  try {
    await api('comparisons', 'POST', { ids: [...slots.keys()], runs: +$('repeat-runs').value, same: $('repeat-same').checked });
    await refreshRuns();
    $('comparisons-box').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } finally { $('repeat').disabled = false; }
});

const freeSlot = () => [1, 2, 3].find(s => ![...slots.values()].includes(s));
async function fetchRun(id) {               // adds the rows that are new since the last time
  const old = details.get(id), since = old ? old.rows.length : 0, r = await api(`runs/${id}?since=${since}`);
  const now = details.get(id);
  if (now && now.rows.length > since) return now;      // another request got there first
  r.rows = (old ? old.rows : []).concat(r.rows);
  r.last = r.rows.at(-1) || null;
  details.set(id, r);
  return r;
}

async function openRun(id) {
  const r = await fetchRun(id);
  if (!runs.some(x => x.id === id)) runs.push(r);
  if (!slots.has(id) || [...slots.keys()].some(k => details.get(k)?.task !== r.task)) {
    for (const k of [...slots.keys()]) if (details.get(k)?.task !== r.task) slots.delete(k);
    if (slots.size >= 3) slots.delete([...slots.keys()].at(-1));
    if (!slots.has(id)) slots.set(id, freeSlot());
  }
  open = id; crowd = null; stopped = blind = 0; cell = null; follow = true; moment = r.last ? r.last.k : null;
  history.replaceState(null, '', '#run=' + id);
  memory[worldKey()] = setup.world; memory['training-' + setup.method] = setup.training;
  Object.assign(setup, structuredClone(r.setup));       // so that "change one thing and train again" is easy
  drawForm(); showIdeas(); drawRuns(); drawChart(); drawMap(); drawNet(); describeStage();
  await load();
}
function leaveRun() {
  open = null; moment = null; crowd = null; stopped = blind = 0; cell = null; slots.clear();
  history.replaceState(null, '', location.pathname);
  drawRuns(); drawChart(); drawMap(); drawNet(); describeStage();
}
async function compare(id) {
  if (slots.has(id)) slots.delete(id);
  else { await fetchRun(id); slots.set(id, freeSlot()); }
  drawRuns(); drawChart();
}

// ---------------------------------------------------------------- learning curve
const BANDS = { evolution: ['population average', ''], rl: ['worst arena', 'best'] };
function drawChart() {
  const run = open && details.get(open), task = run ? run.task : setup.task;
  const shown = [...slots.keys()].map(id => details.get(id)).filter(Boolean);
  chart.set({
    axis, max: taskOf(task).score_max, format: v => format(v, task),
    empty: run ? (run.state === 'failed' ? ended(run) : 'The curve starts after the first round of training.') : 'Train a swarm to see how its score improves.',
    series: shown.map(r => ({ name: runName(r), slot: slots.get(r.id), rows: r.rows, main: r.id === open, marker: moment, band: BANDS[r.method], moment: q => momentName(r, q) })),
  });
  $('curve-note').textContent = !run || !run.rows.length ? '' : shown.length > 1
    ? 'Evolution shows its best network, deep RL the average while exploring. For a fair comparison, use the test or the comparison below.'
    : run.setup.training.selection === 'cma' ? 'The line is the best network of each generation. The shade reaches down to the average, which stays low while CMA-ES tries big changes.'
    : run.setup.training.selection === 'map' ? 'The line is the best network in the behaviour map. The shade reaches down to the average of the map. Both can drop when the whole map is tested again on new layouts.'
    : run.method === 'evolution' ? 'The line is the best network of each generation. The shade reaches down to the population average.'
      : 'The line is the average score while exploring. The shade spans the worst and best arena.';
  $('numbers').hidden = !run || !run.rows.length;
  if (run && $('numbers').open) drawNumbers(run);
  drawRepeat();
}
function drawNumbers(run) {
  const evo = run.method === 'evolution';
  $('numbers').lastElementChild.replaceChildren(h('table', {},
    h('thead', {}, h('tr', {}, h('th', {}, evo ? 'Generation' : 'Steps'), h('th', { class: 'num' }, evo ? 'Best' : 'Average'), h('th', { class: 'num' }, evo ? 'Average' : 'Worst'), !evo && h('th', { class: 'num' }, 'Best'), h('th', { class: 'num' }, 'Seconds'))),
    h('tbody', {}, ...run.rows.map(r => h('tr', {}, h('td', {}, evo ? r.k + 1 : r.x.toLocaleString()), h('td', { class: 'num' }, format(r.score, run.task)), h('td', { class: 'num' }, format(r.low, run.task)), !evo && h('td', { class: 'num' }, format(r.high, run.task)), h('td', { class: 'num' }, r.t.toFixed(1)))))));
}
$('numbers').ontoggle = drawChart;

// ---------------------------------------------------------------- behaviour map
const maps = new Map();                    // "run/checkpoint" -> map, or null when the run has none
const level = (trait, i, n) => (i + 0.5) / n < 1 / 3 ? trait.low : (i + 0.5) / n > 2 / 3 ? trait.high : `medium ${trait.label}`;
const cellName = (task, c = cell, n = 10) => taskOf(task).traits.map((t, d) => level(t, c[d], n)).join(' and ');
async function drawMap() {
  const run = open && details.get(open), key = `${open}/${moment}`;
  if (!run || run.method !== 'evolution' || moment === null) { $('map-box').hidden = true; return; }
  if (!maps.has(key)) {
    let m = null;
    try { m = await api(`runs/${open}/map?checkpoint=${moment}`); } catch (e) { if (e.status !== 404) return; }
    maps.set(key, m);
    if (key !== `${open}/${moment}`) return;       // something newer was asked for meanwhile
  }
  const m = maps.get(key);
  $('map-box').hidden = !m;
  if (!m) return;
  const [across, up] = taskOf(run.task).traits, [nx, ny] = m.bins, scores = m.cells.map(c => c[2]);
  const top = taskOf(run.task).score_max ?? Math.max(...scores, 1), at = new Map(m.cells.map(c => [`${c[0]},${c[1]}`, c[2]]));
  const squares = [];
  for (let y = ny - 1; y >= 0; y--) for (let x = 0; x < nx; x++) {
    const score = at.get(`${x},${y}`);
    if (score === undefined) { squares.push(h('span')); continue; }
    const name = `Score ${format(score, run.task)}: ${cellName(run.task, [x, y], nx)}`;
    squares.push(h('button', { type: 'button', title: name, 'aria-label': name, 'aria-pressed': String(!!cell && cell[0] === x && cell[1] === y),
      'data-key': `m${x},${y}`, style: `--fill:${Math.round(12 + 88 * Math.min(1, Math.max(0, score / top)))}%`, onclick: () => watch(moment, false, [x, y]) }));
  }
  const focus = document.activeElement?.closest('#map') && document.activeElement.dataset.key;
  $('map').replaceChildren(
    h('div', { class: 'up' }, h('span', {}, up.low), h('b', {}, up.label), h('span', {}, up.high)),
    h('div', { class: 'cells', style: `grid-template-columns:repeat(${nx},minmax(0,1fr))` }, ...squares),
    h('div', { class: 'across' }, h('span', {}, across.low), h('b', {}, across.label), h('span', {}, across.high)));
  if (focus) $('map').querySelector(`[data-key="${focus}"]`)?.focus();
  $('map-best').disabled = !cell;
  $('map-note').textContent = `${scores.length} of ${nx * ny} behaviours found by ${momentName(run, run.rows.find(r => r.k === moment))}, with scores from ${format(Math.min(...scores), run.task)} to ${format(Math.max(...scores), run.task)}.`;
}
// ---------------------------------------------------------------- evolved network
const nets = new Map();                    // "run/checkpoint/cell" -> networks
const svg = (tag, props, ...kids) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const [k, v] of Object.entries(props)) e.setAttribute(k, v); e.append(...kids); return e; };
async function drawNet() {
  const run = open && details.get(open), key = `${open}/${moment}/${cell}`;
  if (!run || run.setup.training.selection !== 'neat' || moment === null) { $('net-box').hidden = true; return; }
  if (!nets.has(key)) {
    let n;
    try { n = await api(`runs/${open}/network?checkpoint=${moment}${cell ? `&cell=${cell}` : ''}`); } catch { return; }
    nets.set(key, n.networks);
    if (key !== `${open}/${moment}/${cell}`) return;   // something newer was asked for meanwhile
  }
  const found = nets.get(key), two = found.length > 1;
  $('net-box').hidden = false;
  $('net').replaceChildren(...found.flatMap((n, i) => [two && h('h3', {}, `Controller ${i + 1}`), drawing(n)]).filter(Boolean));
  $('net-note').textContent = found.map((n, i) => `${two ? `Controller ${i + 1}: ` : ''}${n.hidden} hidden neuron${n.hidden === 1 ? '' : 's'} and ${n.links.length} connections.`).join(' ');
}
function drawing(n) {
  const rows = Math.max(...['input', 'output'].map(k => n.neurons.filter(x => x[0] === k).length)) + 1;
  const H = Math.max(170, rows * 17), W = 400, left = 128, right = 74, at = n.neurons.map(([, , x, y]) => [left + x * (W - left - right), 8 + (1 - y) * (H - 16)]);
  const lines = n.links.map(([a, b, w, back]) => {
    const [x1, y1] = at[a], [x2, y2] = at[b], bend = back ? 0.22 : 0;
    const d = a === b ? `M${x1 - 3} ${y1 - 4}c-14 -20 20 -20 6 0` : `M${x1} ${y1}Q${(x1 + x2) / 2 + (y2 - y1) * bend} ${(y1 + y2) / 2 - (x2 - x1) * bend} ${x2} ${y2}`;
    return svg('path', { d, class: w > 0 ? 'more' : 'less', 'stroke-width': (0.5 + 2.5 * Math.min(1, Math.abs(w) / 6)).toFixed(2), ...(back ? { 'stroke-dasharray': '4 3' } : {}) },
      svg('title', {}, `${n.neurons[a][1]} to ${n.neurons[b][1]}: ${w.toFixed(2)}`));
  });
  const dots = n.neurons.flatMap(([kind, label], i) => {
    const [x, y] = at[i], dot = svg('circle', { cx: x, cy: y, r: 5, class: kind }, svg('title', {}, label));
    return kind === 'hidden' ? [dot] : [dot, svg('text', { x: x + (kind === 'output' ? 9 : -9), y: y + 3.5, 'text-anchor': kind === 'output' ? 'start' : 'end' }, label)];
  });
  return svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Network with ${n.hidden} hidden neurons and ${n.links.length} connections` }, ...lines, ...dots);
}

$('map-best').onclick = () => watch(moment, moment === details.get(open).rows.at(-1).k);

// ---------------------------------------------------------------- test
$('test').onclick = guard(async () => {
  const run = details.get(open), row = run.rows.find(r => r.k === moment), robots = crowd || run.setup.world.robots, k = moment, square = cell, failures = failing(), dead = stopped, dark = blind;
  $('test').disabled = true; $('test').textContent = 'Testing';
  try {
    const r = await api(`runs/${run.id}/test?checkpoint=${k}&robots=${robots}${square ? `&cell=${square}` : ''}${failures}`);
    const old = tests.findIndex(t => t.id === run.id && t.k === k && t.robots === robots && t.dead === dead && t.dark === dark && String(t.cell) === String(square));
    if (old >= 0) tests.splice(old, 1);
    tests.unshift({ id: run.id, k, cell: square, task: run.task, robots, dead, dark, name: runName(run), when: momentName(run, row) + (square ? `, ${cellName(run.task, square)}` : ''), ...r });
    drawTests();
  } finally { $('test').textContent = 'Test this controller'; describeStage(); }
});
const broke = t => (t.dead || t.dark ? '; halfway, ' + [t.dead && `${t.dead} stop${t.dead > 1 ? '' : 's'}`, t.dark && `${t.dark} go${t.dark > 1 ? '' : 'es'} blind`].filter(Boolean).join(' and ') : '');
function drawTests() {
  $('tests').replaceChildren(tests.length ? h('table', {},
    h('thead', {}, h('tr', {}, h('th', {}, 'Controller'), h('th', { class: 'num' }, 'Robots'), h('th', { class: 'num' }, 'Average'), h('th', { class: 'num' }, 'Range'))),
    h('tbody', {}, ...tests.slice(0, 12).map(t => h('tr', {}, h('td', {}, t.name, h('br'), h('span', { class: 'soft' }, `after ${t.when}${broke(t)}`)), h('td', { class: 'num' }, t.robots),
      h('td', { class: 'num' }, h('b', {}, format(t.mean, t.task))), h('td', { class: 'num' }, `${format(t.low, t.task)} to ${format(t.high, t.task)}`))))) : '');
}

function showIdeas() {
  const t = taskOf(setup.task);
  $('ideas').replaceChildren(...t.ideas.map(x => h('li', {}, x)));
  $('test-note').textContent = `Scores the controller on ${catalogue.layouts} layouts it never trained on, the same ones for every run. ${t.score}: ${t.scoring[0].toLowerCase()}${t.scoring.slice(1)}`;
}

// ---------------------------------------------------------------- start
async function poll() {
  try {
    if ([...runs, ...comparisons].some(r => r.state === 'running' || r.state === 'queued')) await refreshRuns();
    let news = false;
    for (const id of slots.keys()) {
      const before = details.get(id);
      if (before.state !== 'running' && before.state !== 'queued') continue;
      const r = await fetchRun(id);
      if (r.rows.length !== before.rows.length || r.state !== before.state) news = true;
      // training is over: show the final controller instead of waiting for the end of the replay
      if (id === open && follow && r.last && r.state !== 'running' && r.last.k !== moment) { moment = r.last.k; drawMap(); drawNet(); await load(true); }
      if (id === open && moment === null && r.last) { moment = r.last.k; drawMap(); drawNet(); await load(); }
    }
    if (news) { drawChart(); describeStage(); }
    if (noticeKind === 'connection') notice('');
  } catch (e) { if (!noticeKind) notice(e.message, 'connection'); }
  setTimeout(poll, 700);
}

guard(async () => {
  catalogue = await api('catalogue');
  setup.world = defaults(taskOf(setup.task).params[setup.robot]);
  setup.shared = defaults(catalogue.shared);
  setup.training = defaults(methodOf('evolution').params);
  $('axis').replaceChildren(...[['x', 'Experience'], ['t', 'Time']].map(([v, name]) => h('label', {}, h('input', { type: 'radio', name: 'axis', value: v, checked: v === axis, onchange: () => { axis = v; drawChart(); } }), name)));
  $('repeat-runs').replaceChildren(...catalogue.comparison_runs.map(n => h('option', { value: n, selected: n === 10 }, n)));
  drawForm(); showIdeas(); drawPlay(); drawView(); showView(); drawChart(); drawTests();
  poll();
  await refreshRuns();
  const follow = async () => {
    const id = /^#run=([0-9a-f]{12})$/.exec(location.hash)?.[1];
    if (id && id !== open) await openRun(id);
  };
  addEventListener('hashchange', guard(follow));
  try { await follow(); } finally { if (!open) { history.replaceState(null, '', location.pathname); await load(); } }
})();
