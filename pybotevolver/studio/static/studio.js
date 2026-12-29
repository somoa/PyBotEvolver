// The notebook: cells, running them, saving, and the panel beside them.
import { $, h, api, icon, store, duration, PLAY, STOP } from './util.js';
import { codeEditor } from './editor.js';
import { markdown } from './text.js';
import { output } from './results.js';
import { Tools, fits } from './forms.js';
import { Help, nextSteps } from './help.js';

let catalogue, tools, reference;
let book = null;                         // {name, version, metadata}
let cells = [];                          // in order
let current = null;                      // the cell that new ones go under
let variables = [], seen = 0, kernel = 'off';
let polling = null;                      // AbortController of the request that waits for events

// ---------------------------------------------------------------- messages
function notice(text, { plain = false, actions = [] } = {}) {
  const box = $('notice');
  box.hidden = !text;
  box.classList.toggle('plain', plain);
  box.firstElementChild.textContent = text || '';
  box.lastElementChild.replaceChildren(...actions.map(([label, act]) => h('button', { type: 'button', onclick: () => { notice(''); act(); } }, label)));
}
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { if (e.name !== 'AbortError') notice(e.message); } };
const path = (rest = '') => `notebooks/${encodeURIComponent(book.name)}${rest}`;

// ---------------------------------------------------------------- cells
class Cell {
  constructor(data) {
    this.id = data.id; this.kind = data.cell_type; this.metadata = data.metadata || {};
    this.count = data.execution_count ?? null; this.outputs = data.outputs || []; this.views = new Map();
    this.state = 'idle';                 // idle, queued or running
    this.source = data.source;
    this.box = h('div', { class: 'output', hidden: true });
    this.label = h('span', { class: 'count' }); this.took = h('span', { class: 'took' });
    this.runButton = h('button', { type: 'button', class: 'run', onclick: () => this.kind !== 'code' ? this.edit() : this.state === 'idle' ? run([this]) : stop() });
    this.settings = h('button', { type: 'button', class: 'link', hidden: true, onclick: () => { select(this); tab('tools'); tools.open(this.metadata.studio.tool, this); } }, 'Change settings');
    const small = (label, name, act) => h('button', { type: 'button', class: 'link', 'aria-label': name, title: name, onclick: act }, label);
    this.dom = h('section', { class: this.kind === 'code' ? 'cell' : 'cell words', 'aria-label': this.kind === 'code' ? 'Code' : 'Text', onpointerdown: () => select(this) },
      h('div', { class: 'cell-bar' }, this.runButton, this.label, this.took, h('div', { class: 'cell-tools' }, this.settings,
        small('Up', 'Move up', () => move(this, -1)), small('Down', 'Move down', () => move(this, 1)), small('Delete', 'Delete this cell', () => remove(this)))));
    this.dom.cell = this;
    if (this.kind === 'code') { this.dom.append(this.place = h('div', { class: 'editor' }), this.box); this.makeEditor(); this.draw(); }
    else { this.text = h('div', { class: 'text', ondblclick: () => this.edit() }); this.dom.append(this.text); this.read(); }
    this.paint();
  }
  makeEditor() {
    const code = this.kind === 'code', done = code ? () => run([this]) : () => this.read();
    this.editor = codeEditor(this.place, this.source, {
      help, code, label: code ? 'Python code' : 'Text',
      keys: { run: done, next: () => { done(); after(this); }, below: () => { done(); insert('code', this).focus(); } },
      onchange: text => { this.source = text; this.paint(); changed(); }, onfocus: () => select(this),
    });
  }
  edit() {                               // text cells
    if (this.editor) return this.read();
    this.text.hidden = true;
    this.place = h('div', { class: 'editor' });
    this.dom.append(this.place);
    this.makeEditor(); this.paint();
    this.editor.focus();
  }
  read() {
    if (this.editor) { this.editor.destroy(); this.editor = null; this.place.remove(); }
    this.text.hidden = false;
    this.text.replaceChildren(...(this.source.trim() ? markdown(this.source) : [h('p', { class: 'soft' }, 'Empty text. Double-click to write.')]));
    this.paint();
  }
  focus() { if (this.kind === 'code') this.editor.focus(); else if (!this.editor) this.runButton.focus(); }
  paint() {
    const code = this.kind === 'code', busy = this.state !== 'idle';
    this.dom.classList.toggle('busy', busy);
    this.runButton.replaceChildren(...(code ? [icon(busy ? STOP : PLAY, 12), busy ? 'Stop' : 'Run'] : [this.editor ? 'Done' : 'Edit']));
    this.label.textContent = !code ? '' : this.state === 'running' ? 'Running' : this.state === 'queued' ? 'Waiting' : this.count ? `[${this.count}]` : '';
    this.settings.hidden = !this.metadata.studio;
  }
  set(state) { this.state = state; if (state !== 'idle') this.took.textContent = ''; this.paint(); }
  draw(fresh = false) {                  // make the views match the outputs
    for (const [o, v] of this.views) if (!this.outputs.includes(o)) { v.dom.remove(); this.views.delete(o); }
    for (const o of this.outputs) if (!this.views.has(o)) { const v = output(o, fresh, markdown); this.views.set(o, v); this.box.append(v.dom); }
    this.box.hidden = !this.outputs.length;
    this.hints?.remove(); this.hints = null;
  }
  suggest(hints, error) {                // under an error: what to try
    const items = hints.map(x => h('li', {}, h('span', {}, x.text), x.code && h('button', { type: 'button', onclick: () => { this.editor.set(x.code); run([this]); } }, 'Change and run')));
    const missing = error.name === 'NameError' && error.value.match(/^name '(\w+)'/)?.[1];
    const maker = missing && cells.find(c => c !== this && c.kind === 'code' && new RegExp(`^(${missing}\\s*=|(def|class)\\s+${missing}\\b)`, 'm').test(c.source));
    if (maker) items.unshift(h('li', {}, h('span', {}, `Another cell makes ${missing}, but it has not run since Python started.`), h('button', { type: 'button', onclick: () => run([maker, this]) }, 'Run both')));
    const line = this.source.split('\n')[error.line - 1], known = line && error.name !== 'NameError' ? reference.mentioned(line) : null;
    if (known) items.push(h('li', {}, h('span', {}, `How ${known.name} works`), h('button', { type: 'button', onclick: () => { tab('help'); reference.show(known.name); } }, 'Open help')));
    if (!items.length) return;
    this.hints = h('div', { class: 'hints' }, h('b', {}, 'Suggestions'), h('ul', {}, ...items));
    this.box.querySelector('.wrong-box:last-child')?.append(this.hints);
  }
  refresh(o) {
    const v = this.views.get(o);
    if (v?.update) return v.update(o);
    const w = output(o, true, markdown);
    v?.dom.replaceWith(w.dom);
    this.views.set(o, w);
  }
  clear() { this.outputs = []; this.draw(); }
  data() {
    const base = { cell_type: this.kind, id: this.id, metadata: this.metadata, source: this.source };
    return this.kind === 'code' ? { ...base, execution_count: this.count, outputs: this.outputs } : base;
  }
}

const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(4)), b => b.toString(16).padStart(2, '0')).join('');
const blank = (kind, source = '') => new Cell({ id: newId(), cell_type: kind, source });

function adder(last) {
  const add = kind => () => { const bar = box, before = bar.previousElementSibling?.cell; const c = insert(kind, before || null, !before); if (kind === 'code') c.focus(); else c.edit(); c.dom.scrollIntoView({ block: 'nearest' }); };
  const box = h('div', { class: 'add' + (last ? ' last' : '') }, h('button', { type: 'button', onclick: add('code') }, 'Add code'), h('button', { type: 'button', onclick: add('markdown') }, 'Add text'));
  return box;
}
function arrange() { $('notebook').replaceChildren(adder(!cells.length), ...cells.flatMap((c, k) => [c.dom, adder(k === cells.length - 1)])); }
function insert(kind, under, first = false, source = '') {
  const c = blank(kind, source), at = first ? 0 : under ? cells.indexOf(under) + 1 : cells.length;
  cells.splice(at, 0, c);
  arrange(); select(c); changed();
  return c;
}
function select(c) {
  if (current === c) return;
  current?.dom.classList.remove('current');
  current = c;
  c?.dom.classList.add('current');
}
function after(c) { const next = cells[cells.indexOf(c) + 1] || insert('code', c); select(next); next.focus(); next.dom.scrollIntoView({ block: 'nearest' }); }
function move(c, by) {
  const at = cells.indexOf(c), to = at + by;
  if (to < 0 || to >= cells.length) return;
  cells.splice(at, 1); cells.splice(to, 0, c);
  arrange(); changed();
  c.dom.scrollIntoView({ block: 'nearest' });
}
function remove(c) {
  const at = cells.indexOf(c);
  if (c.state !== 'idle') stop();
  cells.splice(at, 1);
  arrange(); select(cells[Math.min(at, cells.length - 1)] || null); changed();
  notice('The cell was deleted.', { plain: true, actions: [['Undo', () => { cells.splice(at, 0, c); arrange(); select(c); changed(); }]] });
}

// ---------------------------------------------------------------- running
const run = guard(async list => {
  const ready = list.filter(c => c.kind === 'code' && c.source.trim());
  if (!ready.length) return;
  for (const c of ready) { c.set('queued'); c.editor.mark(null); c.follow = ready.length === 1; }
  try { await api(path('/run'), 'POST', { cells: ready.map(c => ({ id: c.id, code: c.source })) }); }
  catch (e) { for (const c of ready) c.set('idle'); throw e; }
});
const stop = guard(() => api(path('/interrupt'), 'POST', {}));

function happened(e) {
  const c = cells.find(x => x.id === e.cell);
  if (e.type === 'queued' || e.type === 'skipped') for (const x of cells) if (e.cells.includes(x.id) && x.state !== 'running') x.set(e.type === 'queued' ? 'queued' : 'idle');
  if (e.type === 'restarted') { variables = []; drawVariables(); for (const x of cells) { x.count = null; x.set('idle'); } }
  if (e.type === 'state' && e.state === 'off') { variables = []; drawVariables(); }
  if (e.type === 'done') { variables = e.variables; drawVariables(); }
  if (e.state) kernel = e.state;
  if (!c) return;
  if (e.type === 'start') { c.clear(); c.count = e.n; c.set('running'); }
  if (e.type === 'stream') {
    const last = c.outputs.at(-1);
    if (last?.output_type === 'stream' && last.name === e.name) { last.text += e.text; c.refresh(last); }
    else { c.outputs.push({ output_type: 'stream', name: e.name, text: e.text }); c.draw(true); }
  }
  if (e.type === 'display') {
    const old = c.outputs.find(o => o.metadata?.place === e.place);
    if (old) { old.data = e.data; c.refresh(old); }
    else { c.outputs.push({ output_type: 'display_data', data: e.data, metadata: { place: e.place } }); c.draw(true); }
  }
  if (e.type === 'error') {
    c.outputs.push({ output_type: 'error', ename: e.name, evalue: e.value, traceback: e.traceback ? [e.traceback] : [] });
    c.draw(true); c.editor.mark(e.line); c.suggest(e.hints || [], e);
  }
  if (c.follow && ['stream', 'display', 'error'].includes(e.type)) { c.follow = false; requestAnimationFrame(() => c.box.scrollIntoView({ block: 'nearest', behavior: 'smooth' })); }
  if (e.type === 'done') { c.set('idle'); if (e.seconds != null) c.took.textContent = duration(e.seconds); }
  if (e.type !== 'state') changed();
}
function describe() {
  const busy = cells.some(c => c.state !== 'idle');
  $('stop').disabled = !busy;
  $('state').textContent = kernel === 'starting' ? 'Starting Python' : busy ? 'Running' : kernel === 'ready' ? 'Python is ready' : 'Python is off';
}

async function listen(since) {
  polling?.abort();
  const me = polling = new AbortController(), name = book.name;
  let lost = false;
  while (!me.signal.aborted) {
    try {
      const d = await api(`notebooks/${encodeURIComponent(name)}/events?since=${since}`, 'GET', undefined, me.signal);
      if (me.signal.aborted) return;
      if (lost || d.last < since) {      // the server was started again: whatever ran is gone
        if (lost) notice('');
        lost = false;
        if (d.last < since) { for (const c of cells) c.set('idle'); variables = []; drawVariables(); }
      }
      kernel = d.state;
      for (const e of d.events) happened(e);
      since = seen = d.last;
      describe();
    } catch (e) {
      if (me.signal.aborted) return;
      if (!lost) { lost = true; notice(e.message); }
      await new Promise(r => setTimeout(r, 2000));
    }
  }
}

const help = {
  words: [],
  complete: async code => { try { return (await api(path('/complete'), 'POST', { code })).names || []; } catch { return []; } },
  senses: code => reference.senses(code),
  members: (object, code) => reference.members(object, code),
  functions: () => reference.functions(),
  inspect: async code => { const known = reference.explain(code); if (known) return known; try { return (await api(path('/inspect'), 'POST', { code })).text || ''; } catch { return ''; } },
};

// ---------------------------------------------------------------- saving
let timer = null, dirty = false, saving = null;
function changed() {
  dirty = true;
  $('saved').textContent = 'Saving';
  clearTimeout(timer);
  timer = setTimeout(save, cells.some(c => c.state === 'running') ? 4000 : 800);
}
async function save(force = false) {
  clearTimeout(timer);
  if (saving) await saving;
  if (!book || !dirty) return true;
  dirty = false;
  const body = { notebook: { cells: cells.map(c => c.data()), metadata: book.metadata, nbformat: 4, nbformat_minor: 5 }, version: force === true ? null : book.version, seen };
  saving = (async () => {
    try {
      book.version = (await api(path(), 'PUT', body)).version;
      if (!dirty) $('saved').textContent = 'Saved';
      return true;
    } catch (e) {
      dirty = true;
      $('saved').textContent = 'Not saved';
      if (e.status === 409) notice(e.message + '. Which one do you want to keep?', { actions: [['Keep mine', () => save(true)], ['Load the other', () => { dirty = false; open(book.name); }]] });
      else { notice(e.message); if (e.offline) timer = setTimeout(save, 4000); }
      return false;
    }
  })();
  const ok = await saving;
  saving = null;
  return ok;
}
addEventListener('beforeunload', e => { if (dirty) { save(); e.preventDefault(); } });
addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 's') { e.preventDefault(); dirty = true; save(); } });

// ---------------------------------------------------------------- notebooks
const open = guard(async name => {
  if (dirty && !(await save())) return;
  const d = await api(`notebooks/${encodeURIComponent(name)}`);
  polling?.abort();
  for (const c of cells) c.editor?.destroy();
  book = { name, version: d.version, metadata: d.notebook.metadata };
  current = null;
  cells = d.notebook.cells.map(c => new Cell(c));
  arrange(); select(cells[0] || null);
  variables = d.kernel.variables; kernel = d.kernel.state; seen = d.kernel.since;
  for (const c of cells) if (d.kernel.waiting.includes(c.id)) c.set('queued'); else if (d.kernel.running === c.id) c.set('running');
  dirty = false;
  $('saved').textContent = 'Saved';
  named(); drawVariables(); describe(); tools.close();
  scrollTo(0, 0);
  listen(d.kernel.since);
  await listFiles();
});
function named() {
  $('name').value = book.name;
  document.title = `${book.name} - Swarm Studio`;
  store.set('studio-last', book.name);
  history.replaceState(null, '', '#' + encodeURIComponent(book.name));
  $('download').href = '/api/' + path('/download'); $('script').href = '/api/' + path('/script');
}
async function listFiles() {
  const list = await api('notebooks');
  $('notebooks').replaceChildren(...list.map(n => h('li', {}, h('button', { type: 'button', 'aria-current': String(n.name === book?.name), onclick: () => open(n.name) }, n.name, n.active && h('span', {}, 'Python is on')))));
  return list;
}
const create = guard(async body => { if (dirty && !(await save())) return; await open((await api('notebooks', 'POST', body)).name); });

$('name').addEventListener('change', guard(async () => {
  try {
    if (dirty) await save();
    const d = await api(path('/rename'), 'POST', { name: $('name').value });
    book.name = d.name; book.version = d.version;
    listen(seen);
  } finally { named(); }
  await listFiles();
}));
$('name').addEventListener('keydown', e => { if (e.key === 'Enter') e.target.blur(); });
$('new').addEventListener('click', () => create({}));
for (const id of ['download', 'script']) $(id).addEventListener('click', async e => { if (!dirty) return; e.preventDefault(); if (await save()) $(id).click(); });
$('clear').addEventListener('click', () => { for (const c of cells) if (c.state === 'idle') { c.clear(); c.count = null; c.took.textContent = ''; c.paint(); } changed(); });
$('delete').addEventListener('click', () => notice(`Delete “${book.name}”? Its file is removed for good.`, { actions: [['Delete it', guard(async () => {
  polling?.abort(); clearTimeout(timer); if (saving) await saving; dirty = false;
  await api(path(), 'DELETE');
  const list = await api('notebooks');
  if (list.length) await open(list[0].name); else await create({ name: 'My first swarm' });
})], ['Keep it', () => {}]] }));
$('run-all').addEventListener('click', () => run(cells));
$('stop').addEventListener('click', stop);
$('restart').addEventListener('click', guard(() => api(path('/restart'), 'POST', {})));

// ---------------------------------------------------------------- side panel
function tab(name) {
  for (const t of ['tools', 'variables', 'files', 'help']) {
    $('tab-' + t).setAttribute('aria-selected', String(t === name)); $('tab-' + t).tabIndex = t === name ? 0 : -1; $('panel-' + t).hidden = t !== name;
  }
  side(true);
}
function side(shown) { document.querySelector('main').classList.toggle('closed', !shown); $('side-toggle').setAttribute('aria-expanded', String(shown)); }
$('side-toggle').addEventListener('click', () => side(document.querySelector('main').classList.contains('closed')));
$('tabs').addEventListener('click', e => { if (e.target.id) tab(e.target.id.slice(4)); });
$('tabs').addEventListener('keydown', e => {
  const all = [...$('tabs').children], by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (by) { const next = all[(all.indexOf(e.target) + by + all.length) % all.length]; tab(next.id.slice(4)); next.focus(); }
});
function drawVariables() {
  $('variables-empty').hidden = variables.length > 0;
  suggestNext();
  $('variables').replaceChildren(...variables.flatMap(([name, kind, about]) => [h('dt', {}, name, h('span', {}, kind)), h('dd', {}, about)]));
}

// names of experiments and results: those that Python knows, and those that the cells of the tools will make
function names(of) {
  const fits = k => of === 'any' ? ['experiment', 'result', 'program'].includes(k) : k === of, out = [];
  for (const c of cells) for (const [n, k] of Object.entries(c.metadata.studio?.makes || {})) if (fits(k)) out.push(n);
  const known = variables.filter(v => fits(v[1])).map(v => v[0]).filter(n => !out.includes(n));
  return [...new Set([...known, ...out])];
}

// ideas for what to do now, above the tools; and what the robots of the newest experiment have, in the help
function suggestNext() {
  if (!tools) return;
  const steps = nextSteps(names, abilities);
  $('next').replaceChildren(...(steps.length ? [h('h2', {}, 'What to do next'), ...steps.map(s =>
    h('button', { type: 'button', class: 'tool', onclick: () => tools.open(s.tool, null, s.values) }, h('b', {}, s.title), h('span', {}, s.why)))] : []));
  reference.robots(names('experiment').map(n => [n, abilities(n)]));
}

// what there is in the experiment behind a name (see lab.abilities), or null if nobody knows yet
function abilities(name, depth = 0) {
  const known = variables.find(v => v[0] === name)?.[3];
  if (known || depth > 9) return known || null;
  const made = cells.findLast(c => c.metadata.studio?.makes?.[name])?.metadata.studio;
  return made?.has || (made?.values.what ? abilities(made.values.what, depth + 1) : null);
}

async function writeCell(tool, values, andRun, change) {       // change: the cell to write again, or null
  const made = await api('write', 'POST', { tool: tool.id, values });
  let c = cells.includes(change) ? change : null;
  if (c) {
    const mine = c.source, edited = mine !== c.metadata.studio.code;
    c.editor.set(made.code);
    if (edited) notice('The code was written again, without the changes you had made in it.', { plain: true, actions: [['Undo', () => c.editor.set(mine)]] });
  } else if (current && current.kind === 'code' && !current.source.trim() && !current.outputs.length) { c = current; c.editor.set(made.code); }
  else c = insert('code', current, false, made.code);
  c.metadata = { ...c.metadata, studio: { tool: tool.id, values, makes: made.makes, code: made.code, has: made.has } };
  c.paint(); changed(); suggestNext();
  if (matchMedia('(max-width: 1000px)').matches) side(false);
  c.dom.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  if (andRun) run([c]);
}

// ---------------------------------------------------------------- start
guard(async () => {
  catalogue = await api('catalogue');
  help.words = catalogue.words;
  reference = new Help(catalogue.api, { fits, abilities, insert: (code, whole) => {
    if (!whole && current?.kind === 'code') current.editor.insert(code);
    else { const c = current?.kind === 'code' && !current.source.trim() ? current : insert('code', current); c.editor.set(code); c.focus(); }
    if (matchMedia('(max-width: 1000px)').matches) side(false);
    current.dom.scrollIntoView({ block: 'nearest' });
  } });
  tools = new Tools(catalogue, { names, abilities, submit: writeCell });
  $('folder').textContent = `Notebooks are files in ${catalogue.folder}`;
  $('examples').replaceChildren(...catalogue.examples.map(x => h('li', {}, h('button', { type: 'button', onclick: () => create({ example: x.id }) }, x.name, h('span', {}, x.about)))));
  tab('tools');
  if (matchMedia('(max-width: 1000px)').matches) side(false);
  const list = await api('notebooks'), wanted = decodeURIComponent(location.hash.slice(1)) || store.get('studio-last');
  if (!list.length) await create({ example: catalogue.examples[0].id });
  else await open((list.find(n => n.name === wanted) || list[0]).name);
})();
