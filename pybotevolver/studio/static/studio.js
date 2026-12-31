// The notebook: cells, running them, saving, and the panel beside them.
import { $, h, api, icon, store, duration, PLAY, STOP } from './util.js';
import { codeEditor } from './editor.js';
import { markdown } from './text.js';
import { output } from './results.js';
import { Tools, fits } from './forms.js';
import { Help, nextSteps } from './help.js';
import { Library } from './library.js';
import { Links, STAGES } from './links.js';
import { View } from './view.js';
import { guide } from './guide.js';

let catalogue, tools, reference, library;
let book = null;                         // {name, version, metadata}
let cells = [];                          // in order
let current = null;                      // the cell that new ones go under
let variables = [], seen = 0, kernel = 'off';
let polling = null;                      // AbortController of the request that waits for events
const links = new Links(() => cells);    // what the cells make and need, and which results are out of date
const narrow = matchMedia('(max-width: 1000px)');
const view = new View({ cells: () => cells, wide: () => !narrow.matches, preview: setup => api('preview', 'POST', { setup }) });

// ---------------------------------------------------------------- messages
let fading = null;
function notice(text, { plain = false, actions = [] } = {}) {
  const box = $('notice');
  clearTimeout(fading);
  if (text && plain) fading = setTimeout(() => notice(''), actions.length ? 12000 : 6000);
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
    this.ran = null;                     // {code, n} of the last run that Python remembers
    this.info = null;                    // see links.js
    this.failed = this.outputs.some(o => o.output_type === 'error');
    this.source = data.source;
    this.box = h('div', { class: 'output', hidden: true });
    this.title = h('b', { class: 'title' }); this.label = h('span', { class: 'count', role: 'status' });
    this.runButton = h('button', { type: 'button', class: 'run', onclick: () => this.kind !== 'code' ? this.edit() : this.state === 'idle' ? run([this]) : stop() });
    this.settings = h('button', { type: 'button', class: 'link', hidden: true, onclick: () => { select(this); tab('tools'); tools.open(this.metadata.studio.tool, this); } }, 'Change');
    this.unfold = h('button', { type: 'button', class: 'link', hidden: true, onclick: () => this.fold(!this.folded) });
    const small = (label, name, act) => h('button', { type: 'button', class: 'link', 'aria-label': name, title: name, onclick: act }, label);
    this.dom = h('section', { class: this.kind === 'code' ? 'cell' : 'cell words', 'aria-label': this.kind === 'code' ? 'Code' : 'Text', onpointerdown: () => select(this) },
      h('div', { class: 'cell-bar' }, this.title, this.label, h('div', { class: 'cell-tools' },
        small('Up', 'Move up', () => move(this, -1)), small('Down', 'Move down', () => move(this, 1)), small('Delete', 'Delete this step', () => remove(this))),
        this.settings, this.unfold, this.runButton));
    this.dom.cell = this;
    if (this.kind === 'code') { this.about = h('p', { class: 'about', hidden: true }); this.help = h('div', { class: 'coach', hidden: true }); this.dom.append(this.about, this.place = h('div', { class: 'editor' }), this.box, this.help); this.makeEditor(); this.draw(); }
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
  // an experiment is one line of text until someone wants to see it
  get folded() { return Boolean(this.info?.summary) && !this.metadata.open && !this.failed; }
  fold(on) {
    if (on) { this.failed = false; delete this.metadata.open; } else this.metadata.open = true;
    this.paint(); changed();
    if (!on) this.editor.measure();
  }
  // a program, a score or a sensor in this cell: what helps to write it
  coach() {
    this.help.replaceChildren(...guide(this, { ideas: catalogue.ideas, fits, has: abilities, run: () => run([this]), changed }));
    this.help.hidden = !this.help.childNodes.length;
  }
  focus() { if (this.kind === 'code') this.editor.focus(); else if (!this.editor) this.runButton.focus(); }
  paint() {
    const code = this.kind === 'code', busy = this.state !== 'idle';
    this.dom.classList.toggle('busy', busy);
    if (!code) return this.runButton.replaceChildren(this.editor ? 'Done' : 'Edit');
    const fresh = links.fresh(this), empty = !this.source.trim(), stage = this.info?.stage, mine = links.next() === this;
    const old = !fresh && Boolean(this.ran || this.outputs.length) && !this.failed;
    this.title.textContent = tools?.catalogue.tools.find(t => t.id === this.metadata.studio?.tool)?.name || (stage === 'train' ? (this.source.includes('train(') ? 'Train' : 'Program') : stage ? STAGES.find(x => x.id === stage).name : 'Code');
    this.runButton.replaceChildren(...(busy ? [icon(STOP, 12), 'Stop'] : fresh ? ['Run again'] : [icon(PLAY, 12), { train: this.source.includes('train(') ? 'Train' : 'Run', test: 'Test', watch: 'Watch' }[stage] || 'Run']));
    this.runButton.classList.toggle('primary', !busy && mine);
    this.dom.classList.toggle('mine', mine); this.dom.classList.toggle('old', old && !busy);
    this.label.textContent = this.state === 'running' ? 'Running' : this.state === 'queued' ? 'Waiting' : empty ? '' : this.failed ? 'Stopped' : fresh ? (this.seconds == null ? 'Done' : `Done, ${duration(this.seconds)}`)
      : old ? (this.ran ? 'Out of date' : 'From before') : '';
    this.label.title = !old || busy ? '' : this.ran ? 'Something that this step uses has changed since it ran' : 'This is the result of an earlier session. Run the step to work with it';
    this.settings.hidden = !this.metadata.studio;
    this.unfold.hidden = !this.info?.summary;
    this.unfold.textContent = this.folded ? 'Show code' : 'Hide code';
    this.about.textContent = this.info?.summary || ''; this.about.hidden = !this.info?.summary;
    this.place.hidden = this.folded;
  }
  set(state) { this.state = state; this.paint(); }
  draw(fresh = false) {                  // make the views match the outputs
    for (const [o, v] of this.views) if (!this.outputs.includes(o)) { v.dom.remove(); v.stub?.remove(); this.views.delete(o); }
    for (const o of this.outputs) if (!this.views.has(o)) { this.views.set(o, view.place(this, output(o, fresh, markdown), fresh)); }
    this.box.hidden = !this.outputs.length;
    this.hints?.remove(); this.hints = null;
    view.draw();
  }
  suggest(hints, error) {                // under an error: what to try
    const items = hints.map(x => h('li', {}, h('span', {}, x.text), x.code && h('button', { type: 'button', onclick: () => { this.editor.set(x.code); run([this]); } }, 'Change and run')));
    const missing = error.name === 'NameError' && error.value.match(/^name '(\w+)'/)?.[1];
    const maker = missing && cells.find(c => c !== this && c.kind === 'code' && new RegExp(`^(${missing}\\s*=|(def|class)\\s+${missing}\\b)`, 'm').test(c.source));
    if (maker) items.unshift(h('li', {}, h('span', {}, `Another cell makes ${missing}, but it has not run since Python started.`), h('button', { type: 'button', onclick: () => run([this]) }, 'Run both')));
    const line = this.source.split('\n')[error.line - 1], known = line && error.name !== 'NameError' ? reference.mentioned(line) : null;
    if (known) items.push(h('li', {}, h('span', {}, `How ${known.name} works`), h('button', { type: 'button', onclick: () => { tab('help'); reference.show(known.name); } }, 'Open help')));
    if (!items.length) return;
    this.hints = h('div', { class: 'hints' }, h('b', {}, 'Suggestions'), h('ul', {}, ...items));
    this.box.querySelector('.wrong-box:last-child')?.append(this.hints);
  }
  refresh(o) {
    const v = this.views.get(o);
    if (v?.update) { v.update(o); return view.draw(); }
    this.views.delete(o); v?.dom.remove(); v?.stub?.remove();
    this.views.set(o, view.place(this, output(o, true, markdown), true));
    view.draw();
  }
  clear() { this.outputs = []; this.failed = false; this.draw(); }
  data() {
    const base = { cell_type: this.kind, id: this.id, metadata: this.metadata, source: this.source };
    return this.kind === 'code' ? { ...base, execution_count: this.count, outputs: this.outputs } : base;
  }
}

const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(4)), b => b.toString(16).padStart(2, '0')).join('');
const blank = (kind, source = '') => new Cell({ id: newId(), cell_type: kind, source });

function adder(last) {
  const before = () => box.previousElementSibling?.cell || null;
  const add = kind => () => { const at = before(), c = insert(kind, at, !at); if (kind === 'code') c.focus(); else c.edit(); c.dom.scrollIntoView({ block: 'nearest' }); };
  const box = h('div', { class: 'add' + (last ? ' last' : '') },
    h('button', { type: 'button', onclick: () => { place = { after: before() }; tools.close(); tab('tools'); } }, 'Add a step'),
    h('button', { type: 'button', onclick: add('code') }, 'Write code'), h('button', { type: 'button', onclick: add('markdown') }, 'Write text'));
  return box;
}
let place = null;                        // where “Add a step” was pressed
const empty = () => cells.every(c => c.kind === 'code' && !c.source.trim());
function arrange() {
  const start = empty() && catalogue ? welcome() : null;
  $('notebook').replaceChildren(...(start ? [start] : [adder(!cells.length)]), ...cells.flatMap((c, k) => [c.dom, adder(k === cells.length - 1)]));
  $('notebook').classList.toggle('starting', Boolean(start));
}
// what a new notebook shows
function welcome() {
  const card = (title, about, act) => h('button', { type: 'button', class: 'card', onclick: act }, h('b', {}, title), h('span', {}, about));
  return h('section', { class: 'welcome' }, h('h2', {}, 'How do you want to start?'), h('div', { class: 'cards' },
    card('Choose robots and a task', 'Then train them, or program them yourself.', () => { tab('tools'); tools.open('experiment'); }),
    card('Learn from an example', 'Short ones for one thing each: a rule, a sensor, a world of your own.', () => tab('library')),
    ...catalogue.examples.slice(0, 2).map(x => card(x.name, x.about, () => create({ example: x.id })))), h('p', { class: 'soft' }, 'Or write your own Python below.'));
}
function insert(kind, under, first = false, source = '') {
  const c = blank(kind, source), at = first ? 0 : under ? cells.indexOf(under) + 1 : cells.length;
  cells.splice(at, 0, c);
  place = null;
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
  notice('The step was deleted.', { plain: true, actions: [['Undo', () => { cells.splice(at, 0, c); arrange(); select(c); changed(); }]] });
}

// ---------------------------------------------------------------- running
const run = guard(async list => {
  await links.read();
  const asked = list.filter(c => c.kind === 'code' && c.source.trim()), ready = links.withNeeded(asked);
  if (!ready.length) return;
  const more = ready.length - asked.length;
  if (more > 0) notice(more === 1 ? `Running “${ready.find(c => !asked.includes(c)).title.textContent}” first, because this step needs it.` : `Running ${more} earlier steps first, because this one needs them.`, { plain: true });
  else if ($('notice').classList.contains('plain')) notice('');
  for (const c of ready) { c.set('queued'); c.editor.mark(null); c.follow = asked.length === 1 && c === asked[0]; }
  try { await api(path('/run'), 'POST', { cells: ready.map(c => ({ id: c.id, code: c.source, goal: c.metadata.goal })) }); }
  catch (e) { for (const c of ready) c.set('idle'); throw e; }
});
const stop = guard(() => api(path('/interrupt'), 'POST', {}));

function happened(e) {
  const c = cells.find(x => x.id === e.cell);
  if (e.type === 'queued' || e.type === 'skipped') for (const x of cells) if (e.cells.includes(x.id) && x.state !== 'running') x.set(e.type === 'queued' ? 'queued' : 'idle');
  if (e.type === 'restarted') { variables = []; drawVariables(); for (const x of cells) { x.count = null; x.ran = null; x.set('idle'); } }
  if (e.type === 'state' && e.state === 'off') { variables = []; for (const x of cells) x.ran = null; drawVariables(); }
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
  if (e.type === 'guide') { c.metadata.guide = e.guide; c.coach(); }
  if (e.type === 'error') {
    c.failed = true;
    c.outputs.push({ output_type: 'error', ename: e.name, evalue: e.value, traceback: e.traceback ? [e.traceback] : [] });
    c.draw(true); c.editor.mark(e.line); c.suggest(e.hints || [], e);
  }
  if (c.follow && ['stream', 'display', 'error'].includes(e.type)) { c.follow = false; requestAnimationFrame(() => c.box.scrollIntoView({ block: 'nearest', behavior: 'smooth' })); }
  if (e.type === 'done') { c.ran = e.ok ? { code: e.code, n: e.n } : null; c.seconds = e.seconds; c.set('idle'); if (c.failed && !c.place.hidden) c.editor.measure(); }
  if (e.type !== 'state') changed();
}
function describe() {
  const busy = cells.some(c => c.state !== 'idle');
  $('stop').hidden = !busy;
  $('state').textContent = kernel === 'starting' && busy ? 'Getting ready' : busy ? 'Running' : '';
  drawSteps();
}

// the row of steps at the top, and the button that does the next one
function drawSteps() {
  if (!tools) return;
  const code = cells.filter(c => c.kind === 'code' && c.source.trim()), next = links.next(), busy = cells.some(c => c.state !== 'idle');
  $('stages').replaceChildren(...STAGES.map((stage, k) => {
    const mine = code.filter(c => c.info?.stage === stage.id), done = mine.length > 0 && mine.every(c => links.fresh(c)), now = !busy ? next?.info?.stage === stage.id : mine.some(c => c.state === 'running');
    return h('li', {}, h('button', { type: 'button', class: (done ? 'done' : '') + (now ? ' now' : ''), 'aria-current': now ? 'step' : null, onclick: () => {
      const c = mine.find(x => !links.fresh(x)) || mine[0];
      if (c) { select(c); c.dom.scrollIntoView({ block: 'center', behavior: 'smooth' }); } else { tab('tools'); tools.open(stage.tool); }
    } }, h('i', { 'aria-hidden': 'true' }, done ? '✓' : k + 1), stage.name, done && h('span', { class: 'hidden' }, ', done')));
  }));
  for (const c of code) if (c.state === 'idle') c.paint();
  const step = next ? null : nextSteps(names, abilities, cells)[0], go = $('go-on');
  go.hidden = busy || (!next && (!step || empty()));
  go.textContent = next ? `Next: ${next.title.textContent}` : step ? `Idea: ${step.title}` : '';
  go.onclick = () => { if (next) { select(next); next.dom.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); run([next]); } else { tab('tools'); tools.open(step.tool, null, step.values); } };
}
links.changed = () => { for (const c of cells) if (c.kind === 'code') { c.paint(); c.coach(); } drawSteps(); suggestNext(); view.guess(); };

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
        if (d.last < since) { for (const c of cells) { c.ran = null; c.set('idle'); } variables = []; drawVariables(); }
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
  links.later();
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
  polling?.abort(); notice('');
  for (const c of cells) c.editor?.destroy();
  book = { name, version: d.version, metadata: d.notebook.metadata };
  current = null;
  cells = d.notebook.cells.map(c => new Cell(c));
  arrange(); select(null);
  for (const c of cells) c.ran = d.kernel.ran[c.id] || null;
  variables = d.kernel.variables; kernel = d.kernel.state; seen = d.kernel.since;
  for (const c of cells) if (d.kernel.waiting.includes(c.id)) c.set('queued'); else if (d.kernel.running === c.id) c.set('running');
  dirty = false;
  $('saved').textContent = 'Saved';
  named(); drawVariables(); describe(); tools.close(); side(false);
  scrollTo(0, 0);
  view.forget(); await links.read();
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
  $('notebooks').replaceChildren(...list.map(n => h('li', {}, h('button', { type: 'button', 'aria-current': String(n.name === book?.name), onclick: () => open(n.name) }, n.name, n.active && h('span', {}, 'In use')))));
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
$('clear').addEventListener('click', () => { for (const c of cells) if (c.state === 'idle') { c.clear(); c.count = null; delete c.metadata.guide; c.coach(); c.paint(); } changed(); });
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
  for (const t of ['tools', 'library', 'files', 'help']) {
    $('tab-' + t).setAttribute('aria-selected', String(t === name)); $('tab-' + t).tabIndex = t === name ? 0 : -1; $('panel-' + t).hidden = t !== name;
  }
  if (name !== 'tools') view.trying(null);
  side(true);
}
function side(shown) {
  document.querySelector('main').classList.toggle('closed', !shown);
  if (!shown) { view.trying(null); place = null; } else if (narrow.matches) $('side').scrollIntoView({ block: 'start' });
}
$('side-close').addEventListener('click', () => { side(false); tools.close(); });
for (const [button, name] of [['show-library', 'library'], ['show-files', 'files'], ['show-help', 'help']]) $(button).addEventListener('click', () => {
  if (!document.querySelector('main').classList.contains('closed') && !$('panel-' + name).hidden) side(false); else tab(name);
});
narrow.addEventListener('change', () => view.draw());
$('tabs').addEventListener('click', e => { if (e.target.id.startsWith('tab-')) tab(e.target.id.slice(4)); });
$('tabs').addEventListener('keydown', e => {
  const all = [...$('tabs').querySelectorAll('[role=tab]')], by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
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
  const steps = nextSteps(names, abilities, cells);
  $('next').replaceChildren(...(steps.length ? [h('h2', {}, 'Ideas for this notebook'), ...steps.map(s =>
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
  } else {                               // where the button was pressed, but never above the step that it needs
    const blankOne = current?.kind === 'code' && !current.source.trim() && !current.outputs.length ? current : empty() ? cells[0] : null;
    const at = place ? place.after : current || cells.at(-1), needed = Math.max(-1, ...cells.map((x, k) => x.metadata.studio && Object.keys(x.metadata.studio.makes).some(n => Object.values(values).includes(n)) ? k : -1));
    if (blankOne && !place && cells.indexOf(blankOne) > needed) { c = blankOne; c.editor.set(made.code); }
    else { const k = Math.max(at ? cells.indexOf(at) : -1, needed); c = insert('code', cells[k], k < 0, made.code); }
  }
  c.metadata = { ...c.metadata, studio: { tool: tool.id, values, makes: made.makes, code: made.code, has: made.has } };
  arrange(); select(c); changed(); await links.read();
  side(false);
  c.dom.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  if (andRun) run([c]);
}

// the cells of an example, at the end
async function addCells(list) {
  const old = empty() ? cells : [], at = old.length ? 0 : cells.length;
  const made = list.map(c => new Cell({ id: newId(), ...c }));
  for (const c of old) c.editor?.destroy();
  cells.splice(at, old.length, ...made);
  arrange(); select(made[0]); changed(); await links.read();
  if (narrow.matches) side(false);
  made[0].dom.scrollIntoView({ block: 'start', behavior: 'smooth' });
}

// ---------------------------------------------------------------- start
guard(async () => {
  catalogue = await api('catalogue');
  help.words = catalogue.words;
  library = new Library(catalogue.library, catalogue.examples.map(x => h('li', {}, h('button', { type: 'button', onclick: () => create({ example: x.id }) }, x.name, h('span', {}, x.about)))),
    { open: id => create({ library: id }), add: addCells, names: () => names('experiment'), fits, abilities, text: markdown,
      taken: n => variables.some(v => v[0] === n) || cells.some(c => c.info?.makes.includes(n)) });
  reference = new Help(catalogue.api, { using: name => library.using(name), example: id => { tab('library'); library.show(id); }, fits, abilities, insert: (code, whole) => {
    if (!whole && current?.kind === 'code') current.editor.insert(code);
    else { const c = current?.kind === 'code' && !current.source.trim() ? current : insert('code', current); c.editor.set(code); c.focus(); }
    if (narrow.matches) side(false);
    current.dom.scrollIntoView({ block: 'nearest' });
  } });
  tools = new Tools(catalogue, { names, abilities, submit: writeCell });
  tools.onsetup = setup => view.trying(setup);
  $('folder').textContent = `Notebooks are files in ${catalogue.folder}`;
  tab('tools'); side(false);
  const list = await api('notebooks'), wanted = decodeURIComponent(location.hash.slice(1)) || store.get('studio-last');
  if (!list.length) await create({ example: catalogue.examples[0].id });
  else await open((list.find(n => n.name === wanted) || list[0]).name);
})();
