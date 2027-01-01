// The forms that write code. The server lists the tools and their fields, and makes the code.
import { $, h } from './util.js';

const applies = (p, values) => Object.entries(p.when || {}).every(([k, allowed]) => allowed.includes(values[k]));
const defaults = params => Object.fromEntries(params.map(p => [p.key, p.default]));
export const fits = (needs, has) => !has || !needs || needs.every(n => n.split('|').some(x => x[0] === '!' ? !has.includes(x.slice(1)) : has.includes(x)));
let count = 0;

function setting(p, values, changed, names) {
  const id = `field-${++count}`, value = values[p.key], set = v => { const old = values[p.key]; values[p.key] = v; changed(p, old); };
  const help = p.help && h('p', { class: 'help', hidden: true, id: id + '-help' }, p.help);
  const why = p.help && h('button', { type: 'button', class: 'why', 'aria-label': `About ${p.label}`, 'aria-expanded': 'false', 'aria-controls': id + '-help',
    onclick: () => { help.hidden = !help.hidden; why.setAttribute('aria-expanded', String(!help.hidden)); } }, '?');
  const wrap = (inTop, below) => h('div', { class: 'setting' }, h('div', { class: 'top' }, h('label', { htmlFor: id }, p.label), why, inTop), below, help);
  if (p.type === 'switch') return wrap(h('input', { id, type: 'checkbox', checked: value, onchange: e => set(e.target.checked) }));
  if (p.type === 'choice') return wrap(null, h('select', { id, onchange: e => set(p.options[e.target.selectedIndex].value) }, ...p.options.map(o => h('option', { selected: o.value === value }, o.label))));
  if (p.type === 'variable') {
    const list = [...new Set([...names(p.of), value])];
    return wrap(null, h('select', { id, onchange: e => set(e.target.value) }, ...list.map(n => h('option', { value: n, selected: n === value }, n))));
  }
  if (p.type !== 'number') return wrap(null, h('input', { id, type: 'text', value: value ?? '', autocomplete: 'off', spellcheck: false, oninput: e => set(e.target.value) }));
  if (p.max > 1000) return wrap(null, h('input', { id, type: 'number', min: p.min, max: p.max, step: p.step, value, onchange: e => {
    e.target.value = Math.min(p.max, Math.max(p.min, Math.round(+e.target.value) || p.default)); set(+e.target.value); } }));
  const text = v => p.unit ? `${v} ${p.unit}` : String(v), out = h('output', {}, text(value));
  return wrap(out, h('input', { id, type: 'range', min: p.min, max: p.max, step: p.step, value, oninput: e => { out.textContent = text(+e.target.value); set(+e.target.value); } }));
}

const open = new Set();               // folded parts that the visitor has opened
function settings(key, params, values, changed, names) {
  const shown = params.filter(p => applies(p, values)), make = p => setting(p, values, changed, names), more = shown.filter(p => p.more);
  return [...shown.filter(p => !p.more).map(make),
    ...(more.length ? [h('details', { class: 'more', open: open.has(key), ontoggle: e => open[e.target.open ? 'add' : 'delete'](key) }, h('summary', {}, 'More settings'), ...more.map(make))] : [])];
}

// The setup of a Swarm Lab run: robot, task, training
function setupFields(lab, setup, redraw) {
  const task = id => lab.tasks.find(t => t.id === id), method = id => lab.methods.find(m => m.id === id);
  const usable = lab.tasks.filter(t => t.params[setup.robot]);
  const changeWorld = () => { if (!task(setup.task).params[setup.robot]) setup.task = lab.tasks.find(t => t.params[setup.robot]).id; setup.world = defaults(task(setup.task).params[setup.robot]); redraw(); };
  const pick = (label, key, items, after) => setting({ key, label, type: 'choice', options: items.map(x => ({ value: x.id, label: x.name })) }, setup, after);
  const m = method(setup.method), values = new Proxy({}, {
    get: (_, k) => (k in setup.shared ? setup.shared : setup.training)[k],
    set: (_, k, v) => { (k in setup.shared ? setup.shared : setup.training)[k] = v; return true; },
  }), all = [...m.params, ...lab.shared];
  // first what everybody chooses. The rest has good values already
  const world = task(setup.task).params[setup.robot], first = world.filter(p => p.key === 'robots' || p.key === 'goal'), folded = (key, title, ...kids) =>
    h('details', { class: 'more part', open: open.has(key), ontoggle: e => { if (e.target.className.includes('part')) open[e.target.open ? 'add' : 'delete'](key); } }, h('summary', {}, title), ...kids);
  return [
    pick('Robot', 'robot', lab.robots, changeWorld), h('p', { class: 'soft' }, lab.robots.find(r => r.id === setup.robot).about),
    pick('Task', 'task', usable, changeWorld), h('p', { class: 'soft' }, task(setup.task).about),
    ...settings('first', first, setup.world, redraw),
    folded('part-world', 'Arena and sensors', ...settings('world', world.filter(p => !first.includes(p)).map(p => ({ ...p, more: false })), setup.world, redraw)),
    folded('part-training', `Training: ${m.name.toLowerCase().replace('rl', 'RL')}`,
      pick('Method', 'method', lab.methods.filter(x => x.id !== 'rl' || lab.rl), () => { setup.training = defaults(method(setup.method).params); redraw(); }),
      h('p', { class: 'soft' }, m.about + (lab.rl ? '' : ' For deep RL, install PyTorch: pip install torch.')),
      ...settings('training', all, values, (p, old) => {
        if (p.suits) { const usual = (c, q) => p.suits[c]?.[q.key] ?? q.default; for (const q of all) if (q !== p && values[q.key] === usual(old, q)) values[q.key] = usual(values[p.key], q); }
        if (all.some(q => q.when && p.key in q.when)) redraw();
      })),
  ];
}
function newSetup(lab) {
  const robot = lab.robots[0].id, t = lab.tasks[0], m = lab.methods[0];
  return { robot, task: t.id, method: m.id, world: defaults(t.params[robot]), shared: defaults(lab.shared), training: defaults(m.params) };
}

// names(of): names in the notebook that hold an experiment or a result. submit(tool, values, run) writes the cell.
export class Tools {
  constructor(catalogue, { names, abilities, submit }) {
    Object.assign(this, { catalogue, names, abilities, submit });
    const item = t => h('button', { type: 'button', class: 'tool', onclick: () => this.open(t.id) }, h('b', {}, t.name), h('span', {}, t.about));
    $('tool-list').append(h('h2', {}, 'Add a step'), ...catalogue.tools.filter(t => !t.rare).map(item),
      h('details', { class: 'more' }, h('summary', {}, 'More steps'), ...catalogue.tools.filter(t => t.rare).map(item)));
    $('tool-form').addEventListener('submit', e => { e.preventDefault(); this.send(e.submitter?.value === 'run'); });
  }
  // cell: the one to change, or nothing to make a new one
  open(id, cell = null, chosen = {}) {
    const given = cell?.metadata.studio.values;
    this.tool = this.catalogue.tools.find(t => t.id === id);
    this.cell = cell;
    const taken = new Set(this.names('any'));
    this.values = given ? structuredClone(given) : Object.fromEntries(this.tool.fields.map(f => {
      if (f.type === 'setup') return [f.key, newSetup(this.catalogue.lab)];
      if (f.type === 'variable') { const known = this.names(f.of); return [f.key, known.includes(f.default) && f.key === 'first' ? f.default : known.at(-1) ?? f.default]; }
      if (f.type === 'name' && Object.keys(this.tool.makes).includes(f.key)) {     // do not write over another one
        let name = f.default;
        for (let k = 2; taken.has(name); k++) name = f.default + k;
        return [f.key, name];
      }
      return [f.key, f.default];
    }));
    Object.assign(this.values, chosen);
    $('tool-list').hidden = $('next').hidden = $('known').hidden = true;
    $('tool-form').hidden = false;
    this.draw(); this.tell();
    $('side').scrollTop = 0;
    $('tool-form').querySelector('h2').focus();
  }
  // The fields that work with the chosen experiment. Values that do not work with it change to some that do
  suited() {
    const has = this.values.what ? this.abilities(this.values.what) : null;
    const fields = this.tool.fields.filter(f => fits(f.needs, has) || (this.values[f.key] = 0)).map(f => f.options ? { ...f, options: f.options.filter(o => fits(o.needs, has)) } : f);
    if (has) for (const f of fields) {
      if (f.options?.length && !f.options.some(o => o.value === this.values[f.key])) this.values[f.key] = (f.options.find(o => o.value === f.default) ?? f.options[0]).value;
      if (f.usual && !this.cell && this.values[f.key] === f.default && fits(f.usual.needs, has)) this.values[f.key] = f.usual.value;
    }
    this.partly = fields.length < this.tool.fields.length || fields.some(f => f.options && f.options.length < this.tool.fields.find(x => x.key === f.key).options.length);
    this.unsure = !has && this.tool.fields.some(f => f.needs || f.options?.some(o => o.needs));
    return fields;
  }
  // the robots beside the form follow it
  tell() { this.onsetup?.(this.tool?.id === 'experiment' ? this.values.setup : null); }
  close() { this.tool = null; this.tell(); $('tool-form').hidden = true; $('tool-list').hidden = $('next').hidden = $('known').hidden = false; }
  draw() {
    const t = this.tool, focus = document.activeElement?.closest?.('.setting')?.querySelector('label')?.textContent;
    const again = () => this.draw();
    const suited = this.suited(), what = this.values.what;
    const note = this.partly ? `Shows only what works with ${what}.` : this.unsure ? `Run the step that makes ${what} first, to see here only what works with it.` : '';
    const fields = t.fields.flatMap(f => f.type === 'setup' ? setupFields(this.catalogue.lab, this.values[f.key], () => { again(); this.tell(); }) : []);
    const plain = settings('tool-' + t.id, suited.filter(f => f.type !== 'setup'), this.values, p => { if (p.type === 'variable' || t.fields.some(q => q.when && p.key in q.when)) again(); }, this.names);
    this.wrong = h('p', { class: 'wrong', role: 'alert', hidden: true });
    $('tool-form').replaceChildren(
      h('button', { type: 'button', class: 'link', onclick: () => this.close() }, 'All steps'),
      h('h2', { tabIndex: -1 }, t.name), h('p', { class: 'soft' }, t.about), note && h('p', { class: 'soft', id: 'fit' }, note), ...fields, ...plain,
      h('div', { class: 'go' }, this.wrong,
        h('button', { type: 'submit', value: 'run', class: 'primary' }, this.cell ? 'Change and run' : 'Add and run'),
        h('button', { type: 'submit', value: 'add' }, this.cell ? 'Change' : 'Add')));
    if (focus) [...$('tool-form').querySelectorAll('.setting')].find(s => s.querySelector('label').textContent === focus)?.querySelector('select, input')?.focus();
  }
  async send(run) {
    this.wrong.hidden = true;
    try { await this.submit(this.tool, this.values, run, this.cell); this.close(); }
    catch (e) { this.wrong.textContent = e.message; this.wrong.hidden = false; }
  }
}
