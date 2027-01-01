// The Help tab, the names that the editor suggests from it, and ideas for what to do next.
import { $, h } from './util.js';

const KEYS = [['Shift+Enter', 'Run the step and go to the next'], ['Ctrl or Cmd+Enter', 'Run the step'], ['Alt+Enter', 'Run the step and add one below'],
  ['Ctrl+Space', 'Suggest what can come here'], ['Ctrl or Cmd+S', 'Save now (it also saves by itself)'], ['name? in a cell', 'Tells what name is, such as watch?']];
const SENSE = { light: 'the light', robots: 'other robots', food: 'food', nest: 'the nest', walls: 'walls', infrared: 'anything close', carrying: 'whether it carries food', speed: 'its own speed' };

export class Help {
  // insert(code, whole): put it in the notebook, as a cell of its own if `whole`
  constructor(api, { fits, abilities, insert, using, example }) {
    Object.assign(this, { api, fits, abilities, insert, using, example, items: api.sections.flatMap(s => s.items.map(x => ({ ...x, section: s.id }))), newest: null });
    this.nodes = [];
    const block = (heading, about, kids) => { const dom = h('div', {}, h('h2', {}, heading), about && h('p', { class: 'soft' }, about), ...kids.map(k => k[0])); this.nodes.push({ dom, kids }); return dom; };
    $('help-list').append(
      ...api.sections.map(s => block(s.title, s.about, s.items.map(x => [this.node(x, ['functions', 'results', 'experiments'].includes(s.id)), `${x.name} ${x.call} ${x.about}`]))),
      ...api.blocks.map(b => block(`Building blocks: ${b.title.toLowerCase()}`, h('a', { href: b.link, target: '_blank', rel: 'noopener noreferrer' }, 'All their settings, in the manual'),
        b.items.map(x => [h('details', { class: 'api' }, h('summary', {}, x.name), h('p', {}, x.about || 'See the manual.')), `${x.name} ${x.about}`]))),
      block('Keys', null, [[h('dl', { class: 'keys' }, ...KEYS.flatMap(([k, t]) => [h('dt', {}, k), h('dd', {}, t)])), KEYS.flat().join(' ')]]));
    this.none = h('p', { class: 'soft', hidden: true }, 'Nothing found.');
    $('help-list').append(this.none);
    $('help-search').addEventListener('input', () => this.search());
  }
  node(x, whole) {
    const dom = h('details', { class: 'api' }, h('summary', {}, x.call), h('p', {}, x.about), x.example && h('pre', {}, x.example),
      x.example && h('button', { type: 'button', onclick: () => this.insert(x.example, whole) }, whole ? 'Add as a step' : 'Insert at the cursor'));
    dom.dataset.name = x.name;
    const seen = this.using(x.name).slice(0, 3);
    if (seen.length) dom.append(h('p', { class: 'see' }, 'Used in ', ...seen.flatMap((e, k) => [k ? ', ' : '', h('button', { type: 'button', class: 'link', onclick: () => this.example(e.id) }, e.title)])));
    return dom;
  }
  search() {
    const words = $('help-search').value.toLowerCase().split(/\s+/).filter(Boolean);
    let any = false;
    for (const { dom, kids } of this.nodes) {
      let some = false;
      for (const [node, text] of kids) { const hit = words.every(w => text.toLowerCase().includes(w)); node.hidden = !hit; some ||= hit; }
      dom.hidden = !some; any ||= some;
    }
    this.none.hidden = any;
    $('help-robots').hidden = words.length > 0;
  }
  show(name) {
    $('help-search').value = ''; this.search();
    const node = $('help-list').querySelector(`[data-name="${CSS.escape(name)}"]`);
    if (!node) return;
    node.open = true; node.scrollIntoView({ block: 'center' }); node.firstChild.focus({ preventScroll: true });
  }
  // the first thing in a line of code that the help knows
  mentioned(line) {
    return this.items.find(x => /^(me|world)\./.test(x.name) && new RegExp(`\\b${x.name.replace('.', '\\.')}\\b`).test(line))
      || this.items.find(x => x.section === 'functions' && new RegExp(`\\b${x.name}\\(`).test(line)) || null;
  }
  explain(name) {
    const x = this.items.find(i => i.name === name && (i.section === 'me' || i.section === 'world' || i.section === 'functions'));
    return x ? `${x.call}\n\n${x.about}` : '';
  }
  // list: [name, abilities] of the experiments, newest last
  robots(list) {
    const known = list.filter(x => x[1]), last = known.at(-1);
    this.newest = last?.[0] ?? null;
    if (!last) return $('help-robots').replaceChildren(h('h2', {}, 'What your robots have'), h('p', { class: 'soft' }, 'Choose robots and a task first. The sensors of its robots are listed here.'));
    const [name, has] = last, senses = this.api.senses.filter(s => has.includes(s));
    const moves = this.items.filter(x => x.section === 'me' && x.needs.length && x.name !== 'me.sense' && this.fits(x.needs, has));
    const chip = (label, code, title) => h('button', { type: 'button', title, onclick: () => this.insert(code, false) }, label);
    $('help-robots').replaceChildren(h('h2', {}, `What the robots of ${name} have`), h('p', { class: 'soft' }, 'Click one to use it in your robot program.'),
      h('div', { class: 'chips' }, ...senses.map(s => chip(`me.sense("${s}")`, `${s} = me.sense("${s}")`, `Senses ${SENSE[s] || s}`)), ...moves.map(x => chip(x.call, x.example, x.about))));
  }
  // what the editor suggests
  has(code) {                            // what the robots of this cell have, or those of the newest experiment
    const used = [...code.matchAll(/by_hand\(\s*(?:with_sensor\(\s*)?(\w+)/g)].at(-1)?.[1];
    return (used && this.abilities(used)) || (this.newest && this.abilities(this.newest)) || null;
  }
  senses(code) {
    const has = this.has(code);
    const own = has ? this.api.senses.filter(s => has.includes(s)) : this.api.senses;
    return own.map(s => ({ label: s, detail: SENSE[s] }));
  }
  members(object, code) {
    const has = this.has(code), pick = (section, cut) => this.items.filter(x => x.section === section && (x.name === 'me.sense' || this.fits(x.needs, has))).map(x => ({ label: x.name.slice(cut), info: `${x.call}: ${x.about}` }));
    if (object === 'me') return pick('me', 3);
    if (object === 'world') return pick('world', 6);
    return new RegExp(`\\b${object}\\s*=\\s*\\w+\\.sense\\(`).test(code) ? pick('reading', 8) : [];
  }
  functions() { return this.items.filter(x => x.section === 'functions').map(x => ({ label: x.name, info: `${x.call}: ${x.about}`, imports: true })); }
}

// names(of): what the notebook has. cells: its cells. Up to three ideas for something that it does not have yet
export function nextSteps(names, abilities, cells) {
  const experiments = names('experiment'), results = names('result'), programs = names('program'), e = experiments.at(-1), r = results.at(-1), out = [];
  const has = (tool, test = () => true) => cells.some(c => c.metadata.studio?.tool === tool && test(c.metadata.studio.values));
  const step = (tool, title, why, values) => out.push({ tool, title, why, values });
  if (!e) { step('experiment', 'Choose robots and a task', 'Everything else starts from this.', {}); return out; }
  if (!r) step('train', 'Train the robots', 'Let them learn the task by themselves.', { what: e });
  else if (!has('evaluate', v => v.what === r)) step('evaluate', 'Test what they learned', 'One good trial can be luck. Score it on 50 new layouts.', { what: r });
  if (results.length > 1 && !has('curves')) step('curves', 'Compare the two trainings', 'See which one learned faster.', { first: results.at(-2), second: r });
  if (!programs.length) step('program', 'Program the robots yourself', 'Can your own rules beat the training?', { what: e });
  else if (!has('evaluate', v => programs.includes(v.what))) step('evaluate', 'Test your program', 'Score your rules on 50 new layouts.', { what: programs.at(-1) });
  if (r && !has('watch', v => v.stopped) && !has('evaluate', v => v.stopped)) step('watch', 'Let two robots break down', 'Do the others make up for them?', { what: r, stopped: 2 });
  if (r && !has('fitness')) step('fitness', 'Invent your own score', 'Another score teaches the robots something else.', { what: e });
  if (r && !has('sensor')) step('sensor', 'Give the robots a new sensor', 'Does it help them to know more?', { what: e });
  return out.slice(0, 3);
}
