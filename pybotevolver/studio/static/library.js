// The Examples tab: short examples by subject. One opens to its code, and becomes a notebook or cells of this one.
import { $, h } from './util.js';

const NAME = /(?<![\w.])experiment(?!\w)/g;

const group = (title, about, list) => h('details', { class: 'group' }, h('summary', {}, h('h2', {}, title), h('span', { class: 'soft' }, about)), list);

export class Library {
  // open(id): as a new notebook. add(cells): in this one. names(): its experiments, newest last. taken(name): whether it has that name
  constructor({ groups, items }, whole, { open, add, names, fits, abilities, taken, text }) {
    Object.assign(this, { items, open, add, names, fits, abilities, taken, text });
    this.groups = groups.map(g => {
      const list = h('div', {}), mine = items.filter(x => x.group === g.id);
      const nodes = mine.map(x => { const dom = this.node(x); dom.dataset.id = x.id; return [dom, `${x.title} ${x.about} ${g.title} ${x.cells.map((c, k) => k === x.start ? '' : c.source).join(' ')}`.toLowerCase()]; });
      list.append(...nodes.map(n => n[0]));
      return { dom: group(g.title, g.about, list), nodes };
    });
    const books = group('Whole notebooks', 'Longer lessons, from the first steps on.', h('ul', { class: 'files' }, ...whole));
    this.groups.push({ dom: books, nodes: whole.map(n => [n, n.textContent.toLowerCase()]) });
    this.none = h('p', { class: 'soft', hidden: true }, 'Nothing found. The Help tab lists every function.');
    $('library').append(...this.groups.map(g => g.dom), this.none);
    $('library-search').addEventListener('input', () => this.search());
  }
  node(x) {
    const dom = h('details', { class: 'example' }, h('summary', {}, h('b', {}, x.title), h('span', {}, x.about)));
    dom.addEventListener('toggle', () => {
      if (!dom.open || dom.children.length > 1) return;
      const code = x.cells.filter((c, k) => c.cell_type === 'code' && k !== x.start), [, ...intro] = x.cells[0].source.split('\n');
      dom.append(h('div', { class: 'intro' }, ...this.text(intro.join('\n'))),
        h('div', { class: 'go-row' }, h('button', { type: 'button', class: 'primary', onclick: () => this.open(x.id) }, 'Open and try it'),
          h('button', { type: 'button', onclick: () => this.add(this.fitted(x)) }, 'Add to this notebook')),
        ...code.map(c => h('pre', {}, c.source)));
    });
    return dom;
  }
  // its cells for this notebook: with an experiment that is here already, if that has what the example needs
  fitted(x) {
    const mine = this.names().filter(n => { const has = this.abilities(n); return has && this.fits(x.needs, has); }).at(-1);
    let name = mine || 'experiment', k = 1;
    while (!mine && this.taken(name)) name = `experiment${++k}`;
    const say = code => name === 'experiment' ? code : code.replace(NAME, name);
    return x.cells.filter((c, i) => !(mine && i === x.start)).map(c => {
      if (c.cell_type !== 'code') return { cell_type: c.cell_type, source: c.source, metadata: {} };
      const source = say(c.source), s = c.metadata.studio;
      return { cell_type: 'code', source, metadata: s ? { studio: { ...s, code: source, values: { ...s.values, name }, makes: { [name]: 'experiment' } } } : {} };
    });
  }
  search() {
    const words = $('library-search').value.toLowerCase().split(/\s+/).filter(Boolean);
    let any = false;
    for (const { dom, nodes } of this.groups) {
      let some = false;
      for (const [node, text] of nodes) { const hit = words.every(w => text.includes(w)); node.hidden = !hit; some ||= hit; }
      dom.hidden = !some; any ||= some;
      if (words.length) dom.open = true;
    }
    this.none.hidden = any;
  }
  show(id) {
    $('library-search').value = ''; this.search();
    const node = $('library').querySelector(`[data-id="${CSS.escape(id)}"]`);
    if (node) { node.closest('.group').open = node.open = true; node.scrollIntoView({ block: 'start' }); }
  }
  // examples whose code uses a name of the help, such as me.memory
  using(name) {
    const word = new RegExp(`(?<![\\w.])${name.replace('.', '\\.')}(?!\\w)`);
    return this.items.filter(x => x.cells.some((c, k) => k !== x.start && c.cell_type === 'code' && word.test(c.source)));
  }
}
