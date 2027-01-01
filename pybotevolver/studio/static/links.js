// What the cells make and need from each other, as the server reads it from their code. From this follow the steps that
// have to run first, the results that are out of date, and which step is next.
import { api } from './util.js';

export const STAGES = [{ id: 'setup', name: 'Set up', tool: 'experiment' }, { id: 'watch', name: 'Watch', tool: 'watch' },
  { id: 'train', name: 'Train or program', tool: 'train' }, { id: 'test', name: 'Test', tool: 'evaluate' }];

export class Links {
  constructor(cells) { this.cells = cells; this.changed = () => {}; this.known = new Map(); }
  later() { clearTimeout(this.timer); this.timer = setTimeout(() => this.read().catch(() => {}), 350); }
  async read() {
    clearTimeout(this.timer);
    const code = this.cells().filter(c => c.kind === 'code'), ask = code.filter(c => !this.known.has(c.source));
    if (ask.length) {
      const asked = ask.map(c => [c.id, c.source]), got = await api('analyse', 'POST', { cells: asked.map(([id, code]) => ({ id, code })) });
      if (this.known.size > 500) this.known.clear();
      for (const [id, source] of asked) this.known.set(source, got[id]);
    }
    for (const c of code) if (this.known.has(c.source)) c.info = this.known.get(c.source);
    this.changed();
  }
  // the cells whose names this one uses: the closest above, otherwise one below. [cell, name]
  sources(cell) {
    const all = this.cells(), at = all.indexOf(cell), out = [];
    for (const n of cell.info?.needs || []) {
      const from = kind => { const has = c => c !== cell && c.info?.[kind].includes(n); return all.slice(0, at).findLast(has) || all.slice(at + 1).find(has); };
      const c = from('makes') || from('imports');
      if (c) out.push([c, n]);
    }
    return out;
  }
  // it has run with this code, after everything that it uses
  fresh(cell, seen = new Set()) {
    if (!cell.ran || cell.ran.code !== cell.source) return false;
    if (seen.has(cell)) return true;
    seen.add(cell);
    return this.sources(cell).every(([c, n]) => c.info.imports.includes(n) ? c.ran : this.fresh(c, seen) && c.ran.n < cell.ran.n);
  }
  // another cell has given the name to something else since
  lost(cell, name) { return this.cells().some(c => c !== cell && c.ran && c.info?.makes.includes(name) && c.ran.n > cell.ran.n); }
  // the asked cells, each after those that it needs and that are not up to date
  withNeeded(asked) {
    const out = [], onWay = new Set();
    const add = (c, name) => {
      if (out.includes(c) || onWay.has(c)) return;
      if (!asked.includes(c) && (c.state !== 'idle' || (this.fresh(c) && !this.lost(c, name)))) return;
      onWay.add(c);
      for (const [x, n] of this.sources(c)) if (!(asked.includes(x) && asked.indexOf(x) > asked.indexOf(c) && asked.includes(c))) add(x, n);
      out.push(c);
    };
    for (const c of asked) add(c);
    return out;
  }
  // the first step that is not done
  next() { return this.cells().find(c => c.kind === 'code' && c.source.trim() && c.info && c.state === 'idle' && !this.fresh(c)) || null; }
}
