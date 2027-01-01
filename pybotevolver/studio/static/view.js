// The robots beside the notebook. Trials and trainings are shown here, one at a time, and the cells that made them get a
// line that brings them back. On a narrow screen there is no room beside the notebook, so they stay in their cells.
import { $, h } from './util.js';
import { replay } from './results.js';

const MOVING = ['replay', 'training'];

export class View {
  constructor({ cells, wide, preview }) {
    Object.assign(this, { cells, wide, ask: preview, chosen: null, guessed: null, tried: null, first: null });
    $('view-pick').addEventListener('change', e => { this.chosen = this.all()[e.target.selectedIndex][1]; this.draw(); });
  }
  // put a new output where it belongs
  place(cell, v, fresh) {
    v.cell = cell;
    if (MOVING.includes(v.kind)) {
      v.stub = h('button', { type: 'button', class: 'stub', onclick: () => { this.chosen = v; this.draw(); } });
      cell.box.append(v.stub);
      if (fresh) this.chosen = v;
    }
    cell.box.append(v.dom);
    return v;
  }
  all() { return this.cells().flatMap(c => [...c.views.values()].filter(v => v.stub).map(v => [c, v])); }
  forget() { this.chosen = this.guessed = this.tried = this.first = null; this.draw(); }
  draw() {
    const all = this.all(), wide = this.wide();
    if (!all.some(([, v]) => v === this.chosen)) this.chosen = all.at(-1)?.[1] || null;
    const shown = this.tried || (this.chosen ? null : this.first);
    for (const [c, v] of all) {
      const here = wide && v === this.chosen && !shown;
      v.stub.hidden = !wide;
      v.stub.classList.toggle('shown', here);
      v.stub.replaceChildren(h('b', {}, v.name), h('span', {}, [v.score, here ? 'shown at the side' : 'show the robots'].filter(Boolean).join(', ')));
      if (!wide) { if (v.dom.parentNode !== c.box) v.stub.after(v.dom); } else if (!here) v.dom.remove();
    }
    const dom = shown ? shown.dom : wide ? this.chosen?.dom : null;
    $('view').hidden = !dom && !wide;
    if (!dom) $('view-body').replaceChildren(h('p', { class: 'soft' }, 'Your robots appear here once you have chosen them.'));
    else if ($('view-body').firstChild !== dom) $('view-body').replaceChildren(dom);
    const pick = $('view-pick');
    pick.hidden = Boolean(shown) || all.length < 2 || !wide;
    if (!pick.hidden) {
      pick.replaceChildren(...all.map(([c, v]) => h('option', {}, `${c.title.textContent}: ${v.name}`)));
      pick.selectedIndex = all.findIndex(([, v]) => v === this.chosen);
    }
  }
  // robots that nobody has trained, of the settings in a form. The answer to an older question is thrown away
  async show(setup, slot) {
    const key = setup && JSON.stringify(setup);
    if (this[slot + 'Key'] === key) return;
    this[slot + 'Key'] = key;
    if (!setup) { this[slot] = null; return this.draw(); }
    await new Promise(r => setTimeout(r, slot === 'tried' ? 250 : 0));
    if (this[slot + 'Key'] !== key) return;
    try {
      const data = await this.ask(JSON.parse(key));
      if (this[slot + 'Key'] !== key) return;
      this[slot] = replay({ ...data, title: slot === 'tried' ? 'These robots, before training' : 'Before training' }, true);
      this.draw();
    } catch { /* settings that do not go together yet */ }
  }
  trying(setup) { this.show(setup, 'tried'); }
  // before anything has run: the first experiment of the notebook, if it is still as its form wrote it
  guess() {
    const c = this.cells().find(x => x.metadata.studio?.tool === 'experiment' && x.metadata.studio.code === x.source);
    this.show(!this.all().length && c ? c.metadata.studio.values.setup : null, 'first');
  }
}
