// What a cell has produced: text, pictures, errors, and the replays, learning curves and scores that the page draws itself.
import { Arena } from './arena.js';
import { Chart, compact } from './chart.js';
import { h, icon, PLAY, PAUSE, duration } from './util.js';

const NS = 'http://www.w3.org/2000/svg';
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const digits = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)).replace(/^-(0(\.0+)?)$/, '$1');

// The arena of the Swarm Lab, for worlds of any kind: walls, several nests and lights, groups of robots, no outer wall.
class World extends Arena {
  show(data, keepTime) {
    this.frame(data);
    super.show(data, keepTime);
  }
  readColours() {
    super.readColours();
    this.stone = this.c.wall;
    if (this.data) this.frame(this.data);
  }
  frame(data) { this.c.wall = data.open ? css('--line') : this.stone; }
  paint(scene, up, side) {
    const { g, px, robots } = scene, d = this.data;
    const disc = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); };
    g.fillStyle = this.stone;
    if (!side) for (const [x, y, w, t] of d.walls) g.fillRect(x - w / 2, y - t / 2, w, t);
    for (const [x, y, z, r] of d.nests) {
      disc(x, up({ y, z }), r); g.fillStyle = this.c.nest; g.fill();
      g.strokeStyle = this.c.food; g.lineWidth = 1.5 * px; g.stroke();
    }
    d.lights.forEach(([x, y, r], k) => {
      if (d.light_pos) [x, y] = [0, 1].map(i => d.light_pos[2 * (scene.now * d.lights.length + k) + i] / 1000);
      const glow = g.createRadialGradient(x, y, r, x, y, r * 11);
      glow.addColorStop(0, this.c.lamp + '88'); glow.addColorStop(1, this.c.lamp + '00');
      disc(x, y, r * 11); g.fillStyle = glow; g.fill();
      disc(x, y, r); g.fillStyle = this.c.lamp; g.fill();
    });
    super.paint(scene, up, side);
    const r = Math.max(d.radius, 5.5 * px);
    robots.forEach((p, n) => {              // the other groups of robots
      const k = d.groups[n] % 3;
      if (!k || this.failed(n).stopped || this.failed(n).blind) return;
      disc(p.x, up(p), r * 0.82); g.fillStyle = css(`--series-${k + 1}`); g.fill();
      if (!side) { g.beginPath(); g.moveTo(p.x + Math.cos(p.o) * r * 0.2, p.y + Math.sin(p.o) * r * 0.2); g.lineTo(p.x + Math.cos(p.o) * r * 0.82, p.y + Math.sin(p.o) * r * 0.82); g.lineWidth = 2 * px; g.strokeStyle = this.c.ink; g.stroke(); }
      if (d.carry[scene.now * d.robots + n]) { disc(p.x, up(p), r * 0.5); g.fillStyle = this.c.food; g.fill(); }
    });
  }
}

class Player {
  constructor(play) {
    this.canvas = h('canvas', { 'aria-label': 'The robots in the arena. Click a robot to see what it senses.' });
    this.button = h('button', { type: 'button', class: 'play', onclick: () => this.play(!this.arena.playing) });
    this.time = h('input', { type: 'range', min: 0, step: 'any', value: 0, 'aria-label': 'Time in the trial', oninput: e => { this.play(false); this.arena.seek(+e.target.value); } });
    this.clock = h('output');
    this.rate = h('select', { 'aria-label': 'Playback speed', onchange: e => { this.arena.rate = +e.target.value; } },
      ...[1, 2, 4, 8].map(r => h('option', { value: r, selected: r === 4 }, `${r}×`)));
    this.robot = h('div', { class: 'robot', hidden: true });
    this.stage = h('div', { class: 'stage' }, h('div', { class: 'floor' }, this.canvas), this.robot);
    this.dom = h('div', { class: 'player' }, this.stage, h('div', { class: 'bar' }, this.button, this.time, this.clock, this.rate));
    this.arena = new World(this.canvas);
    this.arena.onframe = () => this.frame();
    this.arena.onselect = () => this.look();
    this.arena.onend = () => { if (this.next) { this.arena.show(this.next); this.next = null; this.look(); } };
    this.play(play && this.arena.playing);
    // arenas that nobody sees do not play
    this.wanted = this.arena.playing;
    new IntersectionObserver(([e]) => { this.arena.playing = this.wanted && e.isIntersecting; }).observe(this.canvas);
  }
  play(on) {
    this.wanted = this.arena.playing = on;
    this.button.replaceChildren(icon(on ? PAUSE : PLAY));
    this.button.setAttribute('aria-label', on ? 'Pause' : 'Play');
  }
  show(data) {
    if (this.arena.data && this.wanted) this.next = data;      // after this trial, not in the middle of it
    else { this.arena.show(data, Boolean(this.arena.data)); this.look(); }
    this.time.max = data.seconds;
  }
  frame() {
    const a = this.arena;
    this.time.value = a.t;
    this.clock.textContent = `${a.t.toFixed(0)} of ${+a.data.seconds.toFixed(0)} s`;
    this.onscore?.(a.score());
    if (this.meters) {
      const now = a.inside(a.selected), all = [...now.sensors, ...now.actions].flat();
      this.meters.forEach(([bar, signed], k) => {
        const v = Math.max(signed ? -1 : 0, Math.min(1, all[k]));
        bar.style.setProperty('--from', (signed ? 50 + Math.min(0, v) * 50 : 0) + '%');
        bar.style.setProperty('--w', Math.abs(v) * (signed ? 50 : 100) + '%');
      });
    }
  }
  look() {                                   // the panel of the robot that was clicked
    const a = this.arena, d = a.data, n = a.selected;
    this.robot.hidden = n < 0;
    this.stage.classList.toggle('inside', n >= 0);
    this.meters = null;
    if (n < 0) return;
    const meters = [];
    const part = x => [h('h5', {}, x.name), ...x.labels.map((label, k) => {
      const bar = h('i');
      meters.push([bar, x.signed[k]]);
      return h('div', { class: 'meter' }, h('span', {}, label), bar);
    })];
    this.robot.replaceChildren(h('h4', {}, `Robot ${n} senses`), ...d.sensors.flatMap(part), ...d.actions.flatMap(part));
    this.meters = meters;
    this.frame();
  }
}

const score = () => { const value = h('strong'), label = h('span', { class: 'soft' }); return { value, label, dom: h('div', { class: 'result-score' }, value, label) }; };

class ReplayView {
  constructor(data, fresh) {
    const s = this.last = score();
    this.about = h('span', { class: 'soft' });
    this.notes = h('ul', { class: 'notes', hidden: true });
    this.title = h('b');
    this.player = new Player(fresh);
    this.player.onscore = v => { s.value.textContent = digits(v); s.label.textContent = 'score so far'; };
    this.dom = h('div', { class: 'result' }, h('div', { class: 'result-head' }, h('div', {}, this.title, this.about), s.dom), this.player.dom, this.notes);
    this.update(data);
  }
  update(d) {
    this.title.textContent = d.title;
    this.about.textContent = `${d.robots} ${d.robots === 1 ? 'robot' : 'robots'}, layout ${d.seed}. Click a robot to see what it senses.`;
    this.notes.replaceChildren(...(d.notes || []).map(t => h('li', {}, t))); this.notes.hidden = !d.notes?.length;
    this.player.show(d);
  }
}

const moment = method => r => method === 'evolution' ? `generation ${r.k + 1}` : `${compact(r.x)} steps`;
const lines = list => list.map((t, k) => ({ name: t.name, slot: k + 1, rows: t.rows, main: !k, marker: null, moment: moment(t.method),
  band: t.method === 'evolution' ? ['average'] : ['from', 'to'] }));

class TrainingView {
  constructor(data, fresh) {
    this.fresh = fresh;
    this.s = score();
    this.title = h('b'); this.about = h('span', { class: 'soft' });
    this.curve = h('div', { class: 'curve' });
    this.pair = h('div', { class: 'pair' }, this.curve);
    this.dom = h('div', { class: 'result' }, h('div', { class: 'result-head' }, h('div', {}, this.title, this.about), this.s.dom), this.pair);
    this.chart = new Chart(this.curve);
    this.update(data);
  }
  update(d) {
    const n = d.rows.length, unit = d.method === 'evolution' ? 'generation' : 'round', last = d.rows.at(-1);
    const done = d.total ? `${n} of ${d.total} generations` : `${n} ${unit}${n === 1 ? '' : 's'}`;
    this.title.textContent = d.name;
    this.about.textContent = d.state === 'training' ? (n ? `Training: ${done}, ${duration(d.seconds)}` : 'Getting ready to train')
      : `${d.state === 'stopped' ? 'Stopped after' : 'Trained for'} ${done}, ${duration(d.seconds)}`;
    this.s.value.textContent = last ? digits(last.score) : '';
    this.s.label.textContent = last ? (d.method === 'evolution' ? 'best of the last generation' : 'average of the last round') : '';
    this.chart.set({ series: lines([d]), axis: 'x', format: digits, empty: 'The learning curve appears here.' });
    if (d.replay) {
      if (!this.player) { this.player = new Player(this.fresh); this.pair.append(this.player.dom); }
      this.player.show(d.replay);
    }
  }
}

class CurvesView {
  constructor(d) {
    const box = h('div', { class: 'curve' });
    this.dom = h('div', { class: 'result' }, box);
    new Chart(box).set({ series: lines(d.series), axis: 'x', format: digits, empty: 'Nothing has been trained.' });
  }
}

class ScoresView {
  constructor(d) {
    const s = score(), low = d.scores[0], high = d.scores.at(-1);
    s.value.textContent = digits(d.mean); s.label.textContent = 'average score';
    const strip = h('div', { class: 'strip' });
    this.dom = h('div', { class: 'result' }, h('div', { class: 'result-head' },
      h('div', {}, h('b', {}, d.title), h('span', { class: 'soft' }, `Tested on ${d.scores.length} new layouts, one dot for each. Standard deviation ${digits(d.sd)}.`)), s.dom), strip);
    const draw = () => {
      const W = strip.clientWidth, H = 74, L = 14;
      if (!W) return;
      const svg = document.createElementNS(NS, 'svg');
      const el = (name, attrs, text) => { const e = document.createElementNS(NS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; svg.append(e); };
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', `Scores from ${digits(low)} to ${digits(high)}, ${digits(d.mean)} on average`);
      const X = v => high > low ? L + (v - low) / (high - low) * (W - 2 * L) : W / 2, r = d.scores.length > 150 ? 3 : 4, piles = new Map();
      el('line', { x1: L, x2: W - L, y1: 52, y2: 52 });
      for (const v of d.scores) {
        const slot = Math.round(X(v) / (2 * r + 1)), up = piles.get(slot) || 0;
        piles.set(slot, up + 1);
        el('circle', { cx: slot * (2 * r + 1), cy: 47 - Math.min(up * (2 * r + 1), 42), r, style: 'fill:var(--series-1)' });
      }
      el('line', { x1: X(d.mean), x2: X(d.mean), y1: 2, y2: 56, style: 'stroke:var(--ink);stroke-width:2' });
      el('text', { x: L, y: 69 }, digits(low));
      if (high > low) el('text', { x: W - L, y: 69, 'text-anchor': 'end' }, digits(high));
      strip.replaceChildren(svg);
    };
    new ResizeObserver(draw).observe(strip);
  }
}

export const replay = (data, fresh) => new ReplayView(data, fresh);
const VIEWS = { replay: ReplayView, training: TrainingView, curves: CurvesView, scores: ScoresView };
const OWN = /^application\/vnd\.pybotevolver\.(\w+)\+json$/;

// fresh: it has just been made, so it may play by itself
export function output(o, fresh, markdown) {
  if (o.output_type === 'stream') {
    const dom = h('pre', { class: o.name === 'stderr' ? 'stderr' : '' }, o.text);
    return { dom, update: x => { const end = dom.scrollTop + dom.clientHeight > dom.scrollHeight - 30; dom.textContent = x.text; if (end) dom.scrollTop = dom.scrollHeight; } };
  }
  if (o.output_type === 'error') {
    const trace = (Array.isArray(o.traceback) ? o.traceback.join('\n') : '').replace(/\x1b\[[\d;]*m/g, '');
    return { dom: h('div', { class: 'wrong-box' }, h('strong', {}, o.evalue ? `${o.ename}: ${o.evalue}` : o.ename),
      trace && h('details', {}, h('summary', {}, 'Where it happened'), h('pre', {}, trace))) };
  }
  const data = o.data || {}, own = Object.keys(data).find(k => VIEWS[k.match(OWN)?.[1]]);
  if (own) {
    try {
      const kind = own.match(OWN)[1], view = new VIEWS[kind](data[own], fresh);
      return { kind, get name() { return view.title?.textContent || ''; }, get score() { return view.s?.value.textContent || ''; }, get about() { return view.about?.textContent || ''; }, dom: view.dom, update: view.update && (x => { if (x.data[own]) view.update(x.data[own]); }) };
    } catch (e) { console.error(e); }          // an old or damaged file: its text will do
  }
  const text = data['text/plain'] || '';
  for (const kind of ['image/png', 'image/jpeg', 'image/gif']) if (data[kind]) return { dom: h('img', { src: `data:${kind};base64,${data[kind].replace(/\s/g, '')}`, alt: text || 'Chart' }) };
  if (data['image/svg+xml']) return { dom: h('img', { src: 'data:image/svg+xml,' + encodeURIComponent(data['image/svg+xml']), alt: text || 'Drawing' }) };
  if (data['text/markdown']) return { dom: h('div', {}, ...markdown(data['text/markdown'])) };
  return { dom: h('pre', {}, text) };
}
