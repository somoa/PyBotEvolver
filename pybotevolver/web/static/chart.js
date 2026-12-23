// Learning curves: one line per run, a crosshair that reads every run, click to watch that moment.
const NS = 'http://www.w3.org/2000/svg';
const el = (name, attrs, parent) => {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.append(e);
  return e;
};
export const compact = v => v >= 1e6 ? +(v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v < 1e4 ? 1 : 0) + 'K' : String(+v.toFixed(1));

function ticks(max, n) {
  const raw = max / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(m => m * p).find(s => s >= raw * 0.999);
  const out = [];
  for (let v = 0; v <= max * 1.0001; v += step) out.push(+v.toPrecision(12));
  return out;
}

export class Chart {
  constructor(box) {
    this.box = box;
    this.onpick = () => {};
    new ResizeObserver(() => this.render()).observe(box);
  }

  // series: [{name, slot, rows, main, marker}], axis: 'x' (robot steps) or 't' (seconds)
  set(state) { this.state = state; this.render(); }

  render() {
    const st = this.state;
    if (!st || !this.box.clientWidth) return;
    this.box.replaceChildren();
    const series = st.series.filter(s => s.rows.length);
    if (!series.length) {
      const p = document.createElement('p');
      p.className = 'empty'; p.textContent = st.empty;
      this.box.append(p);
      return;
    }
    const W = this.box.clientWidth, H = 210, L = 34, R = 12, T = 8, B = 34;
    const key = st.axis, all = series.flatMap(s => s.rows);
    const xmax = Math.max(...all.map(r => r[key]), 1e-9);
    const band = series.length === 1;
    let ymax = st.max ?? Math.max(...all.map(r => band ? r.high : r.score), 1);
    const yt = ticks(ymax, 4); if (yt.at(-1) < ymax * 0.999) yt.push(+(yt.at(-1) + yt[1]).toPrecision(12)); ymax = yt.at(-1);
    const low = Math.min(0, ...all.map(r => band ? r.low : r.score));
    const X = v => L + v / xmax * (W - L - R), Y = v => H - B - (v - low) / (ymax - low) * (H - T - B);
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Learning curve: ${series.map(s => `${s.name} reaches ${s.rows.at(-1).score.toFixed(2)}`).join(', ')}` });
    for (const v of yt) {
      el('line', { class: 'grid', x1: L, x2: W - R, y1: Y(v), y2: Y(v) }, svg);
      el('text', { x: L - 6, y: Y(v) + 4, 'text-anchor': 'end' }, svg).textContent = compact2(v);
    }
    const xt = ticks(xmax, 4);
    for (const v of xt) el('text', { x: X(v), y: H - B + 16, 'text-anchor': 'middle' }, svg).textContent = compact(v);
    el('text', { x: W - R, y: H - 3, 'text-anchor': 'end' }, svg).textContent = key === 'x' ? 'steps taken by all robots in training' : 'seconds of training';

    for (const s of series) {
      const colour = `var(--series-${s.slot})`;
      if (band && s.rows.length > 1) {
        const up = s.rows.map(r => `${X(r[key])},${Y(r.high)}`), down = s.rows.map(r => `${X(r[key])},${Y(r.low)}`).reverse();
        el('polygon', { points: up.concat(down).join(' '), style: `fill:${colour}`, opacity: 0.12 }, svg);
      }
      el('polyline', { class: 'line', points: s.rows.map(r => `${X(r[key])},${Y(r.score)}`).join(' '), style: `stroke:${colour}` }, svg);
      const m = s.main && s.rows.find(r => r.k === s.marker);
      const at = m || s.rows.at(-1);
      el('circle', { class: 'dot', cx: X(at[key]), cy: Y(at.score), r: 5, style: `fill:${colour}` }, svg);
    }
    const cross = el('line', { class: 'cross', y1: T, y2: H - B, visibility: 'hidden' }, svg);
    const hit = el('rect', { x: L, y: 0, width: W - L - R, height: H - B, fill: 'transparent', style: 'cursor:pointer' }, svg);
    const tip = document.createElement('div');
    tip.className = 'tip'; tip.hidden = true;
    const nearest = (s, v) => s.rows.reduce((a, b) => Math.abs(b[key] - v) < Math.abs(a[key] - v) ? b : a);
    const main = series.find(s => s.main) || series[0];
    const read = e => {
      const r = svg.getBoundingClientRect(), v = ((e.clientX - r.left) * W / r.width - L) / (W - L - R) * xmax, row = nearest(main, v);
      cross.setAttribute('x1', X(row[key])); cross.setAttribute('x2', X(row[key])); cross.setAttribute('visibility', 'visible');
      tip.replaceChildren(...series.map(s => {
        const q = nearest(s, row[key]), line = document.createElement('div'), k = document.createElement('i'), b = document.createElement('b');
        k.className = 'key'; k.style.background = `var(--series-${s.slot})`;
        b.textContent = st.format(q.score);
        line.append(k, b, ` ${s.name}, ${s.moment(q)}` + (band ? ` (${s.band[0]} ${st.format(q.low)}${s.band[1] ? `, ${s.band[1]} ${st.format(q.high)}` : ''})` : ''));
        return line;
      }));
      tip.hidden = false;
      const half = tip.offsetWidth / 2, x = Math.max(half, Math.min(W - half, X(row[key])));
      tip.style.left = x - half + 'px'; tip.style.top = -tip.offsetHeight - 2 + 'px';
      return row;
    };
    hit.addEventListener('pointermove', read);
    hit.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); });
    hit.addEventListener('click', e => { const row = read(e); if (main.main) this.onpick(row.k); });
    this.box.append(svg, tip);
    if (series.length > 1) {
      const legend = document.createElement('div');
      legend.className = 'legend';
      for (const s of series) {
        const item = document.createElement('span'), k = document.createElement('i');
        k.className = 'key'; k.style.background = `var(--series-${s.slot})`;
        item.append(k, s.name); legend.append(item);
      }
      this.box.append(legend);
    }
  }
}
const compact2 = v => String(+v.toFixed(2));
