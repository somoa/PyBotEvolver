// Draws a recorded trial from above, and plays it.
const lerp = (a, b, t) => a + (b - a) * t;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export class Arena {
  constructor(canvas) {
    this.canvas = canvas;
    this.data = null;
    this.t = 0;              // seconds into the trial
    this.rate = 4;
    this.playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.selected = -1;
    this.onframe = () => {};
    this.onend = () => {};
    this.onselect = () => {};
    this.readColours();
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { this.readColours(); this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener('click', e => this.pick(e));
    let last = 0;
    const tick = now => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (this.playing && this.data) this.advance(dt * this.rate);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  readColours() {
    this.c = {};
    for (const k of ['floor', 'wall', 'line', 'ink', 'soft', 'series-1', 'series-2', 'lamp', 'food', 'nest', 'panel']) this.c[k] = css('--' + k);
  }

  show(data, keepTime = false) {
    this.data = data;
    if (!keepTime) this.t = 0;
    this.t = Math.min(this.t, data.seconds);
    if (this.selected >= data.robots) this.select(-1);
    this.draw();
  }

  advance(dt) {
    if (this.t >= this.data.seconds) { this.t = 0; this.onend(); }
    else this.t = Math.min(this.data.seconds, this.t + dt);
    this.draw();
  }

  seek(t) { this.t = t; this.draw(); }

  select(i) { this.selected = i; this.onselect(i); this.draw(); }

  // position in the recording: frame before, and how far towards the next one
  at() {
    const f = this.t / this.data.seconds * (this.data.frames - 1), i = Math.min(this.data.frames - 2, Math.floor(f));
    return [i, f - i];
  }

  robot(n) {
    const d = this.data, [i, u] = this.at(), a = (i * d.robots + n) * 3, b = a + d.robots * 3;
    let turn = (d.pose[b + 2] - d.pose[a + 2]) / 100;
    turn -= Math.round(turn / (2 * Math.PI)) * 2 * Math.PI;
    return { x: lerp(d.pose[a], d.pose[b], u) / 1000, y: lerp(d.pose[a + 1], d.pose[b + 1], u) / 1000, o: d.pose[a + 2] / 100 + turn * u };
  }

  // what robot n senses and does now: {sensors: [[...]], left, right} with sensors 0..1 and wheels -1..1
  inside(n) {
    const d = this.data, [i, u] = this.at(), f = u > 0.5 ? i + 1 : i;
    const total = d.sensors.reduce((s, x) => s + x.n, 0);
    let k = (f * d.robots + n) * total;
    const sensors = d.sensors.map(s => { const v = d.values.slice(k, k + s.n).map(x => x / 100); k += s.n; return v; });
    const w = (f * d.robots + n) * 2;
    return { sensors, left: d.wheels[w] / 1000 / d.speed, right: d.wheels[w + 1] / 1000 / d.speed };
  }

  score() { const [i, u] = this.at(); return lerp(this.data.score[i], this.data.score[i + 1], u); }

  pick(e) {
    if (!this.data) return;
    const r = this.canvas.getBoundingClientRect(), s = r.width / this.span();
    let best = -1, near = 24;
    for (let n = 0; n < this.data.robots; n++) {
      const p = this.robot(n), d = Math.hypot(r.width / 2 + p.x * s - (e.clientX - r.left), r.height / 2 - p.y * s - (e.clientY - r.top));
      if (d < near) { near = d; best = n; }
    }
    this.select(best === this.selected ? -1 : best);
  }

  span() { return this.data.size + 0.16; }

  draw() {
    const cv = this.canvas, box = cv.clientWidth, dpr = devicePixelRatio || 1, d = this.data;
    if (!box || !d) return;
    if (cv.width !== Math.round(box * dpr)) cv.width = cv.height = Math.round(box * dpr);
    const g = cv.getContext('2d'), c = this.c, s = box * dpr / this.span();
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, cv.width, cv.height);
    g.setTransform(s, 0, 0, -s, cv.width / 2, cv.height / 2);   // metres, y up
    const px = dpr / s, half = d.size / 2;
    const disc = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); };

    g.fillStyle = c.wall;
    g.fillRect(-half - 0.06, -half - 0.06, d.size + 0.12, d.size + 0.12);
    g.fillStyle = c.floor;
    g.fillRect(-half, -half, d.size, d.size);
    g.save();
    g.beginPath(); g.rect(-half, -half, d.size, d.size); g.clip();

    if (d.nest) {
      disc(0, 0, d.nest); g.fillStyle = c.nest; g.fill();
      g.strokeStyle = c.food; g.lineWidth = 1.5 * px; g.stroke();
    }
    if (d.light) {
      const { x, y, r } = d.light, glow = g.createRadialGradient(x, y, r, x, y, r * 11);
      glow.addColorStop(0, c.lamp + '88'); glow.addColorStop(1, c.lamp + '00');
      disc(x, y, r * 11); g.fillStyle = glow; g.fill();
      disc(x, y, r); g.fillStyle = c.lamp; g.fill();
    }
    const robots = [];
    for (let n = 0; n < d.robots; n++) robots.push(this.robot(n));
    const [i, u] = this.at(), now = u > 0.5 ? i + 1 : i;
    const colour = n => d.controllers === 2 && n % 2 ? c['series-2'] : c['series-1'];

    if (d.watch) robots.forEach((p, n) => { disc(p.x, p.y, d.watch); g.globalAlpha = 0.16; g.fillStyle = colour(n); g.fill(); g.globalAlpha = 1; });

    if (this.selected >= 0 && this.selected < d.robots) this.drawSenses(g, robots[this.selected], px);

    g.fillStyle = c.food;
    for (let p = 0; p < d.prey; p++) {
      const a = (i * d.prey + p) * 2, b = a + d.prey * 2, f = now === i ? a : b;
      if (d.prey_pos[f] === 99999) continue;
      const jump = Math.hypot(d.prey_pos[b] - d.prey_pos[a], d.prey_pos[b + 1] - d.prey_pos[a + 1]) > 200;
      const x = jump ? d.prey_pos[f] : lerp(d.prey_pos[a], d.prey_pos[b], u), y = jump ? d.prey_pos[f + 1] : lerp(d.prey_pos[a + 1], d.prey_pos[b + 1], u);
      disc(x / 1000, y / 1000, 0.032); g.fill();
    }
    robots.forEach((p, n) => {
      const r = d.radius, k = now * d.robots + n;
      disc(p.x, p.y, r); g.fillStyle = colour(n); g.fill();
      g.lineWidth = (n === this.selected ? 2.5 : 1) * px; g.strokeStyle = n === this.selected ? c.ink : c.floor; g.stroke();
      g.beginPath(); g.moveTo(p.x + Math.cos(p.o) * r * 0.2, p.y + Math.sin(p.o) * r * 0.2);
      g.lineTo(p.x + Math.cos(p.o) * r * 1.5, p.y + Math.sin(p.o) * r * 1.5);
      g.lineWidth = 2 * px; g.strokeStyle = c.ink; g.stroke();
      if (d.hits[k]) { disc(p.x, p.y, r * 1.5); g.lineWidth = 1.5 * px; g.strokeStyle = c.ink; g.setLineDash([3 * px, 3 * px]); g.stroke(); g.setLineDash([]); }
      if (d.carry[k]) { disc(p.x, p.y, 0.032); g.fillStyle = c.food; g.fill(); g.lineWidth = 1.5 * px; g.strokeStyle = c.floor; g.stroke(); }
    });
    g.restore();
    this.onframe();
  }

  drawSenses(g, p, px) {
    const d = this.data, now = this.inside(this.selected);
    d.sensors.forEach((s, k) => {
      if (!s.angles) return;
      s.angles.forEach((a, j) => {
        const v = now.sensors[k][j], from = p.o + a - s.opening / 2;
        g.beginPath(); g.moveTo(p.x, p.y); g.arc(p.x, p.y, s.range, from, from + s.opening); g.closePath();
        g.globalAlpha = v * 0.4; g.fillStyle = s.name === 'Light' ? this.c.lamp : s.name === 'Food' || s.name === 'Nest' ? this.c.food : this.c.soft; g.fill();
        g.globalAlpha = 0.35; g.lineWidth = px; g.strokeStyle = this.c.soft; g.stroke(); g.globalAlpha = 1;
      });
    });
  }
}
