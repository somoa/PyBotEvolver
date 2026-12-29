// Plays a recorded trial, and draws it from above, flying robots also from the side. With `space`, an
// Arena3D, it is drawn in 3D instead.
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
    this.space = null;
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
    this.fit();
    this.draw();
  }

  look(space) { this.space = space; if (this.data) { this.fit(); this.draw(); } }     // in 3D, or flat with null

  fit() { this.canvas.parentElement.style.setProperty('--shape', this.space ? 1.25 : this.span() / this.tall()); }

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
    return { x: lerp(d.pose[a], d.pose[b], u) / 1000, y: lerp(d.pose[a + 1], d.pose[b + 1], u) / 1000, o: d.pose[a + 2] / 100 + turn * u,
      z: d.z ? lerp(d.z[i * d.robots + n], d.z[(i + 1) * d.robots + n], u) / 1000 : 0 };
  }

  // what robot n senses and does now, in the order of data.sensors and data.actions
  inside(n) {
    const d = this.data, [i, u] = this.at(), row = (u > 0.5 ? i + 1 : i) * d.robots + n;
    const split = (list, size, from) => {
      let k = row * list.reduce((s, x) => s + size(x), 0);
      return list.map(x => from.slice(k, k += size(x)).map(v => v / 100));
    };
    return { sensors: split(d.sensors, s => s.n, d.values), actions: split(d.actions, a => a.labels.length, d.acts) };
  }

  // whether robot n has stopped, or lost its sensors, by now
  failed(n) { const by = list => list?.[n] != null && this.t >= list[n]; return { stopped: by(this.data.stops), blind: by(this.data.blinds) }; }

  score() { const [i, u] = this.at(); return lerp(this.data.score[i], this.data.score[i + 1], u); }

  pick(e) {
    if (!this.data) return;
    const r = this.canvas.getBoundingClientRect(), s = r.width / this.span(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = -1, near = 24;
    for (let n = 0; n < this.data.robots; n++) {
      const p = this.robot(n), side = this.data.z ? Math.hypot(r.width / 2 + p.x * s - x, (this.ground() - p.z) * s - y) : Infinity;
      const d = Math.min(side, Math.hypot(r.width / 2 + p.x * s - x, r.width / 2 - p.y * s - y));
      if (d < near) { near = d; best = n; }
    }
    this.select(best === this.selected ? -1 : best);
  }

  // sizes in metres: width of the picture, where the floor of the side view is, height of the picture
  wall() { return this.data.size * 0.015; }
  span() { return this.data.size + 2.6 * this.wall(); }
  ground() { return this.span() + 3 * this.wall() + this.data.ceiling; }
  tall() { return this.data.z ? this.ground() + 1.3 * this.wall() : this.span(); }

  // where every robot and food item is now
  things() {
    const d = this.data, [i, u] = this.at(), now = u > 0.5 ? i + 1 : i, robots = [], food = [];
    for (let n = 0; n < d.robots; n++) robots.push(this.robot(n));
    for (let p = 0; p < d.prey; p++) {
      const a = (i * d.prey + p) * 2, b = a + d.prey * 2, f = now === i ? a : b, at = d.prey_pos;
      if (at[f] === 99999) continue;
      const jump = Math.hypot(at[b] - at[a], at[b + 1] - at[a + 1]) > 200, t = jump ? now - i : u;
      food.push({ x: lerp(at[a], at[b], t) / 1000, y: lerp(at[a + 1], at[b + 1], t) / 1000, z: d.z ? lerp(d.prey_z[a / 2], d.prey_z[b / 2], t) / 1000 : 0 });
    }
    return { robots, food, now };
  }

  draw() {
    if (this.space) { if (this.data) { this.space.draw(); this.onframe(); } return; }
    const cv = this.canvas, box = cv.clientWidth, dpr = devicePixelRatio || 1, d = this.data;
    if (!box || !d) return;
    const width = Math.round(box * dpr), height = Math.round(width * this.tall() / this.span());
    if (cv.width !== width || cv.height !== height) { cv.width = width; cv.height = height; }
    const g = cv.getContext('2d'), c = this.c, s = width / this.span(), half = d.size / 2, wall = this.wall();
    const scene = { g, px: dpr / s, ...this.things() };
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, width, height);

    // from above, y up. A flying arena is round.
    const area = more => { g.beginPath(); if (d.z) g.arc(0, 0, half + more, 0, 2 * Math.PI); else g.rect(-half - more, -half - more, d.size + 2 * more, d.size + 2 * more); };
    g.setTransform(s, 0, 0, -s, width / 2, width / 2);
    area(wall); g.fillStyle = c.wall; g.fill();
    area(0); g.fillStyle = c.floor; g.fill();
    g.save(); area(0); g.clip();
    this.paint(scene, p => p.y, false);
    g.restore();

    if (d.z) {                              // from the side, height up
      g.setTransform(s, 0, 0, -s, width / 2, this.ground() * s);
      g.fillStyle = c.wall; g.fillRect(-half - wall, -wall, d.size + 2 * wall, d.ceiling + 2 * wall);
      g.fillStyle = c.floor; g.fillRect(-half, 0, d.size, d.ceiling);
      g.save(); g.beginPath(); g.rect(-half, 0, d.size, d.ceiling); g.clip();
      this.paint(scene, p => p.z, true);
      g.restore();
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.font = '12.5px system-ui, sans-serif'; g.fillStyle = c.soft; g.textBaseline = 'top';
      g.fillText('From above', 0, 0);
      g.fillText('From the side', 1.3 * wall * s / dpr + 8, (this.ground() - d.ceiling) * s / dpr + 7);
    }
    this.onframe();
  }

  // everything in the arena, seen along one axis; up(thing) is its vertical place in the picture
  paint({ g, px, robots, food, now }, up, side) {
    const d = this.data, c = this.c, r = Math.max(d.radius, 5.5 * px);
    const disc = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); };
    const colour = n => d.controllers === 2 && n % 2 ? c['series-2'] : c['series-1'];
    if (d.nest) {
      disc(d.nest.x, up(d.nest), d.nest.r); g.fillStyle = c.nest; g.fill();
      g.strokeStyle = c.food; g.lineWidth = 1.5 * px; g.stroke();
    }
    if (d.light) {
      const { x, y, r } = d.light, glow = g.createRadialGradient(x, y, r, x, y, r * 11);
      glow.addColorStop(0, c.lamp + '88'); glow.addColorStop(1, c.lamp + '00');
      disc(x, y, r * 11); g.fillStyle = glow; g.fill();
      disc(x, y, r); g.fillStyle = c.lamp; g.fill();
    }
    for (const [x, y, z, r] of d.balls || []) {
      disc(x, up({ y, z }), r); g.globalAlpha = 0.3; g.fillStyle = c.wall; g.fill();
      g.globalAlpha = 0.7; g.lineWidth = px; g.strokeStyle = c.wall; g.stroke(); g.globalAlpha = 1;
    }
    if (d.watch) robots.forEach((p, n) => { disc(p.x, p.y, d.watch); g.globalAlpha = 0.16; g.fillStyle = colour(n); g.fill(); g.globalAlpha = 1; });
    if (this.selected >= 0 && this.selected < d.robots) this.drawSenses(g, robots[this.selected], px, side);

    const bite = Math.max(d.food, 3 * px);
    g.fillStyle = c.food;
    for (const p of food) { disc(p.x, up(p), bite); g.fill(); }
    robots.forEach((p, n) => {
      const y = up(p), k = now * d.robots + n, dx = Math.cos(p.o) * r, dy = side ? 0 : Math.sin(p.o) * r;
      const { stopped, blind } = this.failed(n);
      disc(p.x, y, r); g.fillStyle = stopped ? c.soft : blind ? c.floor : colour(n); g.fill();
      if (blind && !stopped) { disc(p.x, y, r - 1.5 * px); g.lineWidth = 3 * px; g.strokeStyle = colour(n); g.stroke(); disc(p.x, y, r); }
      g.lineWidth = (n === this.selected ? 2.5 : 1) * px; g.strokeStyle = n === this.selected ? c.ink : c.floor; g.stroke();
      g.beginPath(); g.moveTo(p.x + dx * 0.2, y + dy * 0.2); g.lineTo(p.x + dx * 1.5, y + dy * 1.5);
      g.lineWidth = 2 * px; g.strokeStyle = c.ink; g.stroke();
      if (stopped) { const q = r * 1.25; g.beginPath(); g.moveTo(p.x - q, y - q); g.lineTo(p.x + q, y + q); g.moveTo(p.x - q, y + q); g.lineTo(p.x + q, y - q); g.lineWidth = 2.5 * px; g.strokeStyle = c.ink; g.stroke(); }
      if (d.hits[k]) { disc(p.x, y, r * 1.5); g.lineWidth = 1.5 * px; g.strokeStyle = c.ink; g.setLineDash([3 * px, 3 * px]); g.stroke(); g.setLineDash([]); }
      if (d.carry[k]) { disc(p.x, y, Math.min(bite, r * 0.65)); g.fillStyle = c.food; g.fill(); g.lineWidth = 1.5 * px; g.strokeStyle = c.floor; g.stroke(); }
    });
  }

  drawSenses(g, p, px, side) {
    const d = this.data, now = this.inside(this.selected), c = this.c, cos = Math.cos(p.o), sin = Math.sin(p.o);
    const tint = { LightTypeSensor: c.lamp, PreySensor: c.food, NestSensor: c.food };
    d.sensors.forEach((s, k) => {
      const values = now.sensors[k];
      if (s.beams) s.beams.forEach(([x, y, z], j) => {        // up and down show from the side, the others from above
        if (side !== (z !== 0)) return;
        const far = (1 - values[j]) * s.range;
        g.beginPath(); g.moveTo(p.x, side ? p.z : p.y);
        g.lineTo(p.x + (side ? 0 : (x * cos - y * sin) * far), side ? p.z + z * far : p.y + (x * sin + y * cos) * far);
        g.lineWidth = 1.5 * px; g.strokeStyle = c.soft; g.stroke();
      });
      if (side) return;
      const show = (v, colour) => {
        g.globalAlpha = v * 0.4; g.fillStyle = colour; g.fill();
        g.globalAlpha = 0.35; g.lineWidth = px; g.strokeStyle = c.soft; g.stroke(); g.globalAlpha = 1;
      };
      if (s.around) { g.beginPath(); g.arc(p.x, p.y, s.around, 0, 2 * Math.PI); show(values[0], c.soft); }
      if (s.angles) for (let j = 0; j < s.n; j += s.layers) {
        const [fx, fy] = s.places ? s.places[j] : [0, 0], x = p.x + fx * cos - fy * sin, y = p.y + fx * sin + fy * cos;
        const from = p.o + s.angles[j] - s.opening / 2;
        g.beginPath(); g.moveTo(x, y); g.arc(x, y, s.range, from, from + s.opening); g.closePath();
        show(Math.max(...values.slice(j, j + s.layers)), tint[s.kind] || c.soft);
      }
    });
  }
}
