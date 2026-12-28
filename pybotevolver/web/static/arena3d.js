// Draws the trial that an Arena plays in 3D. Units are metres, as in the simulator: x and y along the
// floor, z up. three.js is large, so app.js loads this file only when somebody asks for the 3D view.
import * as T from './three.js';

const HIGH = 0.002;                          // what lies on the floor is this share of the arena above it, layer by layer

// ---------------------------------------------------------------- robots
// Each function builds a robot that looks along x. Ground robots stand on z = 0, flying ones are centred on it.
// `body` is the material with the colour of its controller.
const mesh = (geometry, material, x = 0, y = 0, z = 0) => { const m = new T.Mesh(geometry, material); m.position.set(x, y, z); return m; };
const upright = (r, height, top = r) => new T.CylinderGeometry(top, r, height, 32).rotateX(Math.PI / 2);
const wheel = (r, width) => new T.CylinderGeometry(r, r, width, 24);     // its axle lies along y
const box = (x, y, z) => new T.BoxGeometry(x, y, z);

const MODELS = {
  basic(r, body, m) {
    const g = new T.Group();
    g.add(mesh(upright(r, r * 0.8), body, 0, 0, r * 0.65), mesh(upright(r * 0.9, r * 0.16, r * 0.7), body, 0, 0, r * 1.13));
    for (const y of [-1, 1]) g.add(mesh(wheel(r * 0.45, r * 0.22), m.dark, 0, y * r * 0.92, r * 0.45));
    g.add(mesh(box(r * 0.5, r * 0.24, r * 0.1), m.light, r * 0.5, 0, r * 1.21), mesh(new T.SphereGeometry(r * 0.17, 16, 12), m.light, r * 0.93, 0, r * 0.7));
    return g;
  },
  thymio2(r, body, m) {                      // 11 cm wide, with a flat back, a round front and wheels at the back
    const g = new T.Group(), u = r / 0.055;
    const outline = more => {
      const s = new T.Shape(), side = 0.054 * u + more, back = -0.053 * u - more, front = 0.034 * u;
      s.moveTo(back, -side); s.lineTo(front, -side); s.quadraticCurveTo(front + 0.042 * u + 2 * more, 0, front, side); s.lineTo(back, side); s.closePath();
      return s;
    };
    const slab = (more, height) => new T.ExtrudeGeometry(outline(more), { depth: height, bevelEnabled: false, curveSegments: 20 });
    g.add(mesh(slab(0, 0.036 * u), m.light, 0, 0, 0.008 * u), mesh(slab(-0.002 * u, 0.009 * u), body, 0, 0, 0.044 * u));
    for (const y of [-1, 1]) g.add(mesh(wheel(0.021 * u, 0.012 * u), m.dark, -0.025 * u, y * 0.0505 * u, 0.021 * u));
    for (const [x, y] of [[0.037, 0.0485], [0.050, 0.0255], [0.0545, 0], [0.050, -0.0255], [0.037, -0.0485]]) g.add(mesh(box(0.004 * u, 0.011 * u, 0.008 * u), m.dark, x * u, y * u, 0.032 * u));
    for (const a of [0, 1, 2, 3]) g.add(mesh(upright(0.005 * u, 0.002 * u), m.dark, (0.012 + 0.014 * Math.cos(a * Math.PI / 2)) * u, 0.014 * Math.sin(a * Math.PI / 2) * u, 0.054 * u));
    return g;
  },
  epuck2(r, body, m) {
    const g = new T.Group();
    g.add(mesh(upright(r * 0.92, r * 0.95), body, 0, 0, r * 0.7), mesh(upright(r, r * 0.07), m.board, 0, 0, r * 1.21), mesh(upright(r * 0.7, r * 0.14), body, 0, 0, r * 1.31));
    for (const y of [-1, 1]) g.add(mesh(wheel(r * 0.58, r * 0.1), m.dark, 0, y * r * 0.8, r * 0.58));
    for (let k = 0; k < 8; k++) { const a = (k + 0.5) * Math.PI / 4; g.add(mesh(box(r * 0.12, r * 0.12, r * 0.08), m.light, r * 0.86 * Math.cos(a), r * 0.86 * Math.sin(a), r * 1.28)); }
    g.add(mesh(new T.SphereGeometry(r * 0.17, 16, 12), m.light, r * 0.9, 0, r * 0.85), mesh(box(r * 0.4, r * 0.14, r * 0.05), m.light, r * 0.4, 0, r * 1.39));     // the camera, and a line that points ahead
    return g;
  },
  kilobot(r, body, m) {                      // a battery on a round board with three thin legs
    const g = new T.Group();
    g.add(mesh(upright(r, r * 0.12), m.board, 0, 0, r * 0.95), mesh(upright(r * 0.82, r * 0.5), body, 0, 0, r * 1.3), mesh(upright(r * 0.3, r * 0.05), m.light, -r * 0.3, 0, r * 1.57));
    for (const a of [0, 2.1, -2.1]) g.add(mesh(upright(r * 0.05, r * 0.95), m.light, r * 0.9 * Math.cos(a), r * 0.9 * Math.sin(a), r * 0.475));
    g.add(mesh(box(r * 0.5, r * 0.18, r * 0.06), m.light, r * 0.45, 0, r * 1.58));
    return g;
  },
  crazyflie(r, body, m) {                    // four rotors at the corners; the front lies between two of them
    const g = new T.Group(), u = r / 0.07;
    g.add(mesh(box(0.034 * u, 0.026 * u, 0.006 * u), m.dark), mesh(box(0.03 * u, 0.02 * u, 0.009 * u), body, 0, 0, 0.0075 * u), mesh(box(0.014 * u, 0.009 * u, 0.007 * u), m.light, 0.021 * u, 0, 0.003 * u));
    g.rotors = [];
    for (const a of [1, 3, 5, 7]) {
      const x = 0.047 * u * Math.cos(a * Math.PI / 4), y = 0.047 * u * Math.sin(a * Math.PI / 4);
      const arm = mesh(box(0.047 * u, 0.006 * u, 0.004 * u), m.dark, x / 2, y / 2, 0);
      arm.rotation.z = a * Math.PI / 4;
      const rotor = mesh(box(0.043 * u, 0.005 * u, 0.0012 * u), body, x, y, 0.0125 * u);
      g.add(arm, mesh(upright(0.0045 * u, 0.018 * u), body, x, y, 0.002 * u), rotor, mesh(upright(0.0228 * u, 0.0006 * u), m.blur, x, y, 0.0125 * u));
      g.rotors.push(rotor);
    }
    return g;
  },
};

// ---------------------------------------------------------------- shapes
// part of a flat ring around the origin, cut into `dashes`
function ring(inner, outer, dashes = 1) {
  const at = [], index = [], steps = Math.ceil(72 / dashes), fill = dashes > 1 ? 0.6 : 1;
  for (let d = 0; d < dashes; d++) for (let i = 0; i <= steps; i++) {
    const a = 2 * Math.PI * (d + fill * i / steps) / dashes, k = at.length / 3;
    at.push(inner * Math.cos(a), inner * Math.sin(a), 0, outer * Math.cos(a), outer * Math.sin(a), 0);
    if (i < steps) index.push(k, k + 1, k + 3, k, k + 3, k + 2);
  }
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(new Float32Array(at), 3));
  g.setIndex(index);
  return g;
}

function drawing(size, paint) {              // a texture made by drawing on a canvas
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  paint(cv.getContext('2d'), size);
  const t = new T.CanvasTexture(cv);
  t.colorSpace = T.SRGBColorSpace;
  return t;
}

// ---------------------------------------------------------------- the view
export class Arena3D {
  constructor(canvas, arena) {
    this.canvas = canvas;
    this.arena = arena;
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });     // throws when the browser has no WebGL
    this.renderer.shadowMap.enabled = true;
    this.renderer.localClippingEnabled = true;
    this.camera = new T.PerspectiveCamera(32, 1, 0.1, 100);
    this.camera.up.set(0, 0, 1);
    this.follow = false;
    this.onmove = () => {};
    const c = this.controls = new T.OrbitControls(this.camera, canvas);
    c.maxPolarAngle = Math.PI / 2 - 0.03;                 // never from under the floor
    c.zoomToCursor = true;
    c.touches.TWO = T.TOUCH.DOLLY_ROTATE;
    canvas.style.touchAction = 'pan-y';                   // on a phone, a finger moving up or down still scrolls the page
    c.addEventListener('change', () => { if (!this.busy) { this.onmove(); this.draw(); } });
    new ResizeObserver(() => this.draw()).observe(canvas);
    let down = null;
    canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener('click', e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) this.pick(e); });
    canvas.addEventListener('keydown', e => this.key(e));
    canvas.addEventListener('webglcontextrestored', () => this.draw());
  }

  // ---- camera
  reset() {
    const d = this.arena.data, tall = d.z ? d.ceiling : 0, a = 0.92;
    const far = (d.size * 0.5 * Math.SQRT2 + tall * 0.35) / Math.sin(this.camera.fov / 2 * Math.PI / 180) * (d.z ? 0.9 : 0.78);
    this.busy = true;
    this.controls.target.set(0, 0, tall * 0.42);
    this.camera.position.set(-0.14 * far * Math.cos(a), -0.99 * far * Math.cos(a), far * Math.sin(a) * (d.z ? 0.62 : 1)).add(this.controls.target);
    this.controls.minDistance = d.radius * 5;
    this.controls.maxDistance = far * 1.8;
    this.camera.near = d.radius;
    this.camera.far = far * 4;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.busy = false;
    this.draw();
  }

  key(e) {
    const turn = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.07], ArrowDown: [0, 0.07] }[e.key];
    const zoom = { '+': 0.9, '=': 0.9, '-': 1 / 0.9 }[e.key];
    if (!turn && !zoom || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    const { target, minDistance, maxDistance, maxPolarAngle } = this.controls, arm = this.camera.position.clone().sub(target);
    const flat = Math.hypot(arm.x, arm.y), [dt, dp] = turn || [0, 0];
    const around = Math.atan2(arm.y, arm.x) + dt, from = Math.min(maxPolarAngle, Math.max(0.01, Math.atan2(flat, arm.z) + dp));
    const far = Math.min(maxDistance, Math.max(minDistance, arm.length() * (zoom || 1)));
    this.camera.position.set(far * Math.sin(from) * Math.cos(around), far * Math.sin(from) * Math.sin(around), far * Math.cos(from)).add(target);
    this.controls.update();
  }

  pick(e) {
    const d = this.arena.data;
    if (!d) return;
    const r = this.canvas.getBoundingClientRect(), at = new T.Vector3();
    let best = -1, near = 24;
    for (let n = 0; n < d.robots; n++) {
      const p = this.arena.robot(n);
      at.set(p.x, p.y, d.z ? p.z : d.radius).project(this.camera);
      const away = Math.hypot((at.x + 1) / 2 * r.width + r.left - e.clientX, (1 - at.y) / 2 * r.height + r.top - e.clientY);
      if (away < near) { near = away; best = n; }
    }
    this.arena.select(best === this.arena.selected ? -1 : best);
  }

  // ---- scene
  build() {                                  // everything that stays the same during a trial
    const d = this.arena.data, c = this.arena.c, half = d.size / 2, high = d.size * HIGH;
    this.scene?.traverse(o => { o.geometry?.dispose(); for (const m of [o.material].flat()) if (m) { m.map?.dispose(); m.dispose(); } o.shadow?.dispose(); if (o.isInstancedMesh) o.dispose(); });
    const s = this.scene = new T.Scene();
    this.data = d; this.colours = c; this.senses = null; this.sensing = -1;
    // as in the flat view, robots and food in a big arena are drawn a little larger than they are
    this.r = Math.max(d.radius, d.size * (d.z ? 0.018 : 0.0115));
    const lit = (color, more) => new T.MeshStandardMaterial({ color, roughness: 0.65, ...more });
    const plain = (color, more) => new T.MeshBasicMaterial({ color, side: T.DoubleSide, depthWrite: false, transparent: true, ...more });
    // what sensors see goes no further than the walls
    const cut = d.size / 2 + 1e-4, V = (x, y, z) => new T.Vector3(x, y, z);
    this.clip = [new T.Plane(V(1, 0, 0), cut), new T.Plane(V(-1, 0, 0), cut), new T.Plane(V(0, 1, 0), cut), new T.Plane(V(0, -1, 0), cut)];
    if (d.z) this.clip = [...Array.from({ length: 12 }, (_, i) => new T.Plane(V(Math.cos(i * Math.PI / 6), Math.sin(i * Math.PI / 6), 0), cut)), new T.Plane(V(0, 0, 1), 0), new T.Plane(V(0, 0, -1), d.ceiling)];
    const flat = (geometry, material, layer, x = 0, y = 0) => { const m = mesh(geometry, material, x, y, high * layer); m.renderOrder = layer; s.add(m); return m; };

    // light: soft from everywhere, and a sun, almost straight above flying robots, so that their shadows show where they are
    s.add(new T.HemisphereLight(0xffffff, 0x9aa3ad, 2.1));
    const sun = new T.DirectionalLight(0xffffff, 1.9), reach = half * 1.5, top = (d.ceiling || 0) + d.size;
    sun.position.set((d.z ? -0.08 : -0.5) * top, (d.z ? 0.06 : 0.4) * top, top);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: top * 0.05, far: top * 1.6 });
    sun.shadow.normalBias = d.size * 0.0012;
    s.add(sun);

    // floor, with a line every so many centimetres, and walls
    const wall = this.arena.wall(), area = () => d.z ? new T.CircleGeometry(half, 96) : new T.PlaneGeometry(d.size, d.size);
    flat(area(), new T.MeshBasicMaterial({ color: c.floor }), 0);
    const step = d.size > 2.5 ? 1 : d.size > 1.2 ? 0.5 : 0.1, lines = [];
    for (let x = -Math.floor(half / step) * step; x < half; x += step) {
      const end = d.z ? Math.sqrt(Math.max(0, half * half - x * x)) : half;
      lines.push(V(x, -end, 0), V(x, end, 0), V(-end, x, 0), V(end, x, 0));
    }
    const grid = new T.LineSegments(new T.BufferGeometry().setFromPoints(lines), new T.LineBasicMaterial({ color: c.line, transparent: true }));
    grid.position.z = high; grid.renderOrder = 1; s.add(grid);
    const shade = flat(area(), new T.ShadowMaterial({ opacity: 0.3, transparent: true, depthWrite: false }), 6);
    shade.receiveShadow = true;
    const side = lit(c.wall), tall = Math.max(this.r * 1.1, d.size * 0.02);
    if (d.z) {
      const rim = new T.Shape().absarc(0, 0, half + wall, 0, 2 * Math.PI);
      rim.holes.push(new T.Shape().absarc(0, 0, half, 0, 2 * Math.PI, true));
      s.add(mesh(new T.ExtrudeGeometry(rim, { depth: tall, bevelEnabled: false, curveSegments: 96 }), side));
      s.add(mesh(ring(half - wall * 0.15, half + wall * 0.15), plain(c.wall, { opacity: 0.6 }), 0, 0, d.ceiling));     // the ceiling
    } else for (const k of [-1, 1]) {
      s.add(mesh(box(d.size + 2 * wall, wall, tall), side, 0, k * (half + wall / 2), tall / 2));
      s.add(mesh(box(wall, d.size, tall), side, k * (half + wall / 2), 0, tall / 2));
    }

    // things
    if (d.nest && d.z) {
      const { x, y, z, r } = d.nest;
      const ball = mesh(new T.SphereGeometry(r, 48, 32), new T.MeshLambertMaterial({ color: c.food, transparent: true, opacity: 0.2, depthWrite: false }), x, y, z);
      ball.renderOrder = 20;
      s.add(ball, mesh(ring(r * 0.985, r * 1.015), plain(c.food), x, y, z));
      flat(ring(r * 0.97, r), plain(c.food, { opacity: 0.45 }), 2, x, y);
    } else if (d.nest) {
      flat(new T.CircleGeometry(d.nest.r, 64), plain(c.nest), 2, d.nest.x, d.nest.y);
      flat(ring(d.nest.r - d.size * 0.0025, d.nest.r + d.size * 0.0025), plain(c.food), 3, d.nest.x, d.nest.y);
    }
    if (d.light) {
      const { x, y, r } = d.light, glow = drawing(256, (g, n) => {
        const fade = g.createRadialGradient(n / 2, n / 2, n / 22, n / 2, n / 2, n / 2);
        fade.addColorStop(0, c.lamp + '99'); fade.addColorStop(1, c.lamp + '00');
        g.fillStyle = fade; g.fillRect(0, 0, n, n);
      });
      flat(new T.PlaneGeometry(r * 22, r * 22), plain('#fff', { map: glow, clippingPlanes: this.clip }), 2, x, y);
      s.add(mesh(new T.SphereGeometry(r, 32, 24), new T.MeshStandardMaterial({ color: c.lamp, emissive: c.lamp, emissiveIntensity: 0.55 }), x, y, r));
    }
    for (const [x, y, z, r] of d.balls || []) {
      const ball = mesh(new T.SphereGeometry(r, 32, 24), lit(c.wall, { transparent: true, opacity: 0.72 }), x, y, z);
      ball.castShadow = true; s.add(ball);
    }
    this.bite = Math.max(d.food, d.size * 0.006);
    const food = lit(c.food);
    if (d.prey) {
      this.food = new T.InstancedMesh(new T.SphereGeometry(this.bite, 20, 14), food, d.prey);
      this.food.castShadow = true; this.food.frustumCulled = false; s.add(this.food);
    }

    // robots. A blind one is see-through, like the hollow one of the flat view.
    const parts = more => ({ dark: lit('#2b3036', more), light: lit('#e9ecef', more), board: lit('#2f6b4f', more) });
    const bodies = [c['series-1'], c['series-2']], ghost = { transparent: true, opacity: 0.28, depthWrite: false };
    this.paints = { well: bodies.map(x => lit(x)), blind: bodies.map(x => lit(x, ghost)), dead: lit(c.soft) };
    const blurs = bodies.map(x => lit(x, { transparent: true, opacity: 0.45, depthWrite: false })), solid = parts(), faint = parts(ghost), model = MODELS[d.robot] || MODELS.basic;
    const cross = drawing(64, (g, n) => {
      const line = (w, colour) => { g.lineWidth = w; g.strokeStyle = colour; g.lineCap = 'round'; g.beginPath(); g.moveTo(12, 12); g.lineTo(n - 12, n - 12); g.moveTo(n - 12, 12); g.lineTo(12, n - 12); g.stroke(); };
      line(18, c.panel); line(9, c.ink);
    });
    const rings = [ring(this.r * 1.45, this.r * 1.65, 10), ring(this.r * 1.35, this.r * 1.6)];
    this.robots = Array.from({ length: d.robots }, (_, n) => {
      const kind = d.controllers === 2 ? n % 2 : 0, whole = new T.Group();
      const make = (body, m) => { const g = model(this.r, body, { ...m, blur: blurs[kind] }); whole.add(g); return g; };
      const well = make(this.paints.well[kind], solid), blind = d.blinds?.[n] != null && make(this.paints.blind[kind], faint);
      const dead = d.stops?.[n] != null && make(this.paints.dead, solid);
      for (const g of [well, blind, dead]) g && g.traverse(o => { o.castShadow = o.isMesh && !blurs.includes(o.material); });
      const load = mesh(new T.SphereGeometry(Math.min(this.bite, this.r * 0.65), 20, 14), food, 0, 0, this.r * (d.z ? -0.5 : 1.75));
      load.castShadow = true;
      const mark = new T.Sprite(new T.SpriteMaterial({ map: cross, depthTest: false }));
      mark.scale.setScalar(this.r * 2.2); mark.position.z = this.r * 2.6; mark.renderOrder = 40;
      const [hit, chosen] = rings.map(g => { const m = mesh(g, plain(c.ink)); m.renderOrder = 8; return m; });
      whole.add(load, mark, hit, chosen);
      hit.position.z = chosen.position.z = d.z ? 0 : high * 5;
      s.add(whole);
      const watch = d.watch && flat(new T.CircleGeometry(d.watch, 64), plain(bodies[kind], { opacity: 0.16, clippingPlanes: this.clip }), 4);
      return { whole, well, blind, dead, load, mark, hit, chosen, watch };
    });
    if (d.z) {                               // from the chosen robot down to its place on the floor
      this.drop = mesh(upright(this.r * 0.05, 1), plain(c.ink, { opacity: 0.55 }));
      this.drop.renderOrder = 8;
      this.dropped = flat(ring(this.r * 0.9, this.r * 1.1), plain(c.ink, { opacity: 0.55 }), 7);
      s.add(this.drop);
    } else this.drop = this.dropped = null;

    // a new trial of the same arena keeps the camera where it was
    const place = [d.robot, d.size, !!d.z].join();
    if (place !== this.place) { this.place = place; this.reset(); }
  }

  // the shapes of what the chosen robot senses; they move with it, and `sense` colours them
  buildSenses() {
    const d = this.data, c = this.colours, g = this.senses = new T.Group(), tint = { LightTypeSensor: c.lamp, PreySensor: c.food, NestSensor: c.food };
    this.show = [];                          // for each sensor, a function that gets its values
    const see = (color, more) => new T.MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false, side: T.DoubleSide, clippingPlanes: this.clip, ...more });
    const edge = points => { const l = new T.Line(new T.BufferGeometry().setFromPoints(points), new T.LineBasicMaterial({ color: c.soft, transparent: true, opacity: 0.5, clippingPlanes: this.clip })); l.renderOrder = 6; return l; };
    const low = d.z ? 0 : d.size * HIGH * 5;
    for (const s of d.sensors) {
      const colour = tint[s.kind] || c.soft;
      if (s.beams) {
        const beams = s.beams.map(([x, y, z]) => {
          const towards = new T.Vector3(x, y, z), beam = mesh(upright(this.r * 0.06, 1), see(c.soft, { opacity: 0.9 })), end = mesh(new T.SphereGeometry(this.r * 0.2, 12, 8), see(c.soft, { opacity: 0.9 }));
          beam.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), towards);
          g.add(beam, end);
          return far => { beam.scale.z = Math.max(far, 1e-4); beam.position.copy(towards).multiplyScalar(far / 2); end.position.copy(towards).multiplyScalar(far); };
        });
        this.show.push(v => v.forEach((x, j) => beams[j]((1 - x) * s.range)));
      } else if (s.around) {
        const disc = mesh(new T.CircleGeometry(s.around, 64), see(c.soft), 0, 0, low);
        disc.renderOrder = 5;
        g.add(disc, mesh(ring(s.around * 0.99, s.around), see(c.soft, { opacity: 0.5 }), 0, 0, low));
        this.show.push(v => { disc.material.opacity = v[0] * 0.4; });
      } else if (s.angles && d.z) {          // in the air a sensor looks into a cone
        const wide = Math.tan(Math.min(s.opening / 2, 1.2)), long = s.range * Math.cos(Math.min(s.opening / 2, 1.2));
        const cones = s.angles.map((a, j) => {
          const up = s.elevations[j % s.layers], m = mesh(new T.ConeGeometry(long * wide, long, 40, 1, true).translate(0, -long / 2, 0), see(colour));
          m.quaternion.setFromUnitVectors(new T.Vector3(0, -1, 0), new T.Vector3(Math.cos(up) * Math.cos(a), Math.cos(up) * Math.sin(a), Math.sin(up)));
          m.renderOrder = 15;
          g.add(m);
          return m;
        });
        this.show.push(v => v.forEach((x, j) => { cones[j].visible = x > 0.01; cones[j].material.opacity = x * 0.1; }));
      } else if (s.angles) {
        const fans = s.angles.map((a, j) => {
          const [x, y] = s.places ? s.places[j] : [0, 0], from = a - s.opening / 2, steps = 40, V = (r, t) => new T.Vector3(x + r * Math.cos(t), y + r * Math.sin(t), low);
          const m = mesh(new T.CircleGeometry(s.range, steps, from, s.opening), see(colour), x, y, low);
          m.renderOrder = 5;
          g.add(m, edge([V(0, 0), ...Array.from({ length: steps + 1 }, (_, i) => V(s.range, from + s.opening * i / steps)), V(0, 0)]));
          return m;
        });
        this.show.push(v => v.forEach((x, j) => { fans[j].material.opacity = x * 0.4; }));
      } else this.show.push(() => {});
    }
    this.scene.add(g);
  }

  draw() {
    const cv = this.canvas, d = this.arena.data;
    if (!cv.clientWidth || !d || this.building) return;
    if (this.data !== d || this.colours !== this.arena.c) { this.building = true; this.build(); this.building = false; }
    const { robots, food, now } = this.arena.things(), chosen = this.arena.selected;

    robots.forEach((p, n) => {
      const it = this.robots[n], k = now * d.robots + n, { stopped, blind } = this.arena.failed(n);
      it.whole.position.set(p.x, p.y, p.z);
      it.whole.rotation.z = p.o;
      if (it.dead) it.dead.visible = stopped;
      if (it.blind) it.blind.visible = blind && !stopped;
      it.well.visible = !(stopped || blind);
      it.mark.visible = stopped;
      it.load.visible = !!d.carry[k];
      it.hit.visible = !!d.hits[k];
      it.chosen.visible = n === chosen;
      if (it.watch) { it.watch.position.x = p.x; it.watch.position.y = p.y; }
      for (const g of [it.well, it.blind]) if (g?.rotors) g.rotors.forEach((x, i) => { x.rotation.z = (i % 2 ? 1 : -1) * this.arena.t * 9 + i; });
    });
    if (d.prey) {
      const at = new T.Matrix4();
      food.forEach((p, i) => this.food.setMatrixAt(i, at.makeTranslation(p.x, p.y, d.z ? p.z : this.bite)));
      this.food.count = food.length;
      this.food.instanceMatrix.needsUpdate = true;
    }

    const p = robots[chosen];
    if (this.senses && (!p || this.sensing !== chosen)) { this.scene.remove(this.senses); this.senses.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); this.senses = null; }
    if (p) {
      if (!this.senses) { this.buildSenses(); this.sensing = chosen; }
      this.senses.position.set(p.x, p.y, p.z);
      this.senses.rotation.z = p.o;
      const values = this.arena.inside(chosen).sensors;
      this.show.forEach((f, k) => f(values[k]));
    }
    if (this.drop) {
      this.drop.visible = this.dropped.visible = !!p;
      if (p) { this.drop.position.set(p.x, p.y, p.z / 2); this.drop.scale.z = Math.max(p.z, 1e-3); this.dropped.position.x = p.x; this.dropped.position.y = p.y; }
    }
    this.busy = true;
    if (this.follow && p) {                  // the camera moves along with the chosen robot
      const move = new T.Vector3(p.x, p.y, d.z ? p.z : this.r).sub(this.controls.target);
      this.controls.target.add(move); this.camera.position.add(move);
    }
    this.controls.update();
    this.busy = false;

    const w = cv.clientWidth, h = cv.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
    const size = this.renderer.getDrawingBufferSize(new T.Vector2());
    if (size.x !== Math.floor(w * dpr) || size.y !== Math.floor(h * dpr)) {
      this.renderer.setPixelRatio(dpr); this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    }
    this.renderer.render(this.scene, this.camera);
  }
}
