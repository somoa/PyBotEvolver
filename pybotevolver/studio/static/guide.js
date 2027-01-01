// Help under a program, a score or a sensor. It asks first, then gives a hint, then a pattern with gaps, and never the answer.
import { h } from './util.js';

const asked = new Map();                 // how far someone has gone, for each question
const patternOf = (cell, text, name) => h('div', { class: 'pattern' }, h('pre', {}, text),
  h('p', { class: 'soft' }, text.includes('___') ? 'Fill in each ___ yourself.' : ''),
  h('button', { type: 'button', onclick: () => { cell.editor.into(name); cell.editor.insert(text); } }, 'Put it in my code'));

function question(cell, key, x, name, more) {
  const id = `${cell.id} ${key}`, level = asked.get(id) || 0, go = n => () => { asked.set(id, n); more(); };
  return h('div', { class: 'question' }, h('p', {}, x.ask),
    level > 0 && x.hint && h('p', { class: 'hint' }, x.hint),
    level > 1 && patternOf(cell, x.pattern, name),
    level < 2 && h('button', { type: 'button', onclick: go(level || !x.hint ? 2 : 1) }, level || !x.hint ? 'Show a pattern' : 'Give me a hint'));
}

// ideas: see coach.IDEAS. has(name): what an experiment has
export function guide(cell, { ideas, fits, has, run, changed }) {
  const mine = cell.info?.programs.at(-1), again = () => cell.coach();
  if (!mine) return [];
  const g = mine.kind === 'robot' ? cell.metadata.guide : null, what = cell.metadata.studio?.values.what, can = what ? has(what) : null;
  const folded = (title, open, ...kids) => { const key = `${cell.id} ${title}`; return h('details', { open: asked.get(key) ?? open, ontoggle: e => asked.set(key, e.target.open) }, h('summary', {}, title), ...kids); };
  const more = () => folded('Ideas to go further', false, ...ideas.filter(x => x.kind === mine.kind && fits(x.needs, can)).map(x => h('div', { class: 'idea' }, h('b', {}, x.title), question(cell, x.title, x, mine.name, again))));
  if (mine.kind === 'score') return [more()];
  if (mine.kind !== 'robot') return [];
  if (!g || g.function !== mine.name) return cell.source.includes('by_hand(') ? [h('p', { class: 'soft' }, 'Run this step. Your robot is then tried in a few situations, and you get help with the next one.')] : [];
  const done = g.checks.filter(c => c.ok).length, next = g.checks.find(c => !c.ok), old = cell.ran?.code !== cell.source;
  const pick = g.goals.length > 1 && h('label', {}, 'Goal ', h('select', { onchange: e => { cell.metadata.goal = g.goals[e.target.selectedIndex].id; changed(); run(); } }, ...g.goals.map(x => h('option', { selected: x.id === g.goal }, x.name))));
  return [h('div', { class: 'coach-head' }, h('b', {}, next ? `Your robot copes with ${done} of ${g.checks.length} situations` : 'Your robot copes with every situation'), pick || h('span', { class: 'soft' }, g.goals[0].name)),
    old && h('p', { class: 'soft' }, 'You have changed the program. Run it to check it again.'),
    next && h('div', { class: 'now' }, h('b', {}, next.title),
      next.situation && h('p', { class: next.wrong ? 'bad' : '' }, next.wrong ? `When ${next.situation}, it stops with ${next.got}` : `When ${next.situation}, it ${next.got}.`),
      question(cell, next.id, next, mine.name, again)),
    !next && h('p', {}, 'Now watch the trial, and test it on new layouts. What would you improve?'),
    folded('All situations', false, h('ul', { class: 'checks' }, ...g.checks.map(c => h('li', { class: c.ok ? 'ok' : '' }, h('i', { 'aria-hidden': 'true' }, c.ok ? '✓' : '○'), h('span', {}, c.title, !c.ok && h('span', { class: 'hidden' }, ', not yet')))))),
    !next && more()].filter(Boolean);
}
