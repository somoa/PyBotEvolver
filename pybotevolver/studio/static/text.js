// A small Markdown reader that makes elements, so nothing in a notebook can become a script.
import { h } from './util.js';

function inline(text) {
  const out = [], rule = /(`+)(.+?)\1|\*\*(.+?)\*\*|__(.+?)__|\*([^*\s][^*]*?)\*|\b_([^_]+?)_\b|!?\[([^\]]*)\]\(([^)\s]+)\)|(https?:\/\/[^\s<>)]+[^\s<>).,;:!?])/;
  while (text) {
    const m = rule.exec(text);
    if (!m) { out.push(text); break; }
    if (m.index) out.push(text.slice(0, m.index));
    if (m[2] !== undefined) out.push(h('code', {}, m[2]));
    else if (m[3] || m[4]) out.push(h('strong', {}, ...inline(m[3] || m[4])));
    else if (m[5] || m[6]) out.push(h('em', {}, ...inline(m[5] || m[6])));
    else {
      const url = m[8] || m[9], label = m[8] ? inline(m[7] || url) : [url];
      out.push(/^(https?:|mailto:)/i.test(url) ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, ...label) : h('span', {}, ...label));
    }
    text = text.slice(m.index + m[0].length);
  }
  return out;
}

export function markdown(source) {
  const lines = source.replace(/\r/g, '').split('\n'), out = [];
  const item = /^\s*([-*+]|\d+[.)])\s+(.*)$/, special = /^(#{1,6}\s|```|\s*([-*+]|\d+[.)])\s+|\s*\|.*\|\s*$|\s*(---+|\*\*\*+)\s*$)/;
  const cells = l => l.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(c => inline(c.trim()));
  for (let i = 0; i < lines.length;) {
    const l = lines[i];
    let m;
    if (!l.trim()) i++;
    else if ((m = l.match(/^(#{1,6})\s+(.*?)\s*#*$/))) { out.push(h('h' + Math.min(3, m[1].length), {}, ...inline(m[2]))); i++; }
    else if (l.startsWith('```')) {
      const body = [];
      for (i++; i < lines.length && !lines[i].startsWith('```'); i++) body.push(lines[i]);
      i++;
      out.push(h('pre', {}, h('code', {}, body.join('\n'))));
    } else if (/^\s*(---+|\*\*\*+)\s*$/.test(l)) { out.push(h('hr')); i++; }
    else if (/^\s*\|.*\|\s*$/.test(l)) {
      const rows = [];
      for (; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++) rows.push(lines[i]);
      const head = /^[\s|:-]+$/.test(rows[1] || ''), body = head ? rows.slice(2) : rows;
      out.push(h('table', {}, head && h('tr', {}, ...cells(rows[0]).map(c => h('th', {}, ...c))), ...body.map(r => h('tr', {}, ...cells(r).map(c => h('td', {}, ...c))))));
    } else if ((m = l.match(item))) {
      const list = h(/\d/.test(m[1]) ? 'ol' : 'ul');
      for (; i < lines.length && (m = lines[i].match(item)); ) {
        let text = m[2];
        for (i++; i < lines.length && /^\s{2,}\S/.test(lines[i]) && !item.test(lines[i]); i++) text += ' ' + lines[i].trim();
        list.append(h('li', {}, ...inline(text)));
      }
      out.push(list);
    } else {
      let text = l;
      for (i++; i < lines.length && lines[i].trim() && !special.test(lines[i]); i++) text += ' ' + lines[i].trim();
      out.push(h('p', {}, ...inline(text)));
    }
  }
  return out;
}
