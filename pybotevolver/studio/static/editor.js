// The code editor of a cell: CodeMirror with the words of the notebook and of PyBotEvolver.
import { EditorState, StateEffect, StateField, Prec, EditorView, Decoration, keymap, hoverTooltip, placeholder, drawSelection, highlightSpecialChars,
  defaultKeymap, history, historyKeymap, indentWithTab, isolateHistory, HighlightStyle, syntaxHighlighting, indentUnit, indentOnInput, bracketMatching,
  autocompletion, completionKeymap, closeBrackets, closeBracketsKeymap, python, tags as t } from './codemirror.js';

const colours = HighlightStyle.define([
  { tag: [t.keyword, t.bool, t.null, t.self, t.operatorKeyword], color: 'var(--t-keyword)' },
  { tag: [t.string, t.special(t.string)], color: 'var(--t-string)' },
  { tag: t.number, color: 'var(--t-number)' },
  { tag: t.comment, color: 'var(--t-comment)' },
  { tag: [t.definition(t.function(t.variableName)), t.definition(t.className), t.function(t.variableName), t.function(t.propertyName)], color: 'var(--t-name)' },
]);
const looks = EditorView.theme({
  '&': { color: 'var(--ink)', backgroundColor: 'transparent' },
  '&.cm-focused': { outline: 'none' },
  '.cm-scroller': { fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace', lineHeight: '1.55' },
  '.cm-content': { padding: '9px 0', caretColor: 'var(--ink)' },
  '.cm-line': { padding: '0 12px' },
  '.cm-cursor': { borderLeftColor: 'var(--ink)', borderLeftWidth: '2px' },
  '.cm-selectionBackground, &.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground': { backgroundColor: 'var(--pick)' },
  '.cm-placeholder': { color: 'var(--soft)' },
  '&.cm-focused .cm-matchingBracket': { backgroundColor: 'var(--pick)' },
  '.cm-wrong': { backgroundColor: 'var(--bad-bg)', boxShadow: 'inset 3px 0 0 var(--bad)' },
  '.cm-tooltip': { backgroundColor: 'var(--panel)', color: 'var(--ink)', border: '1px solid var(--line)', borderRadius: '7px', overflow: 'hidden', boxShadow: '0 3px 12px rgb(0 0 0 / .14)' },
  '.cm-tooltip.cm-tooltip-autocomplete > ul > li[aria-selected]': { backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' },
  '.cm-completionInfo': { padding: '6px 10px', maxWidth: '320px', font: '13px/1.45 system-ui, sans-serif' },
  '.cm-completionDetail': { color: 'var(--soft)', fontStyle: 'normal' },
  'li[aria-selected] .cm-completionDetail': { color: 'inherit' },
  '.cm-about': { padding: '8px 12px', margin: 0, maxWidth: '640px', maxHeight: '300px', overflow: 'auto', whiteSpace: 'pre-wrap', font: '12.5px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace' },
});

const setWrong = StateEffect.define();
const wrong = StateField.define({
  create: () => Decoration.none,
  update(marks, tr) {
    if (tr.docChanged) marks = Decoration.none;
    for (const e of tr.effects) if (e.is(setWrong)) {
      const n = e.value;
      marks = n && n <= tr.state.doc.lines ? Decoration.set([Decoration.line({ class: 'cm-wrong' }).range(tr.state.doc.line(n).from)]) : Decoration.none;
    }
    return marks;
  },
  provide: f => EditorView.decorations.from(f),
});

// `help`: {words, complete(text), inspect(text), senses(code), members(object, code), functions()}. The last three are lists of
// {label, detail, info, imports}, for what Python cannot know before the code runs: the me and world of a program.
const option = o => ({ label: o.label, type: 'variable', detail: o.detail, info: o.info, apply: o.imports && ((view, _, from, to) => {
  const text = view.state.doc.toString(), old = /^from pybotevolver\.studio import ([\w, ]+)$/m.exec(text);
  const has = new RegExp(`^from pybotevolver[\\w.]* import .*\\b${o.label}\\b`, 'm').test(text), changes = [{ from, to, insert: o.label }];
  if (!has) changes.unshift(old && old.index < from ? { from: old.index + old[0].length, insert: ', ' + o.label } : { from: 0, insert: `from pybotevolver.studio import ${o.label}\n\n` });
  const set = view.state.changes(changes);
  view.dispatch({ changes: set, selection: { anchor: set.mapPos(to, 1) }, userEvent: 'input.complete' });
}) });
function completions(help) {
  return async context => {
    const kind = context.matchBefore(/classname\s*=\s*["']?\w*/);
    if (kind) {
      const from = kind.to - kind.text.match(/\w*$/)[0].length;
      return { from, options: help.words.map(label => ({ label, type: 'class' })), validFor: /^\w*$/ };
    }
    const text = () => context.state.doc.toString();
    const sense = context.matchBefore(/\.sense\(\s*["']\w*/);
    if (sense) return { from: sense.to - sense.text.match(/\w*$/)[0].length, options: help.senses(text()).map(option), validFor: /^\w*$/ };
    const word = context.matchBefore(/[A-Za-z_][\w.]*/);
    if (!word || (!context.explicit && word.to - word.from < 2 && !word.text.includes('.'))) return null;
    const parts = word.text.split('.'), members = parts.length === 2 ? help.members(parts[0], text()) : [];
    if (members.length) return { from: word.to - parts[1].length, options: members.map(option), validFor: /^\w*$/ };
    const names = await help.complete(word.text);
    if (context.aborted) return null;
    if (parts.length === 1) {
      const more = help.functions().filter(f => !names.includes(f.label));
      if (names.length + more.length) return { from: word.from, options: [...names.map(label => ({ label, type: 'variable' })), ...more.map(option)], validFor: /^\w*$/ };
    }
    if (!names.length) return null;
    return { from: word.from + word.text.lastIndexOf('.') + 1, options: names.map(label => ({ label, type: 'variable' })), validFor: /^\w*$/ };
  };
}

function about(help) {
  return hoverTooltip(async (view, pos) => {
    const line = view.state.doc.lineAt(pos), text = line.text, at = pos - line.from;
    let from = at, to = at;
    while (from > 0 && /[\w.]/.test(text[from - 1])) from--;
    while (to < text.length && /\w/.test(text[to])) to++;
    if (from === to || !/^[A-Za-z_]/.test(text.slice(from, to))) return null;
    const found = await help.inspect(text.slice(from, to));
    if (!found) return null;
    return { pos: line.from + from, end: line.from + to, above: true, create: () => {
      const dom = document.createElement('pre');
      dom.className = 'cm-about'; dom.textContent = found;
      return { dom };
    } };
  }, { hoverTime: 500 });
}

// keys: {run, next, below}, called without arguments
export function codeEditor(parent, source, { help, keys, onchange, onfocus, code = true, label }) {
  const words = [{ autocomplete: completions(help) }];     // one object: a new one at each call would be asked again and again
  const press = f => () => { f(); return true; };
  const view = new EditorView({
    parent,
    state: EditorState.create({ doc: source, extensions: [
      Prec.highest(keymap.of([{ key: 'Shift-Enter', run: press(keys.next) }, { key: 'Mod-Enter', run: press(keys.run) }, { key: 'Alt-Enter', run: press(keys.below) }])),
      history(), drawSelection(), highlightSpecialChars(), indentOnInput(), bracketMatching(), indentUnit.of('    '), EditorState.tabSize.of(4), looks, wrong,
      EditorView.contentAttributes.of({ 'aria-label': label, spellcheck: code ? 'false' : 'true' }),
      ...(code ? [python(), syntaxHighlighting(colours), closeBrackets(), autocompletion({ icons: false }),
        EditorState.languageData.of(() => words), about(help), placeholder('Write Python here, or press Add a step')]
        : [EditorView.lineWrapping, placeholder('Write text here. # makes a heading, **bold**, `code`')]),
      keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...historyKeymap, ...completionKeymap, indentWithTab]),
      EditorView.updateListener.of(u => { if (u.docChanged) onchange(u.state.doc.toString()); if (u.focusChanged && u.view.hasFocus) onfocus(); }),
    ] }),
  });
  return {
    view,
    focus: () => view.focus(),
    get: () => view.state.doc.toString(),
    // on a new line under the cursor, as far to the right as the line there
    insert: text => {
      const line = view.state.doc.lineAt(view.state.selection.main.head), empty = !line.text.trim();
      const deep = line.text.match(/^\s*/)[0], pad = /^(elif|else)\b/.test(text) && !/^\s*(if|elif)\b/.test(line.text) ? deep.slice(4) : deep + (/:\s*(#.*)?$/.test(line.text) ? '    ' : ''), body = text.split('\n').map(l => l && pad + l).join('\n');
      const from = empty ? line.from : line.to, put = (empty ? '' : '\n') + body;
      view.dispatch({ changes: { from, to: line.to, insert: put }, selection: { anchor: from + put.length }, annotations: isolateHistory.of('full') });
      view.focus();
    },
    set: text => view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, annotations: isolateHistory.of('full') }),
    // under the last line of a function, or at the cursor if that is inside the function
    into: name => {
      const doc = view.state.doc, all = doc.toString().split('\n'), top = all.findIndex(l => new RegExp(`^def\\s+${name}\\b`).test(l));
      if (top < 0) return;
      let end = top;
      for (let k = top + 1; k < all.length && (/^\s/.test(all[k]) || !all[k]); k++) if (all[k].trim()) end = k;
      const now = doc.lineAt(view.state.selection.main.head).number - 1;
      const at = now > top && now <= end ? now : /^\s*return\b/.test(all[end]) ? end - 1 : end;
      view.dispatch({ selection: { anchor: doc.line(at + 1).to } });
    },
    measure: () => requestAnimationFrame(() => view.requestMeasure()),
    mark: line => view.dispatch({ effects: setWrong.of(line) }),
    destroy: () => view.destroy(),
  };
}
