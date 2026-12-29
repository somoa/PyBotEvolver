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

// `help`: {words, complete(text), inspect(text)}
function completions(help) {
  return async context => {
    const kind = context.matchBefore(/classname\s*=\s*["']?\w*/);
    if (kind) {
      const from = kind.to - kind.text.match(/\w*$/)[0].length;
      return { from, options: help.words.map(label => ({ label, type: 'class' })), validFor: /^\w*$/ };
    }
    const word = context.matchBefore(/[A-Za-z_][\w.]*/);
    if (!word || (!context.explicit && word.to - word.from < 2 && !word.text.includes('.'))) return null;
    const names = await help.complete(word.text);
    if (context.aborted || !names.length) return null;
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
        EditorState.languageData.of(() => words), about(help), placeholder('Write Python here, or add code with the tools')]
        : [EditorView.lineWrapping, placeholder('Write text here. # makes a heading, **bold**, `code`')]),
      keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...historyKeymap, ...completionKeymap, indentWithTab]),
      EditorView.updateListener.of(u => { if (u.docChanged) onchange(u.state.doc.toString()); if (u.focusChanged && u.view.hasFocus) onfocus(); }),
    ] }),
  });
  return {
    view,
    focus: () => view.focus(),
    get: () => view.state.doc.toString(),
    set: text => view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, annotations: isolateHistory.of('full') }),
    mark: line => view.dispatch({ effects: setWrong.of(line) }),
    destroy: () => view.destroy(),
  };
}
