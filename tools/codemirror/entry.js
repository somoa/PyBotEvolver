// Everything the Swarm Studio takes from CodeMirror. Rebuild after changing it:
//   cd tools/codemirror && npm install && npm run build
export { EditorState, Compartment, StateEffect, StateField, Prec } from '@codemirror/state';
export { EditorView, Decoration, keymap, hoverTooltip, placeholder, lineNumbers, drawSelection, highlightSpecialChars } from '@codemirror/view';
export { defaultKeymap, history, historyKeymap, indentWithTab, isolateHistory } from '@codemirror/commands';
export { HighlightStyle, syntaxHighlighting, indentUnit, indentOnInput, bracketMatching } from '@codemirror/language';
export { autocompletion, completionKeymap, closeBrackets, closeBracketsKeymap, completionStatus } from '@codemirror/autocomplete';
export { python } from '@codemirror/lang-python';
export { tags } from '@lezer/highlight';
