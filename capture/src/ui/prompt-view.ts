import katex from 'katex';
import { diagramSvg } from '../diagramsvg';
import { vocab } from '../vocab';
import type { GeneratedPrompt } from '../prompts';
import { h } from './dom';

export function renderPrompt(into: HTMLElement, gp: GeneratedPrompt, paper = false): void {
  into.replaceChildren();
  const p = gp.prompt;
  const badge = h('span', { class: 'badge', text: gp.kind + (p.source !== 'user' ? ' · ' + p.source : '') });
  switch (gp.kind) {
    case 'prose': {
      const lines = h('div', { class: 'plines' });
      (p.lines ?? [p.text]).forEach((l, i) => lines.append(h('div', { class: 'pline' }, h('span', { class: 'ln', text: String(i + 1) }), h('span', { text: l }))));
      into.append(badge, h('div', { class: 'hint', text: paper ? 'Copy this text onto paper with the line breaks shown.' : 'Write on the lines below. Copy the line breaks exactly as shown.' }), lines);
      break;
    }
    case 'math': {
      const m = h('div', { class: 'math' });
      try {
        m.innerHTML = katex.renderToString(p.latex ?? '', { displayMode: true, throwOnError: false });
      } catch {
        m.textContent = p.latex ?? '';
      }
      into.append(badge, h('div', { class: 'hint', text: 'Write this formula in your natural handwriting, as one expression.' }), m);
      break;
    }
    case 'symbols': {
      const row = h('div', { class: 'symrow' });
      for (const s of p.symbols ?? []) row.append(h('span', { class: 'sym', text: s }));
      into.append(badge, h('div', { class: 'hint', text: 'Write each symbol once, left to right, in this order, with a gap between symbols.' }), row);
      break;
    }
    case 'diagram': {
      const d = p.diagram!;
      const info = h('div', { class: 'diag-text' }, h('div', { class: 'hint', text: d.instructions }));
      if (d.components?.length) {
        const chips = h('div', { class: 'chips' });
        for (const c of d.components) {
          const lab = vocab.components.find((x) => x.id === c.type)?.label ?? c.type;
          chips.append(h('span', { class: 'chip', text: c.label ? `${lab} ${c.label}` : lab }));
        }
        info.append(chips);
      }
      into.append(badge, h('div', { class: 'diag' }, info, h('div', { class: 'ref', html: diagramSvg(d) })));
      break;
    }
    case 'free':
      into.append(badge, h('div', { class: 'hint', text: paper ? 'Write a few words on paper and label the paths you want to keep.' : p.text }));
      break;
  }
}
