import { InkCanvas } from '../canvas';
import { StrokeRecorder } from '../recorder';
import type { Stroke } from '../types';
import { btn, h, toast } from './dom';

export function showTranscript(root: HTMLElement, strokes: Stroke[], onSave: (text: string) => void, onBack: () => void): void {
  const host = h('div', { class: 'canvas-host short' });
  const ta = h('textarea', { class: 'transcript', attrs: { rows: '4', placeholder: 'Type exactly what you wrote (keep line breaks)' } });
  root.replaceChildren(h('div', { class: 'screen' }, h('h2', { text: 'What did you write?' }), host, ta,
    h('div', { class: 'row' }, btn('Back to writing', () => { ink.destroy(); onBack(); }), btn('Save', () => {
      if (!ta.value.trim()) return toast('Type the transcript first');
      ink.destroy();
      onSave(ta.value.trim());
    }, 'primary'))));
  const ink = new InkCanvas(host, new StrokeRecorder());
  ink.displayStrokes = strokes;
  ink.view = {};
  ink.resize();
  ta.focus();
}
