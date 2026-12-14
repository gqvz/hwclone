import { tracePhoto } from '../photo';
import { nextPrompt, type GeneratedPrompt, type PromptContext } from '../prompts';
import { componentPrompt, diagramPrompt } from '../prompts/diagrams';
import { renderPrompt } from './prompt-view';
import { uid } from '../rng';
import type { PromptMode, Sample } from '../types';
import { btn, h } from './dom';
import { phonePhotoReceiver } from './phone-photo';
import { showTagView } from './tag-view';

const MODES = {
  auto: 'Auto',
  prose: 'Prose',
  math: 'Math',
  symbols: 'Symbols',
  components: 'Components',
  circuit: 'Circuits',
  graph: 'Graphs',
  free: 'Free writing',
} satisfies Record<Exclude<PromptMode, 'diagram'> | 'components' | 'circuit' | 'graph', string>;

export type PhotoMode = keyof typeof MODES;

export function showPhotoView(
  root: HTMLElement,
  context: PromptContext,
  mode: PhotoMode,
  lastKind: Sample['kind'] | undefined,
  onModeChange: (mode: PhotoMode) => void,
  onSave: (sample: Sample, photo: HTMLCanvasElement, widthMm: number) => Promise<void>,
  onBack: () => void,
): void {
  let current: GeneratedPrompt | undefined;
  let requestId = 0;
  const prompt = h('section', { class: 'prompt', attrs: { 'aria-live': 'polite' } });
  const modeSelect = h('select', { attrs: { 'aria-label': 'Photo prompt type' } });
  for (const [value, label] of Object.entries(MODES)) {
    modeSelect.append(h('option', { text: label, attrs: { value } }));
  }
  modeSelect.value = mode;
  const loadPrompt = async () => {
    const id = ++requestId;
    const selectedMode = modeSelect.value as PhotoMode;
    onModeChange(selectedMode);
    current = undefined;
    trace.disabled = true;
    prompt.textContent = 'Loading prompt…';
    try {
      let result: GeneratedPrompt;
      switch (selectedMode) {
        case 'components':
          result = componentPrompt(context);
          break;
        case 'circuit':
        case 'graph':
          result = diagramPrompt(context, selectedMode);
          break;
        default:
          result = await nextPrompt(selectedMode, context, lastKind, { online: false });
      }
      if (id !== requestId) return;
      current = result;
      renderPrompt(prompt, result, true);
      trace.disabled = photo.hidden;
    } catch {
      if (id === requestId) prompt.textContent = 'Could not load the prompt. Try Next prompt.';
    }
  };
  modeSelect.addEventListener('change', () => void loadPrompt());

  const photo = h('canvas', { class: 'photo-preview', attrs: { hidden: '', 'aria-label': 'Selected handwriting photo' } });
  const status = h('p', { attrs: { role: 'status' } });
  const width = h('input', { attrs: { type: 'number', min: '1', step: 'any', inputmode: 'decimal', placeholder: 'e.g. 100' } });
  const threshold = h('input', { attrs: { type: 'range', min: '45', max: '235', value: '135' } });
  const trace = btn('Extract paths', () => {
    const widthMm = width.valueAsNumber;
    if (!width.validity.valid || widthMm < 1 || !Number.isFinite(widthMm)) {
      status.textContent = 'Enter the real width shown in the photo in millimeters.';
      width.focus();
      return;
    }
    if (photo.hidden || !current) return;
    try {
      const ctx = photo.getContext('2d')!;
      const strokes = tracePhoto(ctx.getImageData(0, 0, photo.width, photo.height), threshold.valueAsNumber);
      if (!strokes.length) {
        status.textContent = 'No ink paths found. Try raising the ink threshold.';
        return;
      }
      if (strokes.length > 1500) {
        status.textContent = 'Too many paths to review. Try a lower threshold or crop to a smaller area.';
        return;
      }
      const sample: Sample = {
        id: uid(),
        created_at: new Date().toISOString(),
        kind: current.kind,
        status: 'ok',
        prompt: { ...current.prompt, source_ref: 'photo-import' },
        strokes,
        tags: [],
      };
      receiver.stop();
      showTagView(root, sample, async tags => {
        const tagged = new Set(tags.flatMap(tag => tag.stroke_ids));
        await onSave({ ...sample, strokes: strokes.filter(stroke => tagged.has(stroke.id)), tags }, photo, widthMm);
      }, () => {
        root.replaceChildren(screen);
        status.textContent = 'Extract paths again to start a new review.';
      }, photo);
    } catch (e) {
      status.textContent = 'Could not extract paths: ' + (e as Error).message;
    }
  }, 'primary');
  trace.disabled = true;

  let loadId = 0;
  const loadPhoto = async (file: Blob) => {
    const id = ++loadId;
    photo.hidden = true;
    trace.disabled = true;
    status.textContent = 'Loading photo…';
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      if (id !== loadId) return;
      const scale = Math.min(1, 1200 / Math.max(image.naturalWidth, image.naturalHeight));
      photo.width = Math.max(1, Math.round(image.naturalWidth * scale));
      photo.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const ctx = photo.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Canvas is unavailable');
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, photo.width, photo.height);
      ctx.drawImage(image, 0, 0, photo.width, photo.height);
      photo.hidden = false;
      trace.disabled = !current;
      status.textContent = '';
    } catch {
      if (id === loadId) status.textContent = 'Could not read this image. Try a JPEG or PNG.';
    } finally {
      URL.revokeObjectURL(url);
    }
  };
  const receiver = phonePhotoReceiver(loadPhoto);
  const pick = (label: string, camera = false) => {
    const input = h('input', {
      attrs: { type: 'file', accept: 'image/*', hidden: '', ...(camera ? { capture: 'environment' } : {}) },
    });
    input.addEventListener('change', () => {
      const file = input.files?.[0];
      if (!file) return;
      input.value = '';
      void loadPhoto(file);
    });
    return h('span', {}, btn(label, () => input.click()), input);
  };

  const screen = h('div', { class: 'screen photo-screen' },
    btn('Menu', () => { receiver.stop(); onBack(); }, 'small'),
    h('h1', { text: 'Capture from photo' }),
    h('div', { class: 'row' }, modeSelect, btn('Next prompt', () => void loadPrompt(), 'small')),
    prompt,
    h('p', { class: 'hint', text: 'Photograph dark ink on plain paper from directly above. Frame a small, measured area so the items are easy to select.' }),
    h('div', { class: 'row' }, pick('Take photo', true), pick('Choose image')),
    receiver.panel,
    photo,
    h('div', { class: 'form' },
      h('label', {}, 'Image width on paper (mm)', width),
      h('label', {}, 'Ink threshold (raise to pick up lighter ink)', threshold),
    ),
    trace, status,
  );
  root.replaceChildren(screen);
  receiver.resume();
  void loadPrompt();
}
