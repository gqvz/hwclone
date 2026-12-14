import { InkCanvas } from '../canvas';
import { StrokeRecorder } from '../recorder';
import { assignTag, autoTagSymbols, hitTest, removeTag, strokesInPolygon, suggestionsFor, terminalsAttr, type TagSuggestion } from '../tagging';
import { vocab } from '../vocab';
import type { Pt, Sample, Tag } from '../types';
import { btn, h, toast } from './dom';

const COLORS = ['#1c7ed6', '#2f9e44', '#c2255c', '#e67700', '#7048e8', '#0b7285', '#a61e4d', '#5c940d', '#d9480f', '#364fc7'];
const UNIT_TYPES: Tag['unit_type'][] = ['symbol', 'char', 'word', 'component', 'line', 'curve', 'label'];

interface Item {
  unit_type: Tag['unit_type'];
  identity: string;
  hint: string;
}

function paletteItems(): Item[] {
  const items: Item[] = [];
  for (const s of vocab.symbols) items.push({ unit_type: 'symbol', identity: s.id, hint: `${s.latex} ${s.group}` });
  for (const c of vocab.components) items.push({ unit_type: 'component', identity: c.id, hint: c.label });
  for (const l of vocab.line_identities) items.push({ unit_type: l === 'curve' ? 'curve' : 'line', identity: l, hint: 'line curve' });
  return items;
}

/** Tagging screen. Calls onSave with final tags, or onBack to return to writing. */
export function showTagView(root: HTMLElement, sample: Sample, onSave: (tags: Tag[]) => void | Promise<void>, onBack: () => void,
  photo?: HTMLCanvasElement,
): void {
  let tags: Tag[] = [...(sample.tags ?? [])];
  const strokes = sample.strokes;
  if (!photo && sample.kind === 'symbols' && tags.length === 0 && sample.prompt.symbols) tags = autoTagSymbols(strokes, sample.prompt.symbols);
  const selected = new Set<number>();
  let mode: 'tap' | 'lasso' | 'terminals' | 'split' = 'tap';
  let chosen: { unit_type: Tag['unit_type']; identity: string; context?: string } = { unit_type: 'symbol', identity: '' };
  const sugg: TagSuggestion[] = photo && sample.kind === 'prose'
    ? (sample.prompt.text.match(/\S+/g) ?? []).map(identity => ({ unit_type: 'word', identity }))
    : suggestionsFor(sample);
  let nextSugg = 0;
  let fromChip = -1;
  let pendingTerm: { tagIndex: number; pts: [number, number][] } | null = null;

  const host = h('div', { class: 'canvas-host' });
  const side = h('aside', { class: 'palette' });
  const status = h('div', { class: 'status' });
  const ink = new InkCanvas(host, new StrokeRecorder());
  ink.displayStrokes = strokes;
  ink.photo = photo;
  if (photo) ink.recorder.palm.enabled = false;
  if (photo) ink.viewSize = photo;
  else {
    let width = 0;
    let height = 0;
    for (const stroke of strokes) {
      for (const [x, y] of stroke.points) {
        width = Math.max(width, x);
        height = Math.max(height, y);
      }
    }
    ink.viewSize = { width: width + 20, height: height + 20 };
  }
  let nextId = Math.max(-1, ...strokes.map(s => s.id)) + 1;

  const joinSelected = () => {
    const paths = strokes.filter(s => selected.has(s.id));
    if (paths.length !== 2) return toast('Select two untagged paths to join');
    if (tags.some(t => t.stroke_ids.some(id => selected.has(id)))) return toast('Remove the tags before editing these paths');
    const [a, b] = paths;
    let best: { gap: number; points: Pt[] } | undefined;
    for (const first of [a.points, [...a.points].reverse()]) {
      for (const second of [b.points, [...b.points].reverse()]) {
        const end = first[first.length - 1];
        const gap = Math.hypot(end[0] - second[0][0], end[1] - second[0][1]);
        if (!best || gap < best.gap) best = { gap, points: [...first, ...second] };
      }
    }
    strokes.splice(strokes.indexOf(b), 1);
    a.points = best!.points;
    selected.delete(b.id);
    refresh();
  };

  const refresh = () => {
    const colors = new Map<number, string>();
    tags.forEach((t, i) => t.stroke_ids.forEach((id) => colors.set(id, COLORS[i % COLORS.length])));
    for (const s of strokes) if (!colors.has(s.id)) colors.set(s.id, photo ? '#1c7ed6' : '#868e96');
    ink.overlay = { colors, selected, markers: pendingTerm?.pts ?? [], lasso: ink.overlay.lasso };
    ink.render();
    const untagged = strokes.filter((s) => !tags.some((t) => t.stroke_ids.includes(s.id))).length;
    status.textContent = `${selected.size} selected, ${untagged} untagged of ${strokes.length} strokes. Mode: ${mode}` + (pendingTerm ? ` (tap terminal ${pendingTerm.pts.length + 1} of 2)` : '');
    renderSide();
  };

  const choose = (it: { unit_type: Tag['unit_type']; identity: string; context?: string }, chip = -1) => {
    chosen = it;
    fromChip = chip;
    refresh();
  };

  const assign = () => {
    if (!selected.size) return toast('Select strokes first');
    if (!chosen.identity) return toast('Pick or type an identity');
    const attrs: Record<string, string> = {};
    if (chosen.context) attrs.context = chosen.context;
    tags = assignTag(tags, { unit_type: chosen.unit_type, identity: chosen.identity, stroke_ids: [...selected].sort((a, b) => a - b) as [number, ...number[]], attrs });
    const idx = tags.length - 1;
    selected.clear();
    if (fromChip >= 0) {
      nextSugg = fromChip + 1;
      const n = sugg[nextSugg];
      if (n) choose({ ...n }, nextSugg);
      else chosen = { unit_type: chosen.unit_type, identity: '' };
    }
    if (tags[idx].unit_type === 'component') {
      pendingTerm = { tagIndex: idx, pts: [] };
      mode = 'terminals';
      toast('Optional: tap the two terminal points, or press Skip terminals');
    }
    refresh();
  };

  const renderSide = () => {
    const search = h('input', { class: 'search', attrs: { type: 'search', placeholder: 'Search symbols / components', autocomplete: 'off' } });
    const grid = h('div', { class: 'pgrid' });
    const fill = (q: string) => {
      grid.replaceChildren();
      const ql = q.toLowerCase();
      for (const it of paletteItems().filter((i) => !ql || i.identity.toLowerCase().includes(ql) || i.hint.toLowerCase().includes(ql)).slice(0, 80)) {
        grid.append(h('button', { class: 'pitem' + (it.identity === chosen.identity && it.unit_type === chosen.unit_type ? ' on' : ''), text: it.identity, attrs: { type: 'button', title: it.hint }, on: { click: () => choose({ ...it }) } }));
      }
    };
    fill('');
    search.addEventListener('input', () => fill(search.value));
    const typeSel = h('select');
    for (const t of UNIT_TYPES) typeSel.append(h('option', { text: t, attrs: t === chosen.unit_type ? { value: t, selected: '' } : { value: t } }));
    typeSel.addEventListener('change', () => (chosen = { ...chosen, unit_type: typeSel.value as Tag['unit_type'] }));
    const ident = h('input', { attrs: { type: 'text', placeholder: 'identity (free text for char/word/label)', value: chosen.identity } });
    ident.addEventListener('input', () => (chosen = { ...chosen, identity: ident.value }));
    const chips = h('div', { class: 'chips' });
    sugg.forEach((s, i) => chips.append(h('button', { class: 'chip' + (i === nextSugg ? ' next' : '') + (i < nextSugg ? ' done' : ''), text: s.identity + (s.context ? (s.context === 'subscript' ? '↓' : '↑') : ''), attrs: { type: 'button' }, on: { click: () => { nextSugg = i; choose({ ...s }, i); } } })));
    const list = h('div', { class: 'taglist' });
    tags.forEach((t, i) => list.append(h('div', { class: 'tagrow' }, h('span', { class: 'dot', attrs: { style: `background:${COLORS[i % COLORS.length]}` } }), h('span', { text: `${t.identity} (${t.unit_type}) x${t.stroke_ids.length}${t.attrs?.terminals ? ' T' : ''}` }), btn('✕', () => { tags = removeTag(tags, i); refresh(); }, 'small'))));
    side.replaceChildren(
      ...(sugg.length ? [h('div', {}, h('div', { class: 'hint', text: 'Expected, in order (tap to pick):' }), chips)] : []),
      search, grid,
      h('div', { class: 'row' }, typeSel, ident),
      btn('Assign to selected strokes', assign, 'primary wide'),
      h('h4', { text: 'Tags' }), list,
    );
  };

  const modeBtn = (m: 'tap' | 'lasso', label: string) => btn(label, () => { mode = m; pendingTerm = null; refresh(); });
  let saving = false;
  const save = btn('Save sample', async () => {
    if (saving) return;
    if (photo && !tags.length) return toast('Assign at least one item before saving');
    saving = true;
    save.disabled = true;
    try {
      await onSave(tags);
      ink.destroy();
    } catch (e) {
      toast('Could not save: ' + (e as Error).message);
      saving = false;
      save.disabled = false;
    }
  }, 'primary');
  const bar = h('div', { class: 'row tagbar' },
    btn(photo ? 'Back to photos' : 'Back to writing', () => {
      if (saving) return;
      ink.destroy();
      onBack();
    }),
    modeBtn('tap', 'Tap select'), modeBtn('lasso', 'Lasso select'),
    btn('Zoom in', () => ink.zoomView(1.5)),
    btn('Zoom out', () => ink.zoomView(1 / 1.5)),
    btn('Reset view', () => ink.zoomView(1)),
    btn('Clear selection', () => { selected.clear(); refresh(); }),
    photo ? btn('Split at tap', () => {
      pendingTerm = null;
      mode = 'split';
      toast('Tap where you want to split an untagged path');
      refresh();
    }) : null,
    photo ? btn('Join selected', joinSelected) : null,
    sample.prompt.symbols ? btn('Auto-tag', () => { tags = autoTagSymbols(strokes, sample.prompt.symbols ?? []); refresh(); }) : null,
    btn('Skip terminals', () => { pendingTerm = null; mode = 'tap'; refresh(); }),
    save,
  );

  let path: [number, number][] = [];
  let down: [number, number] | null = null;
  ink.view = {
    down: (x, y) => { down = [x, y]; path = [[x, y]]; },
    cancel: () => {
      down = null;
      path = [];
      ink.overlay.lasso = undefined;
      ink.render();
    },
    move: (x, y) => {
      path.push([x, y]);
      if (mode === 'lasso') { ink.overlay.lasso = path; ink.render(); }
    },
    up: (x, y) => {
      ink.overlay.lasso = undefined;
      const moved = down ? Math.hypot(x - down[0], y - down[1]) : 0;
      if (saving) return;
      const radius = 18 / ink.viewScale;
      if (mode === 'split') {
        const id = hitTest(strokes, x, y, radius);
        const stroke = strokes.find(s => s.id === id);
        if (!stroke || stroke.points.length < 3) return toast('Tap a path with room to split');
        if (tags.some(t => t.stroke_ids.includes(stroke.id))) return toast('Remove the tag before splitting this path');
        let nearest = 0;
        let distance = Infinity;
        stroke.points.forEach(([px, py], i) => {
          const d = Math.hypot(px - x, py - y);
          if (d < distance) { nearest = i; distance = d; }
        });
        if (!nearest || nearest === stroke.points.length - 1) return toast('Tap between the path endpoints');
        strokes.push({ ...stroke, id: nextId++, points: stroke.points.slice(nearest) });
        stroke.points = stroke.points.slice(0, nearest + 1);
        selected.clear();
        mode = 'tap';
      } else if (mode === 'terminals' && pendingTerm) {
        pendingTerm.pts.push([x, y]);
        if (pendingTerm.pts.length === 2) {
          const [a, b] = pendingTerm.pts;
          tags = tags.map((t, i) => (i === pendingTerm!.tagIndex ? { ...t, attrs: { ...t.attrs, terminals: terminalsAttr(a, b) } } : t));
          pendingTerm = null;
          mode = 'tap';
        }
      } else if (mode === 'lasso' && path.length > 5 && moved >= 0) {
        for (const id of strokesInPolygon(strokes, path)) selected.add(id);
      } else {
        const id = hitTest(strokes, x, y, radius);
        if (id !== null) selected.has(id) ? selected.delete(id) : selected.add(id);
      }
      refresh();
    },
  };
  root.replaceChildren(h('div', { class: 'screen tagview' + (photo ? ' photo-tagview' : '') }, bar, status, h('div', { class: 'tagmain' }, host, side)));
  ink.resize();
  refresh();
}
