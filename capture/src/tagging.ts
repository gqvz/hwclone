// DOM-independent tagging logic: hit testing, lasso, tag assignment, auto-tagging, suggestions.
import { latexToSuggestions } from './prompts/math';
import { parseNetlist } from './prompts/diagrams';
import type { Pt, Sample, Stroke, Tag } from './types';

export interface Bounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export function strokeBounds(s: Stroke): Bounds {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of s.points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, minY, maxX, maxY };
}

export function unionBounds(bs: Bounds[]): Bounds {
  return bs.reduce(
    (a, b) => ({ minX: Math.min(a.minX, b.minX), minY: Math.min(a.minY, b.minY), maxX: Math.max(a.maxX, b.maxX), maxY: Math.max(a.maxY, b.maxY) }),
    { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity },
  );
}

function distToSegment(px: number, py: number, a: Pt, b: Pt): number {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 === 0 ? 0 : Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / l2));
  return Math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy));
}

export function distToStroke(px: number, py: number, s: Stroke): number {
  const p = s.points;
  if (p.length === 0) return Infinity;
  if (p.length === 1) return Math.hypot(px - p[0][0], py - p[0][1]);
  let d = Infinity;
  for (let i = 1; i < p.length; i++) d = Math.min(d, distToSegment(px, py, p[i - 1], p[i]));
  return d;
}

/** Index (stroke.id) of the stroke nearest to the tap if within `radius` px, else null. */
export function hitTest(strokes: Stroke[], x: number, y: number, radius = 18): number | null {
  let best: number | null = null;
  let bd = radius;
  for (const s of strokes) {
    const d = distToStroke(x, y, s);
    if (d <= bd) {
      bd = d;
      best = s.id;
    }
  }
  return best;
}

export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Strokes with at least `frac` of their points inside the lasso polygon. */
export function strokesInPolygon(strokes: Stroke[], poly: [number, number][], frac = 0.5): number[] {
  if (poly.length < 3) return [];
  return strokes
    .filter((s) => s.points.length && s.points.filter(([x, y]) => pointInPolygon(x, y, poly)).length / s.points.length >= frac)
    .map((s) => s.id);
}

/** Assign a tag; strokes are removed from any earlier tag (a stroke belongs to one tag). Empty tags are dropped. */
export function assignTag(tags: Tag[], tag: Tag): Tag[] {
  const taken = new Set(tag.stroke_ids);
  const kept = tags
    .map((t) => ({ ...t, stroke_ids: t.stroke_ids.filter((i) => !taken.has(i)) }))
    .filter((t) => t.stroke_ids.length > 0) as Tag[];
  const ids = [...taken].sort((a, b) => a - b) as [number, ...number[]];
  return [...kept, { ...tag, stroke_ids: ids }];
}

export function removeTag(tags: Tag[], index: number): Tag[] {
  return tags.filter((_, i) => i !== index);
}

export function tagOfStroke(tags: Tag[], strokeId: number): number {
  return tags.findIndex((t) => t.stroke_ids.includes(strokeId));
}

export function terminalsAttr(a: [number, number], b: [number, number]): string {
  const r = (v: number) => Math.round(v * 10) / 10;
  return `${r(a[0])},${r(a[1])};${r(b[0])},${r(b[1])}`;
}

/**
 * Auto-tag a symbol drill: group strokes into left-to-right clusters (horizontal overlap merges strokes of
 * one symbol such as '=' or '+'), merge closest neighbours until there are `symbols.length` clusters, then
 * assign symbols in order. If fewer clusters than symbols exist, the leading symbols are assigned.
 */
export function autoTagSymbols(strokes: Stroke[], symbols: string[]): Tag[] {
  const items = strokes
    .filter((s) => s.points.length)
    .map((s) => ({ ids: [s.id], b: strokeBounds(s) }))
    .sort((a, b) => a.b.minX - b.b.minX);
  // merge overlapping (in x) neighbours
  let clusters: { ids: number[]; b: Bounds }[] = [];
  for (const it of items) {
    const last = clusters[clusters.length - 1];
    if (last && it.b.minX <= last.b.maxX) {
      last.ids.push(...it.ids);
      last.b = unionBounds([last.b, it.b]);
    } else clusters.push({ ids: [...it.ids], b: it.b });
  }
  while (clusters.length > symbols.length && clusters.length > 1) {
    let bi = 0, bg = Infinity;
    for (let i = 0; i + 1 < clusters.length; i++) {
      const g = clusters[i + 1].b.minX - clusters[i].b.maxX;
      if (g < bg) { bg = g; bi = i; }
    }
    const m = { ids: [...clusters[bi].ids, ...clusters[bi + 1].ids], b: unionBounds([clusters[bi].b, clusters[bi + 1].b]) };
    clusters = [...clusters.slice(0, bi), m, ...clusters.slice(bi + 2)];
  }
  return clusters.slice(0, symbols.length).map((c, i) => ({
    unit_type: 'symbol' as const,
    identity: symbols[i],
    stroke_ids: [...c.ids].sort((a, b) => a - b) as [number, ...number[]],
    attrs: {},
  }));
}

export interface TagSuggestion {
  unit_type: Tag['unit_type'];
  identity: string;
  context?: 'subscript' | 'superscript';
}

/** Expected units for a sample (prefill chips): math -> LaTeX symbols in order; diagram -> components / elements. */
export function suggestionsFor(sample: Pick<Sample, 'kind' | 'prompt'>): TagSuggestion[] {
  const p = sample.prompt;
  if (sample.kind === 'math' && p.latex) return latexToSuggestions(p.latex);
  if (sample.kind === 'symbols' && p.symbols) return p.symbols.map((id) => ({ unit_type: 'symbol', identity: id }));
  if (sample.kind === 'diagram' && p.diagram) {
    const d = p.diagram;
    const out: TagSuggestion[] = [];
    if (d.type === 'circuit') {
      const entries = d.netlist ? parseNetlist(d.netlist) : [];
      const comps = entries.length ? entries.map((e) => e.type) : (d.components ?? []).map((c) => c.type);
      for (const c of comps) out.push({ unit_type: 'component', identity: c });
      for (const c of d.components ?? []) if (c.type === 'ground' || c.type === 'junction') out.push({ unit_type: 'component', identity: c.type });
      out.push({ unit_type: 'line', identity: 'wire' });
    } else {
      out.push({ unit_type: 'line', identity: 'axis-x' }, { unit_type: 'line', identity: 'axis-y' }, { unit_type: 'line', identity: 'tick' });
      for (const e of d.elements ?? []) if (e.startsWith('curve:')) out.push({ unit_type: 'curve', identity: e.slice(6) });
    }
    return out;
  }
  return [];
}
