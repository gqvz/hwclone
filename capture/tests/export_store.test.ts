import { beforeEach, describe, expect, it } from 'vitest';
import { buildExport, parseImport, validateExport } from '../src/export';
import { createSession } from '../src/session';
import { DEFAULTS } from '../src/settings';
import { Store } from '../src/store';
import { autoTagSymbols, assignTag, hitTest, strokesInPolygon } from '../src/tagging';
import { rulingFor } from '../src/calibrate';
import type { Sample, Session, Stroke } from '../src/types';

const stroke = (id: number, x0: number, y0 = 50, w = 20): Stroke => ({
  id,
  pointer_type: 'touch',
  points: [[x0, y0, 0, 0.5], [x0 + w / 2, y0 + 5, 10, 0.5], [x0 + w, y0, 20, 0.5]],
  pressure_reported: false,
  contact_w_px: 8,
  contact_h_px: 9,
});

function fakeSession(): Session {
  const env = { userAgent: 'test', screenW: 1600, screenH: 2560, dpr: 2 };
  const meta = createSession({ ...DEFAULTS, device_model: 'Tab' }, rulingFor(1200, 700, 3.78, 12), env);
  const base = { created_at: new Date().toISOString(), status: 'ok' as const };
  const samples: Sample[] = [
    { ...base, id: 'a', kind: 'prose', prompt: { text: 'hello there', lines: ['hello there'], source: 'offline', source_ref: 'offline:1' }, strokes: [stroke(0, 10), stroke(1, 50)], tags: [] },
    { ...base, id: 'b', kind: 'math', prompt: { text: 'x', latex: '\\int x', source: 'curated', source_ref: null }, strokes: [stroke(0, 10), stroke(1, 50)], tags: [{ unit_type: 'symbol', identity: '∫', stroke_ids: [0], attrs: {} }, { unit_type: 'char', identity: 'x', stroke_ids: [1], attrs: { context: 'superscript' } }] },
    { ...base, id: 'c', kind: 'diagram', status: 'skipped', prompt: { text: 'd', source: 'generator', diagram: { type: 'circuit', instructions: 'i', components: [{ type: 'resistor', label: 'R1' }], netlist: 'R1 in out 1k', elements: [] } }, strokes: [], tags: [] },
    { ...base, id: 'd', kind: 'free', prompt: { text: 'free', source: 'user' }, transcript: 'abc', strokes: [stroke(0, 10)], tags: [] },
  ];
  return { ...meta, samples };
}

describe('export', () => {
  it('validates against the JSON schema', () => {
    const exp = buildExport([fakeSession()]);
    const r = validateExport(exp);
    expect(r.errors).toEqual([]);
    expect(r.valid).toBe(true);
    expect(exp.sessions[0].samples).toHaveLength(4);
  });
  it('reports errors on invalid data', () => {
    const exp = buildExport([fakeSession()]) as unknown as { sessions: { stylus: string }[] };
    exp.sessions[0].stylus = 'banana';
    const r = validateExport(exp);
    expect(r.valid).toBe(false);
    expect(r.errors.join()).toContain('stylus');
    const e2 = JSON.parse(JSON.stringify(buildExport([fakeSession()])));
    e2.sessions[0].samples[0].strokes[0].points[0] = [1, 2, 3];
    expect(validateExport(e2).valid).toBe(false);
  });
  it('omits empty sessions and round-trips import', () => {
    const empty = { ...fakeSession(), samples: [] };
    expect(buildExport([empty]).sessions).toHaveLength(0);
    const txt = JSON.stringify(buildExport([fakeSession()]));
    expect(parseImport(txt).sessions).toHaveLength(1);
    expect(() => parseImport('{}')).toThrow();
  });
});

describe('IndexedDB store', () => {
  let store: Store;
  beforeEach(async () => {
    store = await Store.open('test-' + Math.random());
  });
  it('round-trips sessions and samples, merges imports', async () => {
    const s = fakeSession();
    const { samples, ...meta } = s;
    await store.putSession(meta);
    for (const x of samples) await store.putSample(meta.id, x);
    const all = await store.getAllSessions();
    expect(all).toHaveLength(1);
    expect(all[0].samples.map((x) => x.id).sort()).toEqual(['a', 'b', 'c', 'd']);
    expect(all[0].samples.find((x) => x.id === 'b')!.tags).toHaveLength(2);
    expect(validateExport(buildExport(all)).valid).toBe(true);
    expect(await store.getSamples(meta.id)).toHaveLength(4);
    await store.deleteSample('a');
    expect(await store.getSamples()).toHaveLength(3);
    const r = await store.importSessions([s]);
    expect(r).toEqual({ sessions: 1, samples: 4 });
    expect(await store.getSamples()).toHaveLength(4);
    await store.clearAll();
    expect(await store.getSamples()).toHaveLength(0);
  });
});

describe('tagging logic', () => {
  it('auto-tags symbols by left-to-right clusters', () => {
    const strokes = [stroke(0, 10), stroke(1, 100), stroke(2, 105, 70), stroke(3, 200)];
    const tags = autoTagSymbols(strokes, ['a', 'b', 'c']);
    expect(tags.map((t) => t.stroke_ids)).toEqual([[0], [1, 2], [3]]);
    expect(tags.map((t) => t.identity)).toEqual(['a', 'b', 'c']);
    // more clusters than symbols: closest merge
    const t2 = autoTagSymbols([stroke(0, 10), stroke(1, 40), stroke(2, 200)], ['p', 'q']);
    expect(t2.map((t) => t.stroke_ids)).toEqual([[0, 1], [2]]);
  });
  it('assign moves strokes between tags; hit test and lasso', () => {
    let tags = assignTag([], { unit_type: 'symbol', identity: 'a', stroke_ids: [0, 1], attrs: {} });
    tags = assignTag(tags, { unit_type: 'symbol', identity: 'b', stroke_ids: [1], attrs: {} });
    expect(tags.map((t) => [t.identity, t.stroke_ids])).toEqual([['a', [0]], ['b', [1]]]);
    const strokes = [stroke(0, 10), stroke(1, 100)];
    expect(hitTest(strokes, 20, 52)).toBe(0);
    expect(hitTest(strokes, 500, 500)).toBeNull();
    expect(strokesInPolygon(strokes, [[0, 0], [60, 0], [60, 100], [0, 100]])).toEqual([0]);
  });
});
