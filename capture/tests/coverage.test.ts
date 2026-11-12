import { describe, expect, it } from 'vitest';
import { computeCounts, contextsOf, coverageReport, emptyCounts, scoreText } from '../src/coverage';
import { targets, vocab } from '../src/vocab';
import type { Sample, Targets } from '../src/types';

const T: Targets = { version: 1, repeat_target: 3, symbol_repeat_target: 3, component_repeat_target: 5, contexts: ['^a', 'ab', 'b$', '^i', 'i$', 'cd'] };

describe('contextsOf', () => {
  it('extracts anchors and bigrams per word', () => {
    expect(contextsOf('Ab')).toEqual(['^a', 'ab', 'b$']);
    expect(contextsOf('a I, cd!')).toEqual(['^a', 'a$', '^i', 'i$', '^c', 'cd', 'd$']);
    expect(contextsOf("don't")).toEqual(['^d', 'do', 'on', 'n$', '^t', 't$']);
    expect(contextsOf('123 ---')).toEqual([]);
  });
});

describe('scoring', () => {
  it('sums missing / sqrt(len), counting repeats within the prompt', () => {
    const c = emptyCounts();
    const s = scoreText('ab ab', c, T);
    // each of ^a, ab, b$ occurs twice: 3+2 per context => 15; /sqrt(5)
    expect(s).toBeCloseTo(15 / Math.sqrt(5), 6);
    c.contexts.set('^a', 3);
    c.contexts.set('ab', 3);
    c.contexts.set('b$', 3);
    expect(scoreText('ab', c, T)).toBe(0);
  });
  it('prefers uncovered text', () => {
    const c = emptyCounts();
    c.contexts.set('^a', 5);
    expect(scoreText('i', c, T)).toBeGreaterThan(scoreText('a', c, T));
  });
});

describe('counts', () => {
  const mk = (p: Partial<Sample>): Sample => ({ id: 'x', created_at: 'now', kind: 'prose', status: 'ok', prompt: { text: 'ab', source: 'offline' }, strokes: [], tags: [], ...p });
  it('counts prose text, free transcripts, and tags; skips skipped', () => {
    const c = computeCounts([
      mk({}),
      mk({ status: 'skipped' }),
      mk({ kind: 'free', transcript: 'cd', prompt: { text: 'f', source: 'user' } }),
      mk({ kind: 'math', tags: [{ unit_type: 'symbol', identity: '∫', stroke_ids: [0], attrs: {} }, { unit_type: 'component', identity: 'resistor', stroke_ids: [1], attrs: {} }] }),
    ]);
    expect(c.contexts.get('ab')).toBe(1);
    expect(c.contexts.get('cd')).toBe(1);
    expect(c.symbols.get('∫')).toBe(1);
    expect(c.components.get('resistor')).toBe(1);
  });
  it('report works with real targets', () => {
    const r = coverageReport(emptyCounts(), targets, vocab);
    expect(r.contextsTotal).toBe(targets.contexts.length);
    expect(r.pctCovered).toBe(0);
    expect(r.symbols.length).toBe(vocab.symbols.length);
  });
});
