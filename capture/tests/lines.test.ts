import { describe, expect, it } from 'vitest';
import { wrapLines } from '../src/lines';

describe('wrapLines', () => {
  it('wraps greedily at ~38 chars', () => {
    const t = 'The quick jade fox vaulted over a lazy brook just before the evening quiz began.';
    const ls = wrapLines(t, 38);
    expect(ls.join(' ')).toBe(t);
    for (const l of ls) expect(l.length).toBeLessThanOrEqual(38);
    expect(ls.length).toBeGreaterThan(1);
  });
  it('keeps long words on their own line', () => {
    expect(wrapLines('a ' + 'x'.repeat(50) + ' b', 38)).toEqual(['a', 'x'.repeat(50), 'b']);
  });
  it('empty', () => expect(wrapLines('  ')).toEqual([]));
});
