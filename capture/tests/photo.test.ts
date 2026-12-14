import { describe, expect, it } from 'vitest';
import { buildExport, validateExport } from '../src/export';
import { tracePhoto } from '../src/photo';
import { createSession } from '../src/session';
import { DEFAULTS } from '../src/settings';

function image(rows: string[]): ImageData {
  const width = rows[0].length;
  const data = Uint8ClampedArray.from(rows.flatMap(row =>
    [...row].flatMap(pixel => {
      const gray = pixel === '#' ? 0 : 255;
      return [gray, gray, gray, 255];
    }),
  ));
  return { width, height: rows.length, data, colorSpace: 'srgb' };
}

describe('photo path recovery', () => {
  it('pairs opposite arms at a four-way crossing', () => {
    const strokes = tracePhoto(image([
      '#.....#',
      '.#...#.',
      '..#.#..',
      '...#...',
      '..#.#..',
      '.#...#.',
      '#.....#',
    ]), 135);
    expect(strokes.map(s => s.points.map(([x, y]) => [x, y])))
      .toEqual([
        Array.from({ length: 7 }, (_, i) => [i, i]),
        Array.from({ length: 7 }, (_, i) => [6 - i, i]),
      ]);
  });

  it('keeps closed paths and disconnected dots', () => {
    const strokes = tracePhoto(image([
      '###..##',
      '#.#..##',
      '###....',
    ]), 135);
    expect(strokes).toHaveLength(2);
    const loop = strokes.find(s => s.points.length > 2)!;
    expect(loop.points[0]).toEqual(loop.points.at(-1));
    expect(strokes.find(s => s !== loop)?.points).toHaveLength(1);
  });

  it('exports tagged paths without claiming measured stroke timing or pressure', () => {
    const strokes = tracePhoto(image(['###', '###', '...']), 135);
    expect(strokes).toHaveLength(1);
    expect(strokes[0].pressure_reported).toBe(false);
    expect(strokes[0].points.every(p => p[2] === 0)).toBe(true);
    const session = createSession(DEFAULTS, {
      width_px: 3, height_px: 3, line_spacing_px: 12, first_line_y_px: 0,
    }, { userAgent: 'test', screenW: 3, screenH: 3, dpr: 1 });
    const result = validateExport(buildExport([{ ...session, samples: [{
      id: 'test-photo',
      created_at: new Date().toISOString(),
      kind: 'symbols',
      status: 'ok',
      prompt: { text: 'Photo of handwritten items', source: 'user', source_ref: 'photo-import' },
      strokes,
      tags: [{ unit_type: 'symbol', identity: '−', stroke_ids: [0] }],
    }] }]));
    expect(result).toEqual({ valid: true, errors: [] });
  });
});
