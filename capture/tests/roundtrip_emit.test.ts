// @ts-ignore -- no @types/node in this project; vitest runs under node
import { writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { buildExport, validateExport } from '../src/export';
import { createSession } from '../src/session';
import { DEFAULTS } from '../src/settings';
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

// Used by tests/test_capture_roundtrip.py: writes a real export built by the app's export code.
const out = (globalThis as unknown as { process: { env: Record<string, string | undefined> } })
  .process.env.HWCLONE_ROUNDTRIP_OUT;

describe.skipIf(!out)('python round-trip emit', () => {
  it('writes an export JSON for hwclone.schema.validate.load_export', () => {
    const s = fakeSession();
    // a pen stroke with reported pressure as well
    s.samples[0].strokes.push({
      id: 9,
      pointer_type: 'pen',
      points: [[5, 5, 0, 0.2], [9, 9, 8, 0.7], [12, 6, 16, 0.4]],
      pressure_reported: true,
      contact_w_px: 2,
      contact_h_px: 2,
    });
    const exp = buildExport([s]);
    expect(validateExport(exp).valid).toBe(true);
    writeFileSync(out!, JSON.stringify(exp));
  });
});
