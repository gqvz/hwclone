import { describe, expect, it } from 'vitest';
import { StrokeRecorder, type PointerInput } from '../src/recorder';

const ev = (o: Partial<PointerInput>): PointerInput => ({ pointerId: 1, pointerType: 'pen', x: 0, y: 0, t: 1000, pressure: 0.5, width: 2, height: 2, ...o });

describe('StrokeRecorder', () => {
  it('records points relative to sample start with contact maxima', () => {
    const r = new StrokeRecorder();
    expect(r.down(ev({ x: 10, y: 20, t: 1000 }))).toBe(true);
    r.move([ev({ x: 11, y: 21, t: 1010, width: 5 }), ev({ x: 12, y: 22, t: 1020, height: 7 })]);
    const s = r.up(ev({ x: 13, y: 23, t: 1030 }))!;
    expect(s.points[0]).toEqual([10, 20, 0, 0.5]);
    expect(s.points[3][2]).toBe(30);
    expect(s.contact_w_px).toBe(5);
    expect(s.contact_h_px).toBe(7);
    expect(s.pressure_reported).toBe(false);
    expect(s.id).toBe(0);
    // second stroke time continues from the same origin
    r.down(ev({ t: 2000 }));
    expect(r.up(ev({ t: 2005 }))!.points[0][2]).toBe(1000);
  });
  it('detects varying pressure', () => {
    const r = new StrokeRecorder();
    r.down(ev({ pressure: 0.2 }));
    r.move([ev({ x: 1, t: 1001, pressure: 0.4 })]);
    expect(r.up(ev({ x: 2, t: 1002, pressure: 0.3 }))!.pressure_reported).toBe(true);
    r.down(ev({ t: 3000, pressure: 0.5 }));
    r.move([ev({ x: 1, t: 3001, pressure: 0.505 })]);
    expect(r.up(ev({ x: 2, t: 3002, pressure: 0.5 }))!.pressure_reported).toBe(false);
  });
  it('rejects large touch contacts (palm) only when enabled', () => {
    const r = new StrokeRecorder({ enabled: true, max_contact_px: 30 });
    expect(r.down(ev({ pointerType: 'touch', width: 45, height: 10 }))).toBe(false);
    expect(r.down(ev({ pointerType: 'touch', width: 10, height: 31 }))).toBe(false);
    expect(r.down(ev({ pointerType: 'pen', width: 90, height: 90 }))).toBe(true);
    r.cancel(1);
    r.palm.enabled = false;
    expect(r.down(ev({ pointerType: 'touch', width: 45, height: 10 }))).toBe(true);
  });
  it('single active pointer', () => {
    const r = new StrokeRecorder();
    expect(r.down(ev({ pointerId: 1 }))).toBe(true);
    expect(r.down(ev({ pointerId: 2, x: 99 }))).toBe(false);
    r.move([ev({ pointerId: 2, x: 500, t: 1005 })]);
    expect(r.up(ev({ pointerId: 2 }))).toBeNull();
    const s = r.up(ev({ pointerId: 1, t: 1010 }))!;
    expect(s.points.every((p) => p[0] < 100)).toBe(true);
  });
  it('drops the stroke on cancel; undo/clear', () => {
    const r = new StrokeRecorder();
    r.down(ev({}));
    r.move([ev({ x: 5, t: 1001 })]);
    expect(r.cancel(1)).toBe(true);
    expect(r.strokes).toHaveLength(0);
    expect(r.up(ev({}))).toBeNull();
    r.down(ev({}));
    r.up(ev({ t: 1002 }));
    r.down(ev({ t: 1100 }));
    r.up(ev({ t: 1101 }));
    expect(r.strokes).toHaveLength(2);
    r.undo();
    expect(r.strokes).toHaveLength(1);
    r.clear();
    expect(r.strokes).toHaveLength(0);
  });
});
