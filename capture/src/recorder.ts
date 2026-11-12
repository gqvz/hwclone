// DOM-independent stroke recorder. canvas.ts converts PointerEvents into PointerInput.
import type { Pt, Stroke } from './types';

export interface PointerInput {
  pointerId: number;
  pointerType: string; // 'pen' | 'touch' | 'mouse'
  x: number; // CSS px relative to the canvas
  y: number;
  t: number; // event.timeStamp (ms)
  pressure: number;
  width: number;
  height: number;
}

export interface PalmSettings {
  enabled: boolean;
  max_contact_px: number;
}

interface Active {
  pointerId: number;
  pointerType: 'pen' | 'touch' | 'mouse';
  points: Pt[];
  pMin: number;
  pMax: number;
  w: number;
  h: number;
}

export class StrokeRecorder {
  strokes: Stroke[] = [];
  palm: PalmSettings;
  private active: Active | null = null;
  private t0: number | null = null;
  /** Called after any change (live render hook). */
  onChange?: () => void;

  constructor(palm: PalmSettings = { enabled: true, max_contact_px: 30 }) {
    this.palm = palm;
  }

  get activePointerId(): number | null {
    return this.active ? this.active.pointerId : null;
  }
  /** Points of the stroke currently being drawn (for live rendering). */
  get livePoints(): Pt[] | null {
    return this.active ? this.active.points : null;
  }

  /** True when the pointer is a palm per the heuristic (touch whose contact exceeds the threshold). */
  isPalm(e: PointerInput): boolean {
    return (
      this.palm.enabled &&
      e.pointerType === 'touch' &&
      (e.width > this.palm.max_contact_px || e.height > this.palm.max_contact_px)
    );
  }

  /** Returns true if the stroke started. Ignored if another pointer is active or the contact is a palm. */
  down(e: PointerInput): boolean {
    if (this.active) return false;
    if (this.isPalm(e)) return false;
    const type = e.pointerType === 'pen' || e.pointerType === 'touch' ? e.pointerType : 'mouse';
    if (this.t0 === null || this.strokes.length === 0) this.t0 = e.t;
    this.active = { pointerId: e.pointerId, pointerType: type, points: [], pMin: Infinity, pMax: -Infinity, w: 0, h: 0 };
    this.addPoint(e);
    this.onChange?.();
    return true;
  }

  /** Feed move events (already expanded from getCoalescedEvents). Events of other pointers are ignored. */
  move(events: PointerInput[]): void {
    const a = this.active;
    if (!a) return;
    let changed = false;
    for (const e of events) {
      if (e.pointerId !== a.pointerId) continue;
      changed = this.addPoint(e) || changed;
    }
    if (changed) this.onChange?.();
  }

  /** Finish the stroke; returns it (also appended to `strokes`) or null. */
  up(e: PointerInput): Stroke | null {
    const a = this.active;
    if (!a || e.pointerId !== a.pointerId) return null;
    this.addPoint(e);
    this.active = null;
    const stroke: Stroke = {
      id: this.strokes.length,
      pointer_type: a.pointerType,
      points: a.points,
      pressure_reported: a.pMax - a.pMin > 0.01,
      contact_w_px: round2(a.w),
      contact_h_px: round2(a.h),
    };
    this.strokes.push(stroke);
    this.onChange?.();
    return stroke;
  }

  /** pointercancel: drop the in-progress stroke. */
  cancel(pointerId: number): boolean {
    if (!this.active || this.active.pointerId !== pointerId) return false;
    this.active = null;
    this.onChange?.();
    return true;
  }

  undo(): void {
    this.active = null;
    this.strokes.pop();
    if (this.strokes.length === 0) this.t0 = null;
    this.onChange?.();
  }

  clear(): void {
    this.active = null;
    this.strokes = [];
    this.t0 = null;
    this.onChange?.();
  }

  /** Replace strokes (e.g. restoring a draft). */
  load(strokes: Stroke[]): void {
    this.strokes = strokes;
    this.active = null;
    this.t0 = strokes.length ? strokes[0].points[0]?.[2] ?? 0 : null;
    this.onChange?.();
  }

  private addPoint(e: PointerInput): boolean {
    const a = this.active!;
    const t = e.t - (this.t0 ?? e.t);
    const last = a.points[a.points.length - 1];
    if (last && last[0] === e.x && last[1] === e.y && last[2] === t) return false;
    a.points.push([round2(e.x), round2(e.y), round2(t), e.pressure]);
    a.pMin = Math.min(a.pMin, e.pressure);
    a.pMax = Math.max(a.pMax, e.pressure);
    a.w = Math.max(a.w, e.width || 0);
    a.h = Math.max(a.h, e.height || 0);
    return true;
  }
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}
