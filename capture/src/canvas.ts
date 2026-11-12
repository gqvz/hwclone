import { StrokeRecorder, type PointerInput } from './recorder';
import type { Pt, Stroke } from './types';

export interface Ruling {
  line_spacing_px: number;
  first_line_y_px: number;
  margin_left_px: number;
}

export interface ViewHandlers {
  down?(x: number, y: number): void;
  move?(x: number, y: number): void;
  up?(x: number, y: number): void;
}

export interface Overlay {
  /** stroke id -> css color */
  colors?: Map<number, string>;
  selected?: Set<number>;
  lasso?: [number, number][];
  markers?: [number, number][];
}

/** Draw a stroke as a smooth path (quadratic curves through midpoints). */
export function drawStroke(ctx: CanvasRenderingContext2D, pts: Pt[], color: string, width: number): void {
  if (pts.length === 0) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  if (pts.length < 3) {
    const [x, y] = pts[0];
    if (pts.length === 1 || (pts[1][0] === x && pts[1][1] === y)) {
      ctx.beginPath();
      ctx.arc(x, y, width / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(pts[1][0], pts[1][1]);
    ctx.stroke();
    return;
  }
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length - 1; i++) {
    const mx = (pts[i][0] + pts[i + 1][0]) / 2;
    const my = (pts[i][1] + pts[i + 1][1]) / 2;
    ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
  }
  const l = pts[pts.length - 1];
  ctx.lineTo(l[0], l[1]);
  ctx.stroke();
}

export class InkCanvas {
  readonly canvas: HTMLCanvasElement;
  readonly recorder: StrokeRecorder;
  ruling: Ruling = { line_spacing_px: 45, first_line_y_px: 50, margin_left_px: 38 };
  /** When set, pointer events go to these handlers instead of the recorder (tagging view). */
  view: ViewHandlers | null = null;
  overlay: Overlay = {};
  /** Strokes to show when not recording (tagging). */
  displayStrokes: Stroke[] | null = null;
  private ctx: CanvasRenderingContext2D | null;
  private raf = 0;
  private ro?: ResizeObserver;
  width = 0;
  height = 0;
  onResize?: () => void;

  constructor(private host: HTMLElement, recorder: StrokeRecorder = new StrokeRecorder()) {
    this.recorder = recorder;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'ink';
    this.canvas.style.touchAction = 'none';
    host.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');
    recorder.onChange = () => this.schedule();
    const c = this.canvas;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('pointerdown', (e) => this.onDown(e));
    c.addEventListener('pointermove', (e) => this.onMove(e));
    c.addEventListener('pointerup', (e) => this.onUp(e));
    c.addEventListener('pointercancel', (e) => this.onCancel(e));
    if (typeof ResizeObserver !== 'undefined') {
      this.ro = new ResizeObserver(() => this.resize());
      this.ro.observe(host);
    }
    window.addEventListener('resize', this.winResize);
    this.resize();
  }

  private winResize = () => this.resize();

  destroy(): void {
    this.ro?.disconnect();
    window.removeEventListener('resize', this.winResize);
    cancelAnimationFrame(this.raf);
    this.canvas.remove();
  }

  resize(): void {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (w === 0 || h === 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && h === this.height && this.canvas.width === Math.round(w * dpr)) return;
    this.width = w;
    this.height = h;
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = h + 'px';
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.render();
    this.onResize?.();
  }

  setRuling(r: Ruling): void {
    this.ruling = r;
    this.schedule();
  }

  schedule(): void {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      this.render();
    });
  }

  private css(name: string, fallback: string): string {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }

  render(): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = this.css('--paper', '#fffef8');
    ctx.fillRect(0, 0, this.width, this.height);
    // ruled lines + margin
    ctx.lineWidth = 1;
    ctx.strokeStyle = this.css('--rule', '#b9cde6');
    ctx.beginPath();
    for (let y = this.ruling.first_line_y_px; y < this.height; y += this.ruling.line_spacing_px) {
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(this.width, Math.round(y) + 0.5);
    }
    ctx.stroke();
    ctx.strokeStyle = this.css('--margin', '#e8a0a0');
    ctx.beginPath();
    ctx.moveTo(this.ruling.margin_left_px + 0.5, 0);
    ctx.lineTo(this.ruling.margin_left_px + 0.5, this.height);
    ctx.stroke();

    const ink = this.css('--ink', '#10204a');
    const strokes = this.displayStrokes ?? this.recorder.strokes;
    for (const s of strokes) {
      const col = this.overlay.colors?.get(s.id) ?? ink;
      if (this.overlay.selected?.has(s.id)) {
        drawStroke(ctx, s.points, 'rgba(255,170,0,0.45)', 11);
      }
      drawStroke(ctx, s.points, col, 2.4);
    }
    const live = this.recorder.livePoints;
    if (live && !this.view) drawStroke(ctx, live, ink, 2.4);
    if (this.overlay.lasso && this.overlay.lasso.length > 1) {
      ctx.strokeStyle = '#e8590c';
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 2;
      ctx.beginPath();
      this.overlay.lasso.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const [x, y] of this.overlay.markers ?? []) {
      ctx.strokeStyle = '#e03131';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.moveTo(x - 12, y);
      ctx.lineTo(x + 12, y);
      ctx.moveTo(x, y - 12);
      ctx.lineTo(x, y + 12);
      ctx.stroke();
    }
  }

  toInput(e: PointerEvent): PointerInput {
    const r = this.canvas.getBoundingClientRect();
    return {
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      x: e.clientX - r.left,
      y: e.clientY - r.top,
      t: e.timeStamp,
      pressure: e.pressure,
      width: e.width,
      height: e.height,
    };
  }

  private onDown(e: PointerEvent): void {
    e.preventDefault();
    if (this.view) {
      const p = this.toInput(e);
      if (this.recorder.isPalm(p)) return;
      this.canvas.setPointerCapture(e.pointerId);
      this.view.down?.(p.x, p.y);
      return;
    }
    if (this.recorder.down(this.toInput(e))) {
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    }
  }

  private onMove(e: PointerEvent): void {
    e.preventDefault();
    if (this.view) {
      const p = this.toInput(e);
      if (e.buttons || e.pressure > 0) this.view.move?.(p.x, p.y);
      return;
    }
    if (this.recorder.activePointerId !== e.pointerId) return;
    const evs = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
    const list = evs.length ? evs : [e];
    this.recorder.move(list.map((x) => this.toInput(x)));
  }

  private onUp(e: PointerEvent): void {
    e.preventDefault();
    if (this.view) {
      const p = this.toInput(e);
      this.view.up?.(p.x, p.y);
      return;
    }
    this.recorder.up(this.toInput(e));
  }

  private onCancel(e: PointerEvent): void {
    if (this.view) return;
    this.recorder.cancel(e.pointerId);
  }
}
