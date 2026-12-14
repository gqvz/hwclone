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
  cancel?(): void;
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
  photo?: HTMLCanvasElement;

  private zoom = 1;
  private viewX = 0;
  private viewY = 0;
  private viewPointer: number | null = null;
  viewSize?: { width: number; height: number };

  private get fitScale(): number {
    if (!this.photo || !this.width || !this.height) return 1;
    return Math.min(this.width / this.photo.width, this.height / this.photo.height);
  }

  get viewScale(): number { return this.fitScale * this.zoom; }

  zoomView(factor: number): void {
    const previous = this.zoom;
    this.zoom = factor === 1 ? 1 : Math.max(1, Math.min(4, previous * factor));
    const ratio = this.zoom / previous;
    this.viewX = factor === 1 ? 0 : this.width / 2 + (this.viewX - this.width / 2) * ratio;
    this.viewY = factor === 1 ? 0 : this.height / 2 + (this.viewY - this.height / 2) * ratio;
    this.render();
  }

  private clampView(): void {
    const size = this.viewSize ?? { width: this.width, height: this.height };
    this.viewX = Math.max(Math.min(0, this.width - size.width * this.viewScale), Math.min(0, this.viewX));
    this.viewY = Math.max(Math.min(0, this.height - size.height * this.viewScale), Math.min(0, this.viewY));
  }
  /** Strokes to show when not recording (tagging). */
  displayStrokes: Stroke[] | null = null;
  private ctx: CanvasRenderingContext2D | null;
  private raf = 0;
  private ro?: ResizeObserver;
  width = 0;
  height = 0;
  onResize?: () => void;
  scrollContainer?: HTMLElement;
  private touches = new Map<number, [number, number]>();
  private scrolling = false;
  private scrollPosition = 0;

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
    c.addEventListener('lostpointercapture', (e) => this.onCancel(e));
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
    this.clampView();
    const ctx = this.ctx;
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = this.css('--paper', '#fffef8');
    ctx.fillRect(0, 0, this.width, this.height);
    const scale = this.viewScale;
    if (!this.photo) {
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

    }

    ctx.translate(this.viewX, this.viewY);
    ctx.scale(scale, scale);
    if (this.photo) ctx.drawImage(this.photo, 0, 0);

    const ink = this.css('--ink', '#10204a');
    const strokes = this.displayStrokes ?? this.recorder.strokes;
    for (const s of strokes) {
      const col = this.overlay.colors?.get(s.id) ?? ink;
      if (this.overlay.selected?.has(s.id)) {
        drawStroke(ctx, s.points, 'rgba(255,170,0,0.45)', 11 / scale);
      }
      drawStroke(ctx, s.points, col, 2.4 / scale);
    }
    const live = this.recorder.livePoints;
    if (live && !this.view) drawStroke(ctx, live, ink, 2.4);
    if (this.overlay.lasso && this.overlay.lasso.length > 1) {
      ctx.strokeStyle = '#e8590c';
      ctx.setLineDash([6 / scale, 4 / scale]);
      ctx.lineWidth = 2 / scale;
      ctx.beginPath();
      this.overlay.lasso.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const [x, y] of this.overlay.markers ?? []) {
      ctx.strokeStyle = '#e03131';
      ctx.lineWidth = 2 / scale;
      ctx.beginPath();
      ctx.arc(x, y, 8 / scale, 0, Math.PI * 2);
      ctx.moveTo(x - 12 / scale, y);
      ctx.lineTo(x + 12 / scale, y);
      ctx.moveTo(x, y - 12 / scale);
      ctx.lineTo(x, y + 12 / scale);
      ctx.stroke();
    }
  }

  toInput(e: PointerEvent): PointerInput {
    const r = this.canvas.getBoundingClientRect();
    return {
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      x: (e.clientX - r.left - this.viewX) / this.viewScale,
      y: (e.clientY - r.top - this.viewY) / this.viewScale,
      t: e.timeStamp,
      pressure: e.pressure,
      width: e.width,
      height: e.height,
    };
  }

  private onDown(e: PointerEvent): void {
    e.preventDefault();
    const input = this.toInput(e);
    if (this.recorder.isPalm(input)) return;
    if ((this.view || this.scrollContainer) && e.pointerType === 'touch') {
      this.touches.set(e.pointerId, [e.clientX, e.clientY]);
      this.canvas.setPointerCapture(e.pointerId);
      const active = this.view ? this.viewPointer : this.recorder.activePointerId;
      if (this.touches.size >= 2 && !this.scrolling && (active === null || this.touches.has(active))) {
        this.scrolling = true;
        this.scrollPosition = this.scrollContainer?.scrollTop ?? 0;
        if (active !== null) this.recorder.cancel(active);
        this.viewPointer = null;
        this.view?.cancel?.();
      }
      if (this.scrolling) return;
    }
    if (this.view) {
      if (this.scrolling || this.viewPointer !== null) return;
      this.viewPointer = e.pointerId;
      this.canvas.setPointerCapture(e.pointerId);
      this.view.down?.(input.x, input.y);
      return;
    }
    if (this.recorder.down(input)) {
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    }
  }

  private onMove(e: PointerEvent): void {
    e.preventDefault();
    const previous = this.touches.get(e.pointerId);
    if (previous) {
      this.touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (this.scrolling) {
        if (this.touches.size >= 2) {
          const dx = (e.clientX - previous[0]) / this.touches.size;
          const dy = (e.clientY - previous[1]) / this.touches.size;
          if (this.view) {
            this.viewX += dx;
            this.viewY += dy;
            this.render();
          } else if (this.scrollContainer) {
            const container = this.scrollContainer;
            const limit = Math.max(0, container.scrollHeight - container.clientHeight);
            this.scrollPosition = Math.max(0, Math.min(limit, this.scrollPosition - dy));
            container.scrollTop = this.scrollPosition;
          }
        }
        return;
      }
    }
    if (this.view) {
      if (this.viewPointer !== e.pointerId) return;
      const p = this.toInput(e);
      this.view.move?.(p.x, p.y);
      return;
    }
    if (this.recorder.activePointerId !== e.pointerId) return;
    const evs = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
    const list = evs.length ? evs : [e];
    this.recorder.move(list.map((x) => this.toInput(x)));
  }

  private onUp(e: PointerEvent): void {
    e.preventDefault();
    if (this.endTouch(e.pointerId)) return;
    if (this.view) {
      if (this.viewPointer !== e.pointerId) return;
      this.viewPointer = null;
      const p = this.toInput(e);
      this.view.up?.(p.x, p.y);
      return;
    }
    this.recorder.up(this.toInput(e));
  }

  private onCancel(e: PointerEvent): void {
    this.endTouch(e.pointerId);
    if (this.viewPointer === e.pointerId) {
      this.viewPointer = null;
      this.view?.cancel?.();
    }
    this.recorder.cancel(e.pointerId);
  }

  private endTouch(pointerId: number): boolean {
    if (!this.touches.delete(pointerId)) return false;
    const wasScrolling = this.scrolling;
    if (this.touches.size === 0) this.scrolling = false;
    return wasScrolling;
  }
}
