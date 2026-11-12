import { uid } from './rng';
import type { CanvasInfo, SessionMeta } from './types';
import type { Settings } from './settings';

export interface Env {
  userAgent: string;
  screenW: number;
  screenH: number;
  dpr: number;
}

export function currentEnv(): Env {
  return {
    userAgent: navigator.userAgent,
    screenW: screen.width,
    screenH: screen.height,
    dpr: window.devicePixelRatio || 1,
  };
}

export function createSession(s: Settings, canvas: CanvasInfo, env: Env, now: Date = new Date()): SessionMeta {
  return {
    id: uid(),
    started_at: now.toISOString(),
    writer_id: s.writer_id || 'me',
    device: {
      user_agent: env.userAgent,
      model: s.device_model || null,
      screen_w_px: env.screenW,
      screen_h_px: env.screenH,
      device_pixel_ratio: env.dpr,
      px_per_mm: s.px_per_mm,
      calibrated: s.calibrated,
    },
    stylus: s.stylus,
    posture: s.posture,
    mode: s.mode,
    palm_rejection: { enabled: s.palm_enabled, max_contact_px: s.palm_max_contact_px },
    canvas,
    notes: s.notes || null,
  };
}

/** True when the stored session was recorded with the same canvas geometry and device settings. */
export function sessionMatches(m: SessionMeta, canvas: CanvasInfo, s: Settings): boolean {
  const c = m.canvas;
  return (
    Math.abs(c.width_px - canvas.width_px) <= 1 &&
    Math.abs(c.height_px - canvas.height_px) <= 1 &&
    c.line_spacing_px === canvas.line_spacing_px &&
    c.first_line_y_px === canvas.first_line_y_px &&
    (c.margin_left_px ?? 0) === (canvas.margin_left_px ?? 0) &&
    m.device.px_per_mm === s.px_per_mm &&
    m.stylus === s.stylus &&
    m.posture === s.posture &&
    m.mode === s.mode &&
    (m.device.model ?? '') === s.device_model &&
    (m.notes ?? '') === s.notes &&
    m.palm_rejection?.enabled === s.palm_enabled &&
    m.palm_rejection?.max_contact_px === s.palm_max_contact_px
  );
}
