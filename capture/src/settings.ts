// App settings in localStorage (always wrapped: storage can be unavailable).
export interface Settings {
  px_per_mm: number;
  calibrated: boolean;
  palm_enabled: boolean;
  palm_max_contact_px: number;
  line_spacing_mm: number;
  device_model: string;
  stylus: 'passive_capacitive' | 'active_pen' | 'finger' | 'mouse' | 'other';
  posture: 'desk' | 'lap' | 'handheld' | 'standing' | 'other';
  mode: 'neat' | 'normal' | 'rushed';
  writer_id: string;
  notes: string;
  prompt_mode: string;
}

export const DEFAULT_PX_PER_MM = 96 / 25.4;

export const DEFAULTS: Settings = {
  px_per_mm: DEFAULT_PX_PER_MM,
  calibrated: false,
  palm_enabled: true,
  palm_max_contact_px: 30,
  line_spacing_mm: 12,
  device_model: '',
  stylus: 'passive_capacitive',
  posture: 'desk',
  mode: 'normal',
  writer_id: 'me',
  notes: '',
  prompt_mode: 'auto',
};

const KEY = 'hwclone.settings.v1';

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return { ...DEFAULTS, ...(JSON.parse(raw) as Partial<Settings>) };
  } catch {
    /* ignore */
  }
  return { ...DEFAULTS };
}

export function saveSettings(s: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* ignore */
  }
}
