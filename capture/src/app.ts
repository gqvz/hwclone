import { InkCanvas } from './canvas';
import { rulingFor } from './calibrate';
import { computeCounts, type Counts } from './coverage';
import { buildExport, exportFilename, parseImport, validateExport } from './export';
import { nextPrompt, type GeneratedPrompt } from './prompts';
import { StrokeRecorder } from './recorder';
import { mulberry32, uid } from './rng';
import { createSession, currentEnv, sessionMatches } from './session';
import { loadSettings, saveSettings, type Settings } from './settings';
import { requestPersistence, Store, type PersistStatus } from './store';
import type { CanvasInfo, PromptMode, Sample, SampleKind, SessionMeta, Tag } from './types';
import { targets, vocab } from './vocab';
import { showCalibration } from './ui/calibrate-view';
import { btn, download, h, toast } from './ui/dom';
import { showPhotoView, type PhotoMode } from './ui/photo-view';
import { renderPrompt } from './ui/prompt-view';
import { showProgress } from './ui/progress-view';
import { showTagView } from './ui/tag-view';
import { showTranscript } from './ui/transcript-view';

const MODES: PromptMode[] = ['auto', 'prose', 'math', 'symbols', 'diagram', 'free'];

export class App {
  store!: Store;
  settings: Settings = loadSettings();
  session: SessionMeta | null = null;
  samples: Sample[] = [];
  counts: Counts = computeCounts([]);
  current: GeneratedPrompt | null = null;
  lastKind?: SampleKind;
  sessionCount = 0;
  persist: PersistStatus = { supported: false, persisted: false };
  private rng = mulberry32((Date.now() ^ 0x9e3779b9) >>> 0);
  private ink?: InkCanvas;
  private writingCanvas: CanvasInfo | null = null;

  constructor(private root: HTMLElement) {}

  async init(): Promise<void> {
    this.store = await Store.open();
    await this.reloadCounts();
    this.persist = await requestPersistence();
    this.showHome();
  }

  private async reloadCounts(): Promise<void> {
    this.samples = await this.store.getSamples();
    this.counts = computeCounts(this.samples);
  }

  private ctx() {
    return { counts: this.counts, targets, vocab, rng: this.rng };
  }

  // ---------- home / settings ----------
  showHome(): void {
    this.ink?.destroy();
    this.ink = undefined;
    const s = this.settings;
    const inp = (label: string, key: keyof Settings, type = 'text') => {
      const i = h('input', { attrs: { type, value: String(s[key]) } });
      i.addEventListener('change', () => {
        (s as unknown as Record<string, unknown>)[key] = type === 'number' ? Number(i.value) : i.value;
        saveSettings(s);
      });
      return h('label', {}, h('span', { text: label }), i);
    };
    const sel = (label: string, key: keyof Settings, opts: string[]) => {
      const e = h('select');
      for (const o of opts) e.append(h('option', { text: o, attrs: o === s[key] ? { value: o, selected: '' } : { value: o } }));
      e.addEventListener('change', () => {
        (s as unknown as Record<string, unknown>)[key] = e.value;
        saveSettings(s);
      });
      return h('label', {}, h('span', { text: label }), e);
    };
    const palm = h('input', { attrs: { type: 'checkbox', ...(s.palm_enabled ? { checked: '' } : {}) } });
    palm.addEventListener('change', () => { s.palm_enabled = palm.checked; saveSettings(s); });
    const file = h('input', { attrs: { type: 'file', accept: 'application/json,.json', hidden: '' } });
    file.addEventListener('change', async () => {
      const f = file.files?.[0];
      if (!f) return;
      try {
        const exp = parseImport(await f.text());
        const r = await this.store.importSessions(exp.sessions);
        await this.reloadCounts();
        toast(`Imported ${r.sessions} sessions, ${r.samples} samples`);
      } catch (e) {
        alert((e as Error).message);
      }
    });
    const persistLine = this.persist.supported
      ? `Storage: ${this.persist.persisted ? 'persistent (protected from eviction)' : 'NOT persistent (browser may evict; export regularly)'}` + (this.persist.usageMB !== undefined ? ` - ${this.persist.usageMB.toFixed(1)} MB used` : '')
      : 'Storage persistence API not available; export regularly.';
    const persistBtn = btn('Request persistent storage', async () => { this.persist = await requestPersistence(); this.showHome(); });
    this.root.replaceChildren(
      h('div', { class: 'screen home' },
        h('h1', { text: 'hwclone capture' }),
        h('p', { class: 'hint', text: `Date: ${new Date().toLocaleDateString()}  |  ${this.samples.length} samples stored  |  px/mm ${s.px_per_mm.toFixed(3)} (${s.calibrated ? 'calibrated' : 'NOT calibrated'})` }),
        h('div', { class: 'form' },
          inp('Writer id', 'writer_id'),
          inp('Device model (e.g. Galaxy Tab S9 FE)', 'device_model'),
          sel('Stylus', 'stylus', ['passive_capacitive', 'active_pen', 'finger', 'mouse', 'other']),
          sel('Posture', 'posture', ['desk', 'lap', 'handheld', 'standing', 'other']),
          sel('Writing mode', 'mode', ['neat', 'normal', 'rushed']),
          inp('Notes', 'notes'),
          inp('Line spacing (mm)', 'line_spacing_mm', 'number'),
          h('label', {}, h('span', { text: 'Palm rejection (ignore large touch contacts)' }), palm),
          inp('Palm threshold (px)', 'palm_max_contact_px', 'number'),
        ),
        h('div', { class: 'row' },
          btn('Start writing', () => this.showWrite(), 'primary big'),
          btn('Capture from photo', () => this.showPhoto(), 'big'),
          btn('Calibrate screen', () => this.showCalibrate()),
          btn('Progress', () => this.showProgress()),
        ),
        h('div', { class: 'row' },
          btn('Export JSON', () => this.doExport()),
          btn('Import JSON', () => file.click()),
          persistBtn,
        ),
        file,
        h('p', { class: 'hint', text: persistLine }),
        h('p', { class: 'hint', text: 'Tip: rest your hand off the screen or leave palm rejection on; write at normal size on the ruled lines.' }),
      ),
    );
  }

  private photoMode: PhotoMode = 'auto';
  private lastPhotoKind?: SampleKind;

  private showPhoto(): void {
    const sessions = new Map<string, SessionMeta>();
    showPhotoView(this.root, this.ctx(), this.photoMode, this.lastPhotoKind, (mode) => {
      this.photoMode = mode;
    }, async (sample, photo, widthMm) => {
      const pxPerMm = photo.width / widthMm;
      const info: CanvasInfo = {
        width_px: photo.width,
        height_px: photo.height,
        line_spacing_px: this.settings.line_spacing_mm * pxPerMm,
        first_line_y_px: 0,
      };
      let session = sessions.get(sample.id);
      if (!session) {
        session = createSession({
          ...this.settings,
          stylus: 'other',
          px_per_mm: pxPerMm,
          calibrated: true,
          palm_enabled: false,
        }, info, currentEnv());
        sessions.set(sample.id, session);
      }
      await this.store.putSession(session);
      await this.store.putSample(session.id, sample);
      this.samples.push(sample);
      this.counts = computeCounts(this.samples);
      this.lastPhotoKind = sample.kind;
      toast('Photo sample saved');
      this.showPhoto();
    }, () => this.showHome());
  }

  showCalibrate(): void {
    showCalibration(this.root, this.settings.px_per_mm, (v) => {
      if (v) {
        this.settings.px_per_mm = v;
        this.settings.calibrated = true;
        saveSettings(this.settings);
      }
      this.showHome();
    });
  }

  showProgress(back: () => void = () => this.showHome()): void {
    showProgress(this.root, this.counts, this.samples.length, back);
  }

  async doExport(): Promise<void> {
    const exp = buildExport(await this.store.getAllSessions());
    const r = validateExport(exp);
    if (!r.valid) {
      alert('Export does not match the schema:\n' + r.errors.join('\n'));
      return;
    }
    if (!exp.sessions.length) return toast('Nothing to export yet');
    download(exportFilename(), JSON.stringify(exp));
    toast(`Exported ${exp.sessions.reduce((a, s) => a + s.samples.length, 0)} samples`);
  }

  // ---------- writing ----------
  private canvasInfo(): CanvasInfo {
    const i = this.ink!;
    return rulingFor(i.width, i.height, this.settings.px_per_mm, this.settings.line_spacing_mm);
  }

  private applyRuling(): void {
    const c = this.canvasInfo();
    this.ink!.setRuling({ line_spacing_px: c.line_spacing_px, first_line_y_px: c.first_line_y_px, margin_left_px: c.margin_left_px ?? 0 });
  }

  showWrite(): void {
    const s = this.settings;
    const recorder = new StrokeRecorder({ enabled: s.palm_enabled, max_contact_px: s.palm_max_contact_px });
    const promptEl = h('section', { class: 'prompt' });
    const host = h('div', { class: 'canvas-host' });
    const counter = h('span', { class: 'counter' });
    const modeSel = h('select');
    for (const m of MODES) modeSel.append(h('option', { text: m, attrs: m === s.prompt_mode ? { value: m, selected: '' } : { value: m } }));
    modeSel.addEventListener('change', () => { s.prompt_mode = modeSel.value; saveSettings(s); void this.loadPrompt(promptEl, recorder, true); });
    const palmBtn = btn('', () => { s.palm_enabled = !s.palm_enabled; recorder.palm.enabled = s.palm_enabled; saveSettings(s); setPalm(); }, 'small');
    const setPalm = () => (palmBtn.textContent = 'Palm rej: ' + (s.palm_enabled ? 'on' : 'off'));
    setPalm();
    const updateCounter = () => (counter.textContent = `${this.sessionCount} saved this session`);
    updateCounter();
    const screen = h('div', { class: 'screen write' },
      h('header', { class: 'topbar' }, btn('Menu', () => this.showHome(), 'small'), modeSel, palmBtn, btn('Progress', () => this.showProgress(() => this.showWrite()), 'small'), counter),
      promptEl,
      h('p', { class: 'hint scroll-hint', text: 'Drag with two fingers to scroll.' }),
      host,
      h('footer', { class: 'actions' },
        btn('Undo stroke', () => recorder.undo()),
        btn('Clear', () => recorder.clear()),
        btn('Skip', () => void this.finish(recorder, promptEl, 'skip'), 'warn'),
        btn('Save & next', () => void this.finish(recorder, promptEl, 'save'), 'primary big'),
      ),
    );
    this.root.replaceChildren(screen);
    this.ink?.destroy();
    const ink = new InkCanvas(host, recorder);
    ink.scrollContainer = screen;
    this.ink = ink;
    this.writingCanvas = null;
    const prevChange = recorder.onChange;
    recorder.onChange = () => {
      if (!this.writingCanvas && (recorder.livePoints || recorder.strokes.length)) this.writingCanvas = this.canvasInfo();
      prevChange?.();
    };
    ink.onResize = () => this.applyRuling();
    ink.resize();
    this.applyRuling();
    void this.loadPrompt(promptEl, recorder, false);
  }

  private async loadPrompt(el: HTMLElement, recorder: StrokeRecorder, force: boolean): Promise<void> {
    if (this.current && !force && recorder.strokes.length) {
      renderPrompt(el, this.current);
      return;
    }
    if (this.current && !force) {
      renderPrompt(el, this.current);
      return;
    }
    el.replaceChildren(h('div', { class: 'hint', text: 'Loading prompt...' }));
    this.current = await nextPrompt(this.settings.prompt_mode as PromptMode, this.ctx(), this.lastKind);
    recorder.clear();
    this.writingCanvas = null;
    renderPrompt(el, this.current);
  }

  private async ensureSession(info: CanvasInfo): Promise<SessionMeta> {
    if (!this.session || !sessionMatches(this.session, info, this.settings)) {
      this.session = createSession(this.settings, info, currentEnv());
      await this.store.putSession(this.session);
    }
    return this.session;
  }

  private async persistSample(sample: Sample, info: CanvasInfo): Promise<void> {
    const sess = await this.ensureSession(info);
    await this.store.putSample(sess.id, sample);
    this.samples.push(sample);
    this.counts = computeCounts(this.samples);
    this.sessionCount++;
    this.lastKind = sample.kind;
  }

  private async advance(promptEl: HTMLElement, recorder: StrokeRecorder): Promise<void> {
    this.current = null;
    this.showWrite();
    void promptEl;
    void recorder;
  }

  private async finish(recorder: StrokeRecorder, promptEl: HTMLElement, action: 'save' | 'skip'): Promise<void> {
    const gp = this.current;
    if (!gp) return;
    const info = this.writingCanvas ?? this.canvasInfo();
    const base: Sample = { id: uid(), created_at: new Date().toISOString(), kind: gp.kind, status: 'ok', prompt: gp.prompt, strokes: [], tags: [] };
    try {
      if (action === 'skip') {
        // Decision: skipped prompts are stored with status "skipped" and no strokes.
        await this.persistSample({ ...base, status: 'skipped' }, info);
        return await this.advance(promptEl, recorder);
      }
      if (!recorder.strokes.length) return toast('Write something first (or press Skip)');
      const strokes = recorder.strokes.map((st, i) => ({ ...st, id: i }));
      const sample: Sample = { ...base, strokes };
      const back = () => { this.showWriteKeeping(strokes); };
      if (gp.kind === 'prose') {
        await this.persistSample(sample, info);
        toast('Saved');
        return await this.advance(promptEl, recorder);
      }
      if (gp.kind === 'free') {
        showTranscript(this.root, strokes, async (text) => {
          await this.persistSample({ ...sample, transcript: text }, info);
          await this.advance(promptEl, recorder);
        }, back);
        return;
      }
      showTagView(this.root, sample, async (tags: Tag[]) => {
        await this.persistSample({ ...sample, tags }, info);
        toast('Saved');
        await this.advance(promptEl, recorder);
      }, back);
    } catch (e) {
      alert('Could not save: ' + (e as Error).message);
    }
  }

  /** Return from tagging/transcript to the writing screen with the strokes restored. */
  private showWriteKeeping(strokes: Sample['strokes']): void {
    const keep = this.current;
    this.showWrite();
    this.current = keep;
    // showWrite kicked off loadPrompt (which keeps `current` when set); restore strokes once the recorder exists.
    this.ink?.recorder.load(strokes);
  }
}
