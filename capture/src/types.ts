import type {
  Sample as GSample,
  Session as GSession,
  Stroke as GStroke,
  Tag as GTag,
  Prompt as GPrompt,
  DiagramSpec as GDiagramSpec,
  HwcloneExport as GExport,
  DeviceInfo,
  CanvasInfo,
  PalmRejection,
} from './schema.gen';

/** [x_px, y_px, t_ms, pressure]. (json-schema-to-typescript cannot express prefixItems tuples.) */
export type Pt = [number, number, number, number];
export type Stroke = Omit<GStroke, 'points'> & { points: Pt[] };
export type Tag = GTag;
export type Prompt = GPrompt;
export type DiagramSpec = GDiagramSpec;
export type Sample = Omit<GSample, 'strokes'> & { strokes: Stroke[]; tags: Tag[] };
export type Session = Omit<GSession, 'samples'> & { samples: Sample[] };
/** Session metadata as kept in IndexedDB (samples live in their own store). */
export type SessionMeta = Omit<GSession, 'samples'>;
export type Export = Omit<GExport, 'sessions'> & { sessions: Session[] };
export type { DeviceInfo, CanvasInfo, PalmRejection };

export type SampleKind = GSample['kind'];
export type PromptMode = SampleKind | 'auto';

export interface VocabSymbol {
  id: string;
  latex: string;
  group: string;
}
export interface VocabComponent {
  id: string;
  label: string;
  terminals: number;
  prefix: string;
  anchors?: string[];
}
export interface Vocab {
  version: number;
  symbols: VocabSymbol[];
  components: VocabComponent[];
  line_identities: string[];
}
export interface Targets {
  version: number;
  repeat_target: number;
  symbol_repeat_target: number;
  component_repeat_target: number;
  contexts: string[];
}
