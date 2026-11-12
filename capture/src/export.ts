import Ajv2020 from 'ajv/dist/2020';
import schema from '../../shared/recording.schema.json';
import type { Export, Session } from './types';

export const APP_VERSION = '1.0.0';
export const SCHEMA_VERSION = '1.0.0';

let validator: ReturnType<Ajv2020['compile']> | null = null;
function getValidator() {
  if (!validator) {
    const ajv = new Ajv2020({ allErrors: true, strict: false });
    validator = ajv.compile(schema);
  }
  return validator;
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
}

export function validateExport(obj: unknown, maxErrors = 20): ValidationResult {
  const v = getValidator();
  const ok = v(obj) as boolean;
  if (ok) return { valid: true, errors: [] };
  const errors = (v.errors ?? []).slice(0, maxErrors).map((e) => `${e.instancePath || '/'} ${e.message ?? 'invalid'}`);
  return { valid: false, errors };
}

/** Build the Export object. Sessions with no samples are omitted. Undefined fields are stripped via JSON round trip. */
export function buildExport(sessions: Session[], now: Date = new Date()): Export {
  const exp: Export = {
    schema_version: SCHEMA_VERSION,
    exported_at: now.toISOString(),
    app_version: APP_VERSION,
    sessions: sessions
      .filter((s) => s.samples.length > 0)
      .map((s) => ({ ...s, samples: s.samples.map((x) => ({ ...x, strokes: x.strokes ?? [], tags: x.tags ?? [] })) })),
  };
  return JSON.parse(JSON.stringify(exp)) as Export;
}

/** Parse + validate an imported file. Throws with readable message on failure. */
export function parseImport(text: string): Export {
  let obj: unknown;
  try {
    obj = JSON.parse(text);
  } catch (e) {
    throw new Error('Not valid JSON: ' + (e as Error).message);
  }
  const r = validateExport(obj);
  if (!r.valid) throw new Error('Does not match the recording schema:\n' + r.errors.join('\n'));
  return obj as Export;
}

export function exportFilename(now: Date = new Date()): string {
  return `hwclone-export-${now.toISOString().replace(/[:.]/g, '-')}.json`;
}
