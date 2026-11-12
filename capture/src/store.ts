// IndexedDB persistence: `sessions` (metadata) and `samples` (one record per sample, indexed by session).
import type { Sample, Session, SessionMeta } from './types';

const DB_NAME = 'hwclone-capture';
const DB_VERSION = 1;

type StoredSample = Sample & { session_id: string };

function req<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((res, rej) => {
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
function done(tx: IDBTransaction): Promise<void> {
  return new Promise((res, rej) => {
    tx.oncomplete = () => res();
    tx.onerror = () => rej(tx.error);
    tx.onabort = () => rej(tx.error);
  });
}

export class Store {
  constructor(private db: IDBDatabase) {}

  static open(name = DB_NAME): Promise<Store> {
    return new Promise((resolve, reject) => {
      const r = indexedDB.open(name, DB_VERSION);
      r.onupgradeneeded = () => {
        const db = r.result;
        db.createObjectStore('sessions', { keyPath: 'id' });
        const s = db.createObjectStore('samples', { keyPath: 'id' });
        s.createIndex('session_id', 'session_id');
      };
      r.onsuccess = () => resolve(new Store(r.result));
      r.onerror = () => reject(r.error);
    });
  }

  close(): void {
    this.db.close();
  }

  async putSession(meta: SessionMeta): Promise<void> {
    const tx = this.db.transaction('sessions', 'readwrite');
    tx.objectStore('sessions').put(meta);
    await done(tx);
  }

  async putSample(sessionId: string, sample: Sample): Promise<void> {
    const tx = this.db.transaction('samples', 'readwrite');
    tx.objectStore('samples').put({ ...sample, session_id: sessionId } as StoredSample);
    await done(tx);
  }

  async deleteSample(id: string): Promise<void> {
    const tx = this.db.transaction('samples', 'readwrite');
    tx.objectStore('samples').delete(id);
    await done(tx);
  }

  async getSessions(): Promise<SessionMeta[]> {
    const rows = await req(this.db.transaction('sessions').objectStore('sessions').getAll());
    return (rows as SessionMeta[]).sort((a, b) => a.started_at.localeCompare(b.started_at));
  }

  async getSamples(sessionId?: string): Promise<Sample[]> {
    const os = this.db.transaction('samples').objectStore('samples');
    const rows = (await req(sessionId ? os.index('session_id').getAll(sessionId) : os.getAll())) as StoredSample[];
    return rows
      .map(({ session_id: _s, ...rest }) => rest as Sample)
      .sort((a, b) => a.created_at.localeCompare(b.created_at));
  }

  /** All sessions with their samples (sessions without samples are included). */
  async getAllSessions(): Promise<Session[]> {
    const metas = await this.getSessions();
    const rows = (await req(this.db.transaction('samples').objectStore('samples').getAll())) as StoredSample[];
    const by = new Map<string, Sample[]>();
    for (const { session_id, ...s } of rows) {
      if (!by.has(session_id)) by.set(session_id, []);
      by.get(session_id)!.push(s as Sample);
    }
    return metas.map((m) => ({
      ...m,
      samples: (by.get(m.id) ?? []).sort((a, b) => a.created_at.localeCompare(b.created_at)),
    }));
  }

  /** Merge imported sessions: existing ids are overwritten, new ids added. Returns counts. */
  async importSessions(sessions: Session[]): Promise<{ sessions: number; samples: number }> {
    let ns = 0;
    for (const { samples, ...meta } of sessions) {
      await this.putSession(meta);
      ns += samples.length;
      for (const s of samples) await this.putSample(meta.id, { ...s, strokes: s.strokes ?? [], tags: s.tags ?? [] });
    }
    return { sessions: sessions.length, samples: ns };
  }

  async clearAll(): Promise<void> {
    const tx = this.db.transaction(['sessions', 'samples'], 'readwrite');
    tx.objectStore('sessions').clear();
    tx.objectStore('samples').clear();
    await done(tx);
  }
}

export interface PersistStatus {
  supported: boolean;
  persisted: boolean;
  usageMB?: number;
  quotaMB?: number;
}

/** Ask the browser not to evict our storage, and report the result. */
export async function requestPersistence(): Promise<PersistStatus> {
  const st = typeof navigator !== 'undefined' ? navigator.storage : undefined;
  if (!st?.persist) return { supported: false, persisted: false };
  let persisted = false;
  try {
    persisted = (await st.persisted?.()) || (await st.persist());
  } catch {
    /* ignore */
  }
  const out: PersistStatus = { supported: true, persisted };
  try {
    const est = await st.estimate?.();
    if (est) {
      out.usageMB = (est.usage ?? 0) / 1e6;
      out.quotaMB = (est.quota ?? 0) / 1e6;
    }
  } catch {
    /* ignore */
  }
  return out;
}
