import { randomBytes } from 'node:crypto';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Plugin } from 'vite';

const ROOT = '/__hwclone_photo';
const MAX_BYTES = 20 * 1024 * 1024;
const EXPIRES_MS = 2 * 60 * 60 * 1000;
const IMAGE_TYPE = /^image\/(?:jpeg|png|webp|avif|heic|heif)$/i;

interface Inbox {
  upload: string;
  expires: number;
  receiving?: boolean;
  photo?: { type: string; data: Buffer };
}

export function photoTransfer(): Plugin {
  const inboxes = new Map<string, Inbox>();
  const uploads = new Map<string, Inbox>();
  const middleware = async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const path = req.url?.split('?')[0] ?? '';
    if (path !== ROOT && !path.startsWith(ROOT + '/')) return next();

    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    const finish = (status: number, message?: string) => {
      res.statusCode = status;
      res.end(message);
    };
    if (req.method === 'POST' && req.headers['x-hwclone-photo'] !== '1') return finish(403);

    const now = Date.now();
    for (const [key, inbox] of inboxes) {
      if (inbox.expires <= now) {
        uploads.delete(inbox.upload);
        inboxes.delete(key);
      }
    }
    if (path === ROOT && req.method === 'POST') {
      if (inboxes.size >= 8) return finish(503, 'Too many open photo links. Try again after one expires.');
      const receive = randomBytes(16).toString('hex');
      const upload = randomBytes(16).toString('hex');
      const inbox: Inbox = { upload, expires: now + EXPIRES_MS };
      inboxes.set(receive, inbox);
      uploads.set(upload, inbox);
      res.setHeader('Content-Type', 'application/json');
      return finish(201, JSON.stringify({ receive, upload }));
    }

    const match = /^\/__hwclone_photo\/(receive|upload)\/([0-9a-f]{32})$/.exec(path);
    if (!match) return finish(404);
    const [, action, key] = match;
    if (action === 'receive' && req.method === 'GET') {
      const inbox = inboxes.get(key);
      if (!inbox) return finish(404);
      inbox.expires = now + EXPIRES_MS;
      if (!inbox.photo) return finish(204);
      const photo = inbox.photo;
      res.setHeader('Content-Type', photo.type);
      res.setHeader('Content-Length', photo.data.length);
      res.on('finish', () => {
        if (inbox.photo === photo) inbox.photo = undefined;
      });
      return res.end(photo.data);
    }
    if (action !== 'upload' || req.method !== 'POST') return finish(405);
    const inbox = uploads.get(key);
    if (!inbox) return finish(404, 'This phone link expired. Open a new link on the laptop.');
    if (inbox.photo || inbox.receiving) return finish(409, 'The laptop already has a photo waiting.');
    const type = req.headers['content-type'] ?? '';
    const length = Number(req.headers['content-length']);
    if (!IMAGE_TYPE.test(type)) return finish(415, 'Choose a JPEG, PNG, WebP, AVIF, or HEIC photo.');
    if (!Number.isSafeInteger(length) || length < 1 || length > MAX_BYTES) {
      return finish(413, 'Choose a photo smaller than 20 MB.');
    }
    inbox.receiving = true;
    try {
      const chunks: Buffer[] = [];
      let received = 0;
      for await (const chunk of req) {
        received += chunk.length;
        if (received > length) return finish(413);
        chunks.push(chunk);
      }
      if (received !== length) return finish(400, 'The upload was incomplete. Try again.');
      inbox.photo = { type, data: Buffer.concat(chunks, received) };
      inbox.expires = Date.now() + EXPIRES_MS;
      finish(204);
    } catch {
      if (!res.destroyed) finish(400, 'The upload was interrupted. Try again.');
    } finally {
      inbox.receiving = false;
    }
  };

  return {
    name: 'hwclone-photo-transfer',
    configureServer(server) { server.middlewares.use(middleware); },
    configurePreviewServer(server) { server.middlewares.use(middleware); },
  };
}
