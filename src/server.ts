import {
  AngularNodeAppEngine,
  createNodeRequestHandler,
  isMainModule,
  writeResponseToNodeResponse,
} from '@angular/ssr/node';
import express from 'express';
import { randomInt } from 'node:crypto';
import { join } from 'node:path';
import agoraToken from 'agora-token';

const { RtcTokenBuilder, RtcRole } = agoraToken;
const DEFAULT_AGORA_APP_ID = '797f7f34c7004f6b875664d22987f442';
const AGORA_CHANNEL_PATTERN = /^[a-zA-Z0-9 !#$%&()+\-:;<=.>?@[\]^_{}|~,]{1,63}$/;
const TOKEN_TTL_SECONDS = 3600;

const browserDistFolder = join(import.meta.dirname, '../browser');

const allowedHosts = ['localhost', '127.0.0.1', '*.run.app', '*.ai.studio'];
const appUrlEnv = (process.env['APP_URL'] || '').trim();
if (appUrlEnv) {
  try {
    const parsedHost = new URL(appUrlEnv).hostname;
    if (parsedHost && !allowedHosts.includes(parsedHost)) {
      allowedHosts.push(parsedHost);
    }
  } catch {
    // Ignore non-URL APP_URL values.
  }
}

const app = express();
const angularApp = new AngularNodeAppEngine({
  allowedHosts,
});

const smallJsonParser = express.json({ limit: '4kb' });
app.use((req, res, next) => {
  if (req.path === '/api/tryon/cloth') {
    next();
    return;
  }
  smallJsonParser(req, res, next);
});

/**
 * Returns the public Agora App ID configured on the server so the browser client
 * and token endpoint always stay in sync. Never returns AGORA_APP_CERTIFICATE.
 */
app.get('/api/agora-config', (_req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const appId = (process.env['AGORA_APP_ID'] || '').trim() || DEFAULT_AGORA_APP_ID;
  const hasCertificate = Boolean((process.env['AGORA_APP_CERTIFICATE'] || '').trim());
  res.json({ appId, hasCertificate });
});

/**
 * Generates short-lived Agora RTC tokens on the server so the App Certificate
 * is never exposed to browser clients.
 */
app.post('/api/agora-token', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');

  const body = req.body as { channelName?: unknown } | undefined;
  const rawChannel = typeof body?.channelName === 'string' ? body.channelName.trim() : '';

  if (!rawChannel || !AGORA_CHANNEL_PATTERN.test(rawChannel)) {
    res.status(400).json({ error: 'Invalid channelName.' });
    return;
  }

  const appId = (process.env['AGORA_APP_ID'] || '').trim() || DEFAULT_AGORA_APP_ID;
  const appCertificate = (process.env['AGORA_APP_CERTIFICATE'] || '').trim();

  if (!appCertificate) {
    res.status(503).json({
      error: 'AGORA_APP_CERTIFICATE is not configured on the server.',
    });
    return;
  }

  try {
    const uid = randomInt(1, 2_147_483_647);
    const token = RtcTokenBuilder.buildTokenWithUid(
      appId,
      appCertificate,
      rawChannel,
      uid,
      RtcRole.PUBLISHER,
      TOKEN_TTL_SECONDS,
      TOKEN_TTL_SECONDS,
    );

    res.json({
      appId,
      channelName: rawChannel,
      uid,
      token,
      expiresIn: TOKEN_TTL_SECONDS,
    });
  } catch (err) {
    console.error('Failed to build Agora RTC token:', err instanceof Error ? err.message : 'unknown error');
    res.status(500).json({ error: 'Failed to generate call token.' });
  }
});

interface Point2D {
  x: number;
  y: number;
  visibility?: number;
}

interface ClothContour {
  shOutL: number;
  shOutR: number;
  chestHalf: number;
  waistHalf: number;
  hemHalf: number;
  cuffHalfL: number;
  cuffHalfR: number;
}

interface SellerPosePayload {
  sL: Point2D;
  sR: Point2D;
  hL: Point2D;
  hR: Point2D;
  eL?: Point2D;
  eR?: Point2D;
  wL?: Point2D;
  wR?: Point2D;
  nose?: Point2D;
  mouthL?: Point2D;
  mouthR?: Point2D;
  contour?: ClothContour;
  hipsVisible: boolean;
}

interface BodyMeasurements {
  height: number;
  shoulder: number;
  arm: number;
  torso: number;
  legs: number;
}

interface TryOnRoomState {
  sellerPose: SellerPosePayload | null;
  clothDataUrl: string | null;
  measurements: BodyMeasurements | null;
  transferEnabled: boolean;
}

const VALID_CLOTH_DATA_URL = /^data:image\/(webp|png|jpeg);base64,[A-Za-z0-9+/=]+$/;
const MAX_CLOTH_DATA_URL_LEN = 380_000;
const tryOnRooms = new Map<string, TryOnRoomState>();
const tryOnClients = new Map<string, Set<express.Response>>();

function getTryOnRoom(room: string): TryOnRoomState {
  let state = tryOnRooms.get(room);
  if (!state) {
    state = {
      sellerPose: null,
      clothDataUrl: null,
      measurements: null,
      transferEnabled: true,
    };
    tryOnRooms.set(room, state);
  }
  return state;
}

function broadcastTryOn(room: string, payload: Record<string, unknown>) {
  const clients = tryOnClients.get(room);
  if (!clients || clients.size === 0) return;
  const serialized = `data: ${JSON.stringify(payload)}\n\n`;
  for (const clientRes of clients) {
    clientRes.write(serialized);
  }
}

function parseRoom(raw: unknown): string | null {
  const room = typeof raw === 'string' && raw.trim() ? raw.trim() : 'virtual-tryon-demo';
  return AGORA_CHANNEL_PATTERN.test(room) ? room : null;
}

function isValidMeasurement(val: unknown, min: number, max: number): val is number {
  return typeof val === 'number' && Number.isFinite(val) && val >= min && val <= max;
}

function parsePoint(raw: unknown): Point2D | null {
  if (!raw || typeof raw !== 'object') return null;
  const p = raw as { x?: unknown; y?: unknown; visibility?: unknown };
  if (
    typeof p.x !== 'number' ||
    typeof p.y !== 'number' ||
    !Number.isFinite(p.x) ||
    !Number.isFinite(p.y) ||
    p.x < -0.5 ||
    p.x > 1.5 ||
    p.y < -0.5 ||
    p.y > 1.5
  ) {
    return null;
  }
  const out: Point2D = {
    x: Math.round(p.x * 10000) / 10000,
    y: Math.round(p.y * 10000) / 10000,
  };
  if (typeof p.visibility === 'number' && Number.isFinite(p.visibility)) {
    out.visibility = Math.max(0, Math.min(1, Math.round(p.visibility * 100) / 100));
  }
  return out;
}

function parseContour(raw: unknown): ClothContour | null {
  if (!raw || typeof raw !== 'object') return null;
  const c = raw as Record<string, unknown>;
  const inRange = (val: unknown, min: number, max: number): number | null => {
    if (typeof val !== 'number' || !Number.isFinite(val) || val < min || val > max) return null;
    return Math.round(val * 1000) / 1000;
  };
  const shOutL = inRange(c['shOutL'], 0.02, 0.45);
  const shOutR = inRange(c['shOutR'], 0.02, 0.45);
  const chestHalf = inRange(c['chestHalf'], 0.25, 0.95);
  const waistHalf = inRange(c['waistHalf'], 0.22, 0.95);
  const hemHalf = inRange(c['hemHalf'], 0.22, 0.95);
  const cuffHalfL = inRange(c['cuffHalfL'], 0.06, 0.35);
  const cuffHalfR = inRange(c['cuffHalfR'], 0.06, 0.35);
  if (
    shOutL === null ||
    shOutR === null ||
    chestHalf === null ||
    waistHalf === null ||
    hemHalf === null ||
    cuffHalfL === null ||
    cuffHalfR === null
  ) {
    return null;
  }
  return { shOutL, shOutR, chestHalf, waistHalf, hemHalf, cuffHalfL, cuffHalfR };
}

/**
 * Server-Sent Events stream synchronizing the seller's live body pose,
 * extracted cloth cutout, and buyer measurements in real time across devices.
 */
app.get('/api/tryon/events', (req, res) => {
  const room = parseRoom(req.query['room']);
  if (!room) {
    res.status(400).json({ error: 'Invalid room.' });
    return;
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders?.();

  let clients = tryOnClients.get(room);
  if (!clients) {
    clients = new Set();
    tryOnClients.set(room, clients);
  }
  clients.add(res);

  const state = getTryOnRoom(room);
  res.write(`data: ${JSON.stringify({ type: 'state', ...state })}\n\n`);

  const heartbeat = setInterval(() => {
    res.write(': ping\n\n');
  }, 20_000);

  req.on('close', () => {
    clearInterval(heartbeat);
    clients?.delete(res);
    if (clients && clients.size === 0) {
      tryOnClients.delete(room);
    }
  });
});

app.post('/api/tryon/seller-pose', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const body = req.body as { room?: unknown; pose?: unknown } | undefined;
  const room = parseRoom(body?.room);
  if (!room) {
    res.status(400).json({ error: 'Invalid room.' });
    return;
  }

  const rawPose = body?.pose as Record<string, unknown> | undefined;
  if (!rawPose) {
    res.status(400).json({ error: 'Invalid pose.' });
    return;
  }

  const sL = parsePoint(rawPose['sL']);
  const sR = parsePoint(rawPose['sR']);
  const hL = parsePoint(rawPose['hL']);
  const hR = parsePoint(rawPose['hR']);
  if (!sL || !sR || !hL || !hR) {
    res.status(400).json({ error: 'Invalid pose landmarks.' });
    return;
  }

  const pose: SellerPosePayload = {
    sL,
    sR,
    hL,
    hR,
    hipsVisible: Boolean(rawPose['hipsVisible']),
  };
  const optionalKeys = ['eL', 'eR', 'wL', 'wR', 'nose', 'mouthL', 'mouthR'] as const;
  for (const key of optionalKeys) {
    const parsed = parsePoint(rawPose[key]);
    if (parsed) pose[key] = parsed;
  }
  const contour = parseContour(rawPose['contour']);
  if (contour) {
    pose.contour = contour;
  }

  const state = getTryOnRoom(room);
  state.sellerPose = pose;
  broadcastTryOn(room, { type: 'seller-pose', pose });
  res.json({ ok: true });
});

app.post('/api/tryon/cloth', express.json({ limit: '512kb' }), (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const body = req.body as { room?: unknown; dataUrl?: unknown } | undefined;
  const room = parseRoom(body?.room);
  if (!room) {
    res.status(400).json({ error: 'Invalid room.' });
    return;
  }

  const dataUrl = typeof body?.dataUrl === 'string' ? body.dataUrl : '';
  if (
    !dataUrl ||
    dataUrl.length > MAX_CLOTH_DATA_URL_LEN ||
    !VALID_CLOTH_DATA_URL.test(dataUrl)
  ) {
    res.status(400).json({ error: 'Invalid cloth image payload.' });
    return;
  }

  const state = getTryOnRoom(room);
  if (!state.transferEnabled) {
    res.json({ ok: false, paused: true });
    return;
  }

  state.clothDataUrl = dataUrl;
  broadcastTryOn(room, { type: 'cloth', dataUrl });
  res.json({ ok: true });
});

app.post('/api/tryon/transfer', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const body = req.body as { room?: unknown; enabled?: unknown; clear?: unknown } | undefined;
  const room = parseRoom(body?.room);
  if (!room) {
    res.status(400).json({ error: 'Invalid room.' });
    return;
  }

  const state = getTryOnRoom(room);
  if (typeof body?.enabled === 'boolean') {
    state.transferEnabled = body.enabled;
  }
  if (body?.clear === true) {
    state.clothDataUrl = null;
    state.sellerPose = null;
  }

  broadcastTryOn(room, {
    type: 'transfer',
    enabled: state.transferEnabled,
    cleared: body?.clear === true,
  });
  res.json({ ok: true, enabled: state.transferEnabled });
});

app.post('/api/tryon/measurements', (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const body = req.body as { room?: unknown; measurements?: unknown } | undefined;
  const room = parseRoom(body?.room);
  if (!room) {
    res.status(400).json({ error: 'Invalid room.' });
    return;
  }

  const m = body?.measurements as Partial<BodyMeasurements> | undefined;
  if (
    !m ||
    !isValidMeasurement(m.height, 50, 260) ||
    !isValidMeasurement(m.shoulder, 15, 90) ||
    !isValidMeasurement(m.arm, 20, 120) ||
    !isValidMeasurement(m.torso, 20, 110) ||
    !isValidMeasurement(m.legs, 30, 150)
  ) {
    res.status(400).json({ error: 'Invalid measurements.' });
    return;
  }

  const measurements: BodyMeasurements = {
    height: Math.round(m.height * 10) / 10,
    shoulder: Math.round(m.shoulder * 10) / 10,
    arm: Math.round(m.arm * 10) / 10,
    torso: Math.round(m.torso * 10) / 10,
    legs: Math.round(m.legs * 10) / 10,
  };

  const state = getTryOnRoom(room);
  state.measurements = measurements;
  broadcastTryOn(room, { type: 'measurements', measurements });
  res.json({ ok: true });
});

/**
 * Serve static files from /browser
 */
app.use(
  express.static(browserDistFolder, {
    maxAge: '1y',
    index: false,
    redirect: false,
  }),
);

/**
 * Handle all other requests by rendering the Angular application.
 */
app.use((req, res, next) => {
  angularApp
    .handle(req)
    .then((response) =>
      response ? writeResponseToNodeResponse(response, res) : next(),
    )
    .catch(next);
});

/**
 * Start the server if this module is the main entry point, or it is ran via PM2.
 * The server listens on the port defined by the `PORT` environment variable, or defaults to 4000.
 */
if (isMainModule(import.meta.url) || process.env['pm_id']) {
  const port = process.env['PORT'] || 4000;
  app.listen(port, (error) => {
    if (error) {
      throw error;
    }

    console.log(`Node Express server listening on http://localhost:${port}`);
  });
}

/**
 * Request handler used by the Angular CLI (for dev-server and during build) or Firebase Cloud Functions.
 */
export const reqHandler = createNodeRequestHandler(app);
