import { Hono, type Context } from 'hono';
import { bodyLimit } from 'hono/body-limit';

import { createServicePage } from '../../service-page';
import { errorResponse, internalErrorResponse } from './broker-error';
import {
  BROKER_SERVICE_NAME,
  FOUNDATION_RESPONSE,
  type BrokerEnv,
} from './contract';
import {
  handleDiscordAuthStart,
  handleDiscordOpenRouterIssue,
} from './discord-managed-issue';
import { handleQqAuthAssert } from './qq-auth';
import { handleAppActiveDay } from './telemetry';
import { handleManagedKeyDeliveryAck } from './managed-key-delivery';
import { handleManagedOperationResume } from './managed-operation-resume';
import { handleManagedOperationStatus } from './managed-operation';
import { handlePuriToken, puriTokenBodyTooLarge, TOKEN_MAX_BODY_SIZE } from './puri-token';
import { handlePhotoAccess } from './photo-access';
import { handleInstallationRotate, INSTALLATION_ROTATE_PATH } from './installation-rotation';

export const app = new Hono<BrokerEnv>();

const rootPage = createServicePage(
  'Broker',
  'Broker authenticates PuriPuly Heart installations, checks access to managed features, and issues the credentials the app needs to use them. Speech recognition and translation requests do not pass through Broker.',
);

app.onError((_error: Error, c: Context<BrokerEnv>) => {
  return internalErrorResponse(c);
});

app.get('/', (c) => rootPage(new URL(c.req.url), c.req.method) ?? c.notFound());

app.get('/healthz', (c: Context<BrokerEnv>) => {
  return c.json({
    ok: true,
    service: BROKER_SERVICE_NAME,
  });
});

app.get('/v1/foundation', (c: Context<BrokerEnv>) => {
  return c.json(FOUNDATION_RESPONSE);
});

function limitRequestBody(maxSize: number) {
  return bodyLimit({
    maxSize,
    onError: (c) => errorResponse(c, 413, {
      code: 'invalid_request', class: 'terminal', message: 'Request body is too large',
    }),
  });
}

app.post('/v1/puri/token', bodyLimit({
  maxSize: TOKEN_MAX_BODY_SIZE,
  onError: puriTokenBodyTooLarge,
}), handlePuriToken);
app.post(INSTALLATION_ROTATE_PATH, limitRequestBody(8192), handleInstallationRotate);
app.post('/v1/photo/access', bodyLimit({ maxSize: 4096 }), handlePhotoAccess);
app.post('/v1/auth/discord/start', limitRequestBody(8192), handleDiscordAuthStart);
app.post('/v1/auth/qq/assert', handleQqAuthAssert);
app.post('/v1/telemetry/app-active-day', handleAppActiveDay);
app.post('/v1/providers/openrouter/issue', (c) => errorResponse(c, 410, {
  code: 'challenge_expired',
  class: 'retryable',
  subcode: 'release_token_expired',
  message: 'release_token has expired and must be reissued',
  retryAfterMs: 0,
}));
app.post('/v1/providers/openrouter/discord/issue', limitRequestBody(16384), handleDiscordOpenRouterIssue);
app.post('/v1/providers/openrouter/managed-key-delivery/ack', handleManagedKeyDeliveryAck);
app.post('/v1/providers/openrouter/managed-operation/status', handleManagedOperationStatus);
app.post('/v1/providers/openrouter/managed-operation/resume', handleManagedOperationResume);

export default app;
