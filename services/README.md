# Cloud services

Three Workers share a source workspace, not a deployment or a database. Start with [Broker](broker/README.md) when a question is about **who may receive a credential**. Start with [Relay](agent-relay/README.md) when it is about **which model request ran and how it was accounted for**. For a tool action that changed application state, the owner is back in the [Python application](../docs/architecture.md#agent-conversation).

The daily usage report is the important exception to database isolation: **Relay writes the records; Broker reads aggregates**. A schema change gets rolled out by the writer before the reader depends on it. Sharing a read binding does not transfer migration ownership.

## Homepage

[Homepage](homepage/) serves `https://puripulyheart.salee.sarl`. OpenRouter identifies the app by this exact URL: it is the `HTTP-Referer` (`OPENROUTER_APP_URL`) and the PKCE `callback_url`. A different URL, including a different path, becomes a separate, unnamed OpenRouter app. The page forwards a request carrying `?code=` to the desktop listener at `http://localhost:3000/callback`, so the URL, the port and the page change together with `src/puripuly_heart/core/network_clients.py` and `src/puripuly_heart/app/wiring/wiring_managed_account.py`. Keep large media out of the repository. Deploy with the **Deploy Homepage** workflow from `dev`.

## Local verification

From the repository root in a Linux-native checkout (including WSL-internal storage), `pnpm install --frozen-lockfile` prepares every Worker. `pnpm typecheck` checks the workspace. Use each service's local tests for behavior. Use a dry-run bundle for packaging: in a credential-free shell with isolated Wrangler configuration and `PRIVATE_RESULTS` outside the checkout,

```sh
WRANGLER_SEND_METRICS=false CLOUDFLARE_LOAD_DEV_VARS_FROM_DOT_ENV=false \
  pnpm --filter @puripuly-heart/agent-relay exec wrangler deploy --dry-run \
  --config wrangler.jsonc --outdir "$PRIVATE_RESULTS/relay-bundle"
```

This produces local Worker code. It does not inspect deployed bindings. By contrast, the production workflows check the remote target, and the [support storage verifier](agent-relay/README.md#support-reports) reads Cloudflare even in `verify` mode.

## Local checkout migration

A fresh checkout needs new workspace dependencies. A populated checkout that still uses the former root-level service directories also has **state Git cannot move**:

1. Stop local Wrangler/dev/test processes. Back up each service's complete SQLite state (including sidecars), local secrets/configs, explicit `--persist-to` directories and unclassified metadata privately. Account or Miniflare state can live under an old dependency tree as well as `.wrangler/`.
2. Restore the right state under `services/broker/` or `services/agent-relay/`. Keep external persistence paths, or update all their callers together. If a destination already contains state, resolve which copy is authoritative before writing. Review retained configs for relative paths while preserving the real identities and bindings.
3. Reinstall dependencies in the target checkout instead of copying platform-specific links. The Broker's `verify:config` regenerates disposable Worker types. Keep the backup until the intended Worker and database work together. No production migration, secret rotation or deployment is part of a directory move.
