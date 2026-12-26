# Cloud services

The Workers share a workspace, not a deployment. [Broker](broker/README.md) decides who can receive credentials. [Relay](agent-relay/README.md) handles Puri requests, managed photo translation and voluntary support reports. The [desktop app](../docs/architecture.md#actions-and-consent) applies approved changes.

Broker and Relay have separate databases. For the daily report, Broker reads aggregates from Relay's database. Relay migrates and writes it first; only then can the reader depend on the new data. Rolling back Worker code does not undo a migration.

[Homepage](homepage/) identifies the app to OpenRouter. `https://puripulyheart.salee.sarl` is both the app referer and the sign-in callback URL. It forwards the authorization code to `http://localhost:3000/callback`. Changing the public URL can create a different app identity; the forwarding address must match the desktop listener.

## Local verification

Use a Linux-native checkout, including WSL's own filesystem. From the repository root, `pnpm install --frozen-lockfile` prepares the workspace and `pnpm typecheck` checks it. Keep local Wrangler state, secrets and databases isolated from production. Back up private state before moving a checkout; reinstall dependencies rather than copying platform-specific links.

A credential-free `wrangler deploy --dry-run` checks bundling, not deployed bindings. Disable loading local secrets and write the bundle outside the checkout. Production workflows and even [support storage verification](agent-relay/README.md#support-reports) contact remote services.
