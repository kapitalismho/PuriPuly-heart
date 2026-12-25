'use strict'

const { appendFileSync } = require('node:fs')
const { join } = require('node:path')
const { createRequire } = require('node:module')

const [mode, stage, candidate, audit, port] = process.argv.slice(2)
const fromStage = createRequire(join(stage, 'package.json'))
const deny = () => {
  appendFileSync(audit, 'unexpected HTTP request\n')
  throw new Error('private P2P fixture forbids HTTP')
}
for (const protocol of ['node:http', 'node:https']) {
  const module = require(protocol)
  module.request = deny
  module.get = deny
}
globalThis.fetch = deny

async function main() {
  if (mode === 'bootstrap') {
    const net = await fromStage('hyperdht/testnet')(2)
    process.stdout.write(`${net.bootstrap[0].port}\n`)
    for await (const _ of process.stdin) {}
    await net.destroy()
    return
  }
  if (mode !== 'helper' || !(Number(port) > 0 && Number(port) <= 65535)) {
    throw new Error('missing private bootstrap endpoint')
  }
  const DHT = fromStage('hyperdht')
  const { createTransport, runHelper } = require(candidate)
  const bootstrap = [{ host: '127.0.0.1', port: Number(port) }]
  appendFileSync(`${audit}.pids`, `${process.pid}\n`)
  const helper = runHelper(process.stdin, process.stdout, (hooks) => createTransport(hooks,
    new DHT({ bootstrap, host: '127.0.0.1', ephemeral: true, firewalled: false })
  ), { application: true })
  process.exit(await helper.done)
}

main().catch(() => { process.exitCode = 1 })
