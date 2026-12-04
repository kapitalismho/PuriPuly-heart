const assert = require('node:assert/strict')
const { randomBytes } = require('node:crypto')
const { createRequire } = require('node:module')
const { resolve } = require('node:path')

const [, , prefix, registryUrl, rawTrials] = process.argv
assert(prefix && registryUrl, 'Usage: node probe.cjs <npm prefix> <registry base URL> [trials]')
const trials = Number(rawTrials || 10)
const packages = createRequire(resolve(prefix, 'package.json'))
const swarmPackages = createRequire(packages.resolve('hyperswarm'))
assert.equal(packages('hyperswarm/package.json').version, '4.17.2')
assert.equal(swarmPackages('hyperdht/package.json').version, '6.36.0')
const Hyperswarm = packages('hyperswarm')
const DHT = swarmPackages('hyperdht')

const now = () => Number(process.hrtime.bigint()) / 1e6
const emit = (row) => process.stdout.write(JSON.stringify(row) + '\n')
const hex = (b) => Buffer.from(b).toString('hex')
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

let trial = null

function mark(name) {
  if (trial && trial.t[name] === undefined) trial.t[name] = now() - trial.t0
}

function onConnection(peer, conn) {
  conn.on('error', () => {})
  if (!trial) return conn.destroy()
  mark(`${peer.name}_open`)
  conn.once('data', () => mark(`${peer.name}_rx`))
  conn.write('hi')
  trial.connections.push(conn)
}

async function makePeer(name) {
  const keyPair = DHT.keyPair(randomBytes(32))
  const dht = new DHT({ keyPair })
  const swarm = new Hyperswarm({ dht, keyPair })
  const started = now()
  await dht.fullyBootstrapped()
  const bootstrapped = now()
  await swarm.listen()
  const peer = {
    name,
    keyPair,
    dht,
    swarm,
    setup: {
      bootstrapMs: Math.round(bootstrapped - started),
      listenMs: Math.round(now() - bootstrapped),
      firewalled: dht.firewalled,
      randomized: dht.randomized,
      relays: swarm.server.relayAddresses.length
    }
  }
  swarm.on('connection', (conn) => onConnection(peer, conn))
  return peer
}

async function waitDone(timeoutMs) {
  const deadline = now() + timeoutMs
  while (now() < deadline) {
    if (trial.t.a_rx !== undefined && trial.t.c_rx !== undefined) return true
    await sleep(5)
  }
  return false
}

async function post(path, body) {
  const res = await fetch(`${registryUrl}/${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body)
  })
  if (!res.ok) throw new Error(`${path} ${res.status}`)
  return res.json()
}

async function topicTrial(a, c) {
  const topic = randomBytes(32)
  trial.t0 = now()
  for (const p of [a, c]) {
    p.swarm.join(topic, { server: true, client: true }).flushed().then(() => mark(`${p.name}_flushed`))
  }
  const ok = await waitDone(30000)
  await Promise.all([a.swarm.leave(topic), c.swarm.leave(topic)])
  return ok
}

async function registryTrial(a, c) {
  const room = hex(randomBytes(32))
  trial.t0 = now()
  await Promise.all(
    [a, c].map(async (p) => {
      const body = await post('register', { room, key: hex(p.keyPair.publicKey), relays: p.swarm.server.relayAddresses })
      mark(`${p.name}_http`)
      trial.colo = body.colo
      trial[`${p.name}_listed`] = body.peers.length
      for (const info of body.peers) {
        const socket = p.dht.connect(Buffer.from(info.key, 'hex'), { keyPair: p.keyPair, relayAddresses: info.relays })
        socket.on('error', () => {})
        socket.on('open', () => onConnection(p, socket))
      }
    })
  )
  const ok = await waitDone(30000)
  await Promise.all([a, c].map((p) => post('leave', { room, key: hex(p.keyPair.publicKey) })))
  return ok
}

async function warmRegistry() {
  const room = hex(randomBytes(32))
  const key = hex(randomBytes(32))
  const times = []
  for (let i = 0; i < 10; i++) {
    const started = now()
    await post('register', { room, key, relays: [] })
    times.push(Math.round(now() - started))
  }
  await post('leave', { room, key })
  emit({ kind: 'warm_registry', ms: times })
}

async function main() {
  for (let i = 0; i < trials; i++) {
    const order = i % 2 === 0 ? ['topic', 'registry'] : ['registry', 'topic']
    for (const variant of order) {
      const [a, c] = await Promise.all([makePeer('a'), makePeer('c')])
      trial = { variant, index: i, t: {}, connections: [] }
      const ok = variant === 'topic' ? await topicTrial(a, c) : await registryTrial(a, c)
      const row = { kind: 'trial', variant, index: i, ok, t: {}, setup: { a: a.setup, c: c.setup } }
      for (const [k, v] of Object.entries(trial.t)) row.t[k] = Math.round(v)
      if (variant === 'registry') Object.assign(row, { colo: trial.colo, a_listed: trial.a_listed, c_listed: trial.c_listed })
      trial = null
      emit(row)
      await Promise.all([a, c].map(async (p) => {
        await p.swarm.destroy()
        await p.dht.destroy()
      }))
    }
  }
  await warmRegistry()
}

main().then(
  () => process.exit(0),
  (error) => {
    emit({ kind: 'fatal', message: String(error?.stack || error) })
    process.exit(1)
  }
)
