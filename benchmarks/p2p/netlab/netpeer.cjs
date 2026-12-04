const assert = require('node:assert/strict')
const { createHash } = require('node:crypto')
const { createRequire } = require('node:module')
const { resolve } = require('node:path')
const { createInterface } = require('node:readline')

const [, , prefix, rawConfig] = process.argv
assert(prefix && rawConfig, 'Usage: node netpeer.cjs <npm prefix> <json config>')
const config = JSON.parse(rawConfig)
const packages = createRequire(resolve(prefix, 'package.json'))
const swarmPackages = createRequire(packages.resolve('hyperswarm'))
const dhtPackages = createRequire(swarmPackages.resolve('hyperdht'))
assert.equal(packages('hyperswarm/package.json').version, '4.17.2')
assert.equal(swarmPackages('hyperdht/package.json').version, '6.36.0')
const Hyperswarm = packages('hyperswarm')
const DHT = swarmPackages('hyperdht')
const BlindRelay = dhtPackages('blind-relay')

const now = () => Number(process.hrtime.bigint()) / 1e6
function log(ev, fields = {}) {
  process.stdout.write(JSON.stringify({ t: now(), node: config.name, ev, ...fields }) + '\n')
}
function keyPairFor(name) {
  return DHT.keyPair(createHash('sha256').update(`puri-netlab:${name}`).digest())
}
function topicFor(name) {
  return createHash('sha256').update(`puri-netlab-topic:${name}`).digest()
}
const names = new Map()
for (const name of config.known || []) names.set(keyPairFor(name).publicKey.toString('hex'), name)
const nameOf = (key) => (key ? names.get(Buffer.from(key).toString('hex')) || 'unknown' : null)
const address = (a) => (a ? `${a.host}:${a.port}` : null)

function natState(dht) {
  return {
    host: dht.host,
    port: dht.port,
    firewalled: dht.firewalled,
    randomized: dht.randomized
  }
}

async function infrastructure() {
  const dht = config.role === 'seed'
    ? DHT.bootstrapper(config.port, config.host, { host: config.host })
    : new DHT({ bootstrap: config.bootstrap, host: config.host, port: config.port, ephemeral: false, firewalled: false })
  await dht.fullyBootstrapped()
  log('ready', natState(dht))
  await new Promise(() => {})
}

const links = new Map()
const forwardSeq = new Map()

function send(conn, message) {
  conn.write(JSON.stringify(message) + '\n')
}

function forwardTick() {
  for (const to of config.forwardTo || []) {
    const seq = forwardSeq.get(to) ?? 0
    forwardSeq.set(to, seq + 1)
    for (const via of config.forwardVia || []) {
      const conn = links.get(via)
      if (conn) send(conn, { k: 'fwd', to, origin: config.name, seq, ts: now() })
    }
  }
}

function attach(conn, label) {
  const remote = nameOf(conn.remotePublicKey)
  const raw = conn.rawStream
  links.set(remote, conn)
  log('open', { remote, via: label, remoteHost: raw?.remoteHost, remotePort: raw?.remotePort })
  let seq = 0
  const timer = setInterval(() => send(conn, { k: 'hb', seq: seq++, ts: now() }), config.heartbeatMs ?? 500)
  send(conn, { k: 'hb', seq: seq++, ts: now() })
  let buffer = ''
  let lastRx = now()
  const kick = config.kickAfterMs
    ? setInterval(() => {
        if (now() - lastRx > config.kickAfterMs) {
          log('kick', { remote, silentMs: now() - lastRx })
          clearInterval(kick)
          conn.destroy()
        }
      }, 100)
    : null
  conn.on('data', (chunk) => {
    lastRx = now()
    buffer += chunk.toString('utf8')
    let index
    while ((index = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, index)
      buffer = buffer.slice(index + 1)
      if (!line) continue
      const message = JSON.parse(line)
      if (message.k === 'fwd') {
        if (message.to === config.name) {
          log('rx', { remote: message.origin, seq: message.seq, sent: message.ts, path: `via:${remote}` })
        } else {
          const next = links.get(message.to)
          if (next) send(next, message)
          else log('fwd_drop', { from: remote, to: message.to })
        }
        continue
      }
      log('rx', { remote, seq: message.seq, sent: message.ts, path: 'direct', remoteHost: conn.rawStream?.remoteHost })
    }
  })
  conn.on('error', (error) => log('conn_error', { remote, code: error.code, message: error.message }))
  conn.on('close', () => {
    clearInterval(timer)
    if (kick) clearInterval(kick)
    if (links.get(remote) === conn) links.delete(remote)
    log('close', { remote })
  })
}

async function peer() {
  const keyPair = keyPairFor(config.name)
  const dht = new DHT({ bootstrap: config.bootstrap, keyPair })
  const relayKey = config.relayThrough ? keyPairFor(config.relayThrough).publicKey : null
  const relayModes = { always: () => relayKey, force: (force) => (force ? relayKey : null) }
  const relayThrough = relayKey ? relayModes[config.relayMode] || relayKey : null
  const allow = config.allow ? new Set(config.allow.map((n) => keyPairFor(n).publicKey.toString('hex'))) : null
  const firewall = allow
    ? (remotePublicKey) => {
        const rejected = !allow.has(Buffer.from(remotePublicKey).toString('hex'))
        if (rejected) log('firewalled', { remote: nameOf(remotePublicKey) })
        return rejected
      }
    : undefined
  const swarm = new Hyperswarm({ dht, keyPair, relayThrough, firewall })
  const connect = dht.connect.bind(dht)
  dht.connect = (publicKey, opts = {}) => {
    const target = nameOf(publicKey)
    const relay = opts.relayThrough ? nameOf(typeof opts.relayThrough === 'function' ? opts.relayThrough() : opts.relayThrough) : null
    const started = now()
    log('attempt', { target, relay })
    const socket = connect(publicKey, opts)
    socket.on('open', () => log('attempt_open', { target, relay, ms: now() - started }))
    socket.on('error', (error) => log('attempt_error', { target, relay, code: error.code, ms: now() - started }))
    return socket
  }
  dht.on('network-change', () => log('network_change', natState(dht)))

  if (config.relayServer) {
    const relayPair = keyPairFor(config.relayServer)
    names.set(relayPair.publicKey.toString('hex'), config.relayServer)
    const relay = new BlindRelay.Server({ createStream: (opts) => dht.createRawStream({ ...opts, framed: true }) })
    const server = dht.createServer((socket) => {
      log('relay_session', { from: nameOf(socket.remotePublicKey) })
      const session = relay.accept(socket, { id: socket.remotePublicKey })
      session.on('error', (error) => log('relay_error', { code: error.code, message: error.message }))
      socket.on('error', () => {})
    })
    await server.listen(relayPair)
    setInterval(() => log('relay_stats', { pairings: relay.stats.pairings, streams: relay.stats.streams }), 5000)
  }

  swarm.on('connection', (conn) => attach(conn, 'swarm'))
  await dht.fullyBootstrapped()
  log('ready', natState(dht))
  await swarm.listen()
  for (const name of config.dial || []) swarm.joinPeer(keyPairFor(name).publicKey)
  if (config.topic) await swarm.join(topicFor(config.topic), { server: true, client: true }).flushed()
  let currentTopic = null
  const topicName = (roster) =>
    config.policy === 'roster' ? `${config.instance}|${[...roster].sort().join(',')}` : config.instance
  function setTopic(name, reason) {
    const key = topicFor(name).toString('hex')
    if (key === currentTopic) {
      log('topic_same', { reason })
      return
    }
    const previous = currentTopic
    currentTopic = key
    const started = now()
    const discovery = swarm.join(Buffer.from(key, 'hex'), { server: true, client: true })
    log('topic_join', { topic: name, reason })
    discovery.flushed().then(() => log('topic_flushed', { topic: name, ms: now() - started }))
    if (previous) swarm.leave(Buffer.from(previous, 'hex')).then(() => log('topic_left', { ms: now() - started }))
  }
  if (config.policy && config.roster) setTopic(topicName(config.roster), 'start')
  if (config.forwardTo) setInterval(forwardTick, config.heartbeatMs ?? 500)

  const input = createInterface({ input: process.stdin })
  input.on('line', async (line) => {
    if (line === 'state') log('state', { ...natState(dht), connections: swarm.connections.size })
    if (line.startsWith('roster ')) {
      const roster = line.slice('roster '.length).split(',')
      log('roster', { roster })
      setTopic(topicName(roster), 'roster')
    }
    if (line === 'quit') {
      await swarm.destroy()
      process.exit(0)
    }
  })
  setInterval(() => log('state', { ...natState(dht), connections: swarm.connections.size }), 10000)
}

async function outsider() {
  const keyPair = keyPairFor(config.name)
  const dht = new DHT({ bootstrap: config.bootstrap, keyPair })
  await dht.fullyBootstrapped()
  log('ready', natState(dht))
  const found = new Map()
  for await (const reply of dht.lookup(topicFor(config.lookupTopic))) {
    log('lookup_reply', {
      from: address(reply.from),
      peers: reply.peers.map((p) => ({ remote: nameOf(p.publicKey), relayAddresses: p.relayAddresses.map(address) }))
    })
    for (const p of reply.peers) found.set(Buffer.from(p.publicKey).toString('hex'), p.publicKey)
  }
  log('lookup_done', { found: [...found.values()].map(nameOf) })
  for (const key of found.values()) {
    const target = nameOf(key)
    const started = now()
    log('attempt', { target })
    const socket = dht.connect(key)
    socket.on('open', () => {
      log('attempt_open', { target, ms: now() - started, remoteHost: socket.rawStream?.remoteHost })
      attach(socket, 'outsider')
    })
    socket.on('error', (error) => log('attempt_error', { target, code: error.code, ms: now() - started }))
  }
  await new Promise(() => {})
}

process.on('uncaughtException', (error) => log('uncaught', { message: String(error?.stack || error) }))
process.on('unhandledRejection', (error) => log('unhandled', { message: String(error?.stack || error) }))
const roles = { peer, outsider }
;(roles[config.role] || infrastructure)().catch((error) => {
  log('fatal', { message: String(error?.stack || error) })
  process.exit(1)
})
