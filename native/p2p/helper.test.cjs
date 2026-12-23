'use strict'

const assert = require('node:assert/strict')
const { randomBytes } = require('node:crypto')
const { EventEmitter, once } = require('node:events')
const { PassThrough, Writable } = require('node:stream')
const { test } = require('node:test')
const { setImmediate: turn, setTimeout: wait } = require('node:timers/promises')
const { createTransport, runHelper } = require('./helper.cjs')

const first = '12'.repeat(32)
const next = 'ab'.repeat(32)
const startup = [{ event: 'bootstrapped' }, { event: 'listening' }]
const frame = (generation) => JSON.stringify({ event: 'heartbeat', generation }) + '\n'
const forever = new Promise(() => {})

class Socket extends EventEmitter {
  opened = Promise.resolve(true)
  writes = []
  writable = true
  destroyed = false

  write(line) {
    this.writes.push(line)
    return this.writable
  }

  receive(chunk) {
    this.emit('data', Buffer.from(chunk))
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    queueMicrotask(() => this.emit('close'))
  }
}

function grantWriter(t) {
  const fs = require('node:fs')
  const path = require('node:path')
  const grants = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'puri-write-check-'))
  t.after(() => fs.rmSync(grants, { recursive: true, force: true }))
  let next = 1
  return {
    issue() {
      const grant = next++
      fs.writeFileSync(path.join(grants, String(grant)), '')
      return grant
    },
    revoke(grant) { fs.unlinkSync(path.join(grants, String(grant))) },
    row(row) {
      if (row.op === 'init') return { ...row, grants }
      if (row.op === 'send' && row.grant === undefined) return { ...row, grant: this.issue() }
      return row
    }
  }
}

function parent(t, factory, options) {
  const writer = options?.application ? grantWriter(t) : null
  const rows = []
  const changed = new EventEmitter()
  const input = new PassThrough()
  const output = new Writable({
    write(bytes, _, callback) {
      if (bytes.length) {
        const row = JSON.parse(bytes.toString())
        rows.push(row)
        changed.emit('event', row)
      }
      callback()
    }
  })
  const helper = runHelper(input, output, factory, options)
  t.after(async () => {
    helper.stop()
    await helper.done
    input.destroy()
    output.destroy()
  })
  return {
    ...helper,
    input,
    rows,
    writer,
    command(row) { input.write(JSON.stringify(writer ? writer.row(row) : row) + '\n') },
    async observed(event, generation, count = 1) {
      let index = 0
      const signal = AbortSignal.timeout(3_000)
      while (true) {
        for (; index < rows.length; index++) {
          const row = rows[index]
          if (row.event === event && row.generation === generation && --count === 0) return row
        }
        await once(changed, 'event', { signal })
      }
    }
  }
}

function controlled(t, overrides, options) {
  const actions = []
  let callbacks
  const host = parent(t, (hooks) => {
    callbacks = hooks
    return {
      bootstrap: () => Promise.resolve(),
      listen: () => Promise.resolve(),
      join: (topic) => actions.push(['join', topic]),
      leave: () => actions.push(['leave']),
      refresh: () => actions.push(['refresh']),
      destroy: () => actions.push(['destroy']),
      ...overrides
    }
  }, options)
  return { ...host, ...callbacks, actions }
}

async function topic(host, value = first) {
  host.command({ op: 'topic', topic: value })
  await turn()
}

async function connect(host, socket = new Socket()) {
  host.onConnection(socket)
  await turn()
  return socket
}

function heartbeat(host, generation) {
  host.command({ op: 'heartbeat', generation })
}

test('bootstrap and listen are completed in order; only the latest pending topic is joined', async (t) => {
  const bootstrap = Promise.withResolvers()
  const listen = Promise.withResolvers()
  const host = controlled(t, { bootstrap: () => bootstrap.promise, listen: () => listen.promise })
  await topic(host)
  await topic(host, next)
  heartbeat(host, 8)
  assert.deepEqual(host.rows, [])
  assert.deepEqual(host.actions, [])

  bootstrap.resolve()
  await host.observed('bootstrapped')
  assert.deepEqual(host.rows, startup.slice(0, 1))
  assert.deepEqual(host.actions, [])
  listen.resolve()
  await host.observed('listening')
  assert.deepEqual(host.rows, startup)
  assert.deepEqual(host.actions, [['join', next]])
  const socket = await connect(host)
  assert.deepEqual(socket.writes, [])
})

test('one open connection carries exact safe integers in order, independently of topic rotation', async (t) => {
  const leave = Promise.withResolvers()
  const host = controlled(t, { leave: () => { host.actions.push(['leave']); return leave.promise } })
  await topic(host)
  const opening = Promise.withResolvers()
  const socket = new Socket()
  socket.opened = opening.promise
  host.onConnection(socket)
  heartbeat(host, 1)
  assert.deepEqual(host.rows, startup)
  assert.deepEqual(socket.writes, [])
  opening.resolve(true)
  await host.observed('connected')

  const extra = await connect(host)
  assert.equal(extra.destroyed, true)
  await topic(host, next)
  host.onLookup()
  heartbeat(host, 1)
  assert.deepEqual(host.rows, [...startup, { event: 'connected' }])
  leave.resolve()
  await turn()
  assert.deepEqual(host.actions, [['join', first], ['leave'], ['join', next]])

  host.onLookup()
  const command = Buffer.from('{"op":"heartbeat","generation":9007199254740991}\n')
  host.input.write(command.subarray(0, 13))
  host.input.write(command.subarray(13))
  assert.deepEqual(socket.writes, [frame(1), frame(Number.MAX_SAFE_INTEGER)])
  socket.receive(socket.writes[0].slice(0, 11))
  assert.equal(host.rows.at(-1).event, 'discovered')
  socket.receive(socket.writes[0].slice(11) + socket.writes[1])
  assert.deepEqual(host.rows, [
    ...startup, { event: 'connected' }, { event: 'discovered' },
    { event: 'heartbeat', generation: 1 },
    { event: 'heartbeat', generation: Number.MAX_SAFE_INTEGER }
  ])
  host.command({ op: 'stop' })
  assert.equal(await host.done, 0)
  assert.equal(socket.destroyed, true)
  assert.deepEqual(host.actions.at(-1), ['destroy'])
})

test('no autonomous heartbeat during a stalled parent or remote link', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] })
  const host = controlled(t)
  await topic(host)
  const socket = await connect(host)
  heartbeat(host, 21)
  socket.receive(frame(34))
  t.mock.timers.tick(1_500)
  assert.deepEqual(socket.writes, [frame(21)])
  assert.deepEqual(host.rows, [...startup, { event: 'connected' }, { event: 'heartbeat', generation: 34 }])
  heartbeat(host, 22)
  socket.receive(frame(35))
  assert.deepEqual(socket.writes, [frame(21), frame(22)])
  assert.deepEqual(host.rows.at(-1), { event: 'heartbeat', generation: 35 })
})

test('malformed, private, oversized and burst peer input closes only the socket', async (t) => {
  const host = controlled(t)
  await topic(host)
  for (const incoming of [
    frame(0),
    '{"event":"heartbeat","generation":-1}\n',
    '{"event":"heartbeat","generation":9007199254740992}\n',
    '{"event":"heartbeat","generation":3,"topic":"sensitive-value"}\n',
    Buffer.from([255, 10]),
    ' '.repeat(129),
    frame(3).repeat(65)
  ]) {
    const socket = await connect(host)
    socket.receive(frame(2))
    socket.receive(incoming)
    socket.receive(frame(4))
    await turn()
    assert.equal(socket.destroyed, true)
    assert.deepEqual(host.rows.at(-1), { event: 'disconnected' })
  }
  const socket = await connect(host)
  socket.receive(frame(1) + frame(4))
  assert.equal(host.rows.some((row) => row.event === 'error'), false)
  assert.equal(host.rows.some((row) => row.generation === 0), false)
  assert.equal(host.rows.filter((row) => row.generation === 1).length, 1)
  assert.equal(host.rows.filter((row) => row.generation === 4).length, 1)
  assert.equal(JSON.stringify(host.rows).includes('sensitive-value'), false)
})

test('peer backpressure allows ordered progress after drain but never queues more writes while blocked', async (t) => {
  const host = controlled(t)
  await topic(host)
  const socket = await connect(host)
  socket.writable = false
  heartbeat(host, 80)
  socket.emit('drain')
  heartbeat(host, 81)
  heartbeat(host, 82)
  await turn()
  assert.deepEqual(socket.writes, [frame(80), frame(81)])
  assert.deepEqual(host.rows.at(-1), { event: 'disconnected' })
  const replacement = await connect(host)
  heartbeat(host, 83)
  assert.deepEqual(replacement.writes, [frame(83)])
})

test('rejects oversized and malformed parent commands without echoing their content', async (t) => {
  for (const command of [
    'a'.repeat(129),
    '{"op":"topic","topic":"PRIVATE"}\n',
    '{"op":"heartbeat","generation":0}\n',
    '{"op":"heartbeat","generation":9007199254740992}\n',
    '{"op":"heartbeat","generation":0.5}\n',
    '{"op":"heartbeat","generation":null}\n'
  ]) {
    const host = controlled(t)
    await host.observed('listening')
    host.input.write(command)
    assert.equal(await host.done, 1)
    assert.deepEqual(host.rows, [...startup, { event: 'error', reason: 'invalid_command' }])
    assert.deepEqual(host.actions, [['destroy']])
  }
})

test('stop and clean EOF do not wait for bootstrap; the exit deadline survives stuck cleanup', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  for (const eof of [false, true]) {
    const bootstrap = Promise.withResolvers()
    let destroys = 0
    const host = controlled(t, {
      bootstrap: () => bootstrap.promise,
      destroy: () => { destroys++; return forever }
    }, { stopMs: 20 })
    if (eof) host.input.end()
    else host.command({ op: 'stop' })
    await turn()
    assert.equal(destroys, 1)
    t.mock.timers.tick(20)
    assert.equal(await host.done, 0)
    bootstrap.resolve()
    await turn()
    assert.deepEqual(host.rows, [])
  }
})

test('startup, denied listen and hung rotation fail with fixed safe categories', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const stalled = controlled(t, { bootstrap: () => forever }, { startupMs: 25 })
  t.mock.timers.tick(25)
  assert.equal(await stalled.done, 1)
  assert.deepEqual(stalled.rows, [{ event: 'error', reason: 'startup_timeout' }])

  const denied = controlled(t, {
    listen: () => Promise.reject(Object.assign(new Error('private IP'), { code: 'EACCES' }))
  })
  assert.equal(await denied.done, 1)
  assert.deepEqual(denied.rows, [startup[0], { event: 'error', reason: 'access_denied' }])

  const rotation = controlled(t, { leave: () => forever }, { leaveMs: 30 })
  await topic(rotation)
  await topic(rotation, next)
  t.mock.timers.tick(30)
  assert.equal(await rotation.done, 1)
  assert.deepEqual(rotation.rows, [...startup, { event: 'error', reason: 'topic_failed' }])
})

test('a parent that stops reading cannot accumulate unbounded output', async () => {
  const input = new PassThrough()
  const output = new Writable({ highWaterMark: 1, write() {} })
  let listened = false
  let destroyed = false
  const host = runHelper(input, output, () => ({
    bootstrap() {},
    listen() { listened = true },
    destroy() { destroyed = true }
  }))
  assert.equal(await host.done, 1)
  assert.equal(listened, false)
  assert.equal(destroyed, true)
  assert.equal(output.writableLength, Buffer.byteLength(JSON.stringify(startup[0]) + '\n'))
  input.destroy()
  output.destroy()
})

test('recovery starts only after a live loss, paces serial refreshes and exhausts its budget', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const firstRefresh = Promise.withResolvers()
  let lookups = 0
  const host = controlled(t, {
    refresh() { return ++lookups === 1 ? firstRefresh.promise : false }
  }, { recoveryDelayMs: 10 })
  await topic(host)
  t.mock.timers.tick(100)
  assert.equal(lookups, 0)
  const unopened = new Socket()
  unopened.opened = forever
  host.onConnection(unopened)
  unopened.destroy()
  await turn()
  t.mock.timers.tick(100)
  assert.equal(lookups, 0)

  const live = await connect(host)
  t.mock.timers.tick(100)
  assert.equal(lookups, 0)
  live.destroy()
  await turn()
  t.mock.timers.tick(9)
  assert.equal(lookups, 0)
  t.mock.timers.tick(1)
  t.mock.timers.tick(100)
  assert.equal(lookups, 1)
  firstRefresh.resolve(false)
  await turn()
  for (let expected = 2; expected <= 8; expected++) {
    t.mock.timers.tick(9)
    assert.equal(lookups, expected - 1)
    t.mock.timers.tick(1)
    assert.equal(lookups, expected)
    await turn()
  }
  t.mock.timers.tick(100)
  assert.equal(lookups, 8)
  const replacement = await connect(host)
  replacement.receive(frame(21))
  await host.observed('heartbeat', 21)
})

test('reconnection, topic replacement, window expiry and stop revoke pending recovery', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let clock = 0
  t.mock.method(performance, 'now', () => clock)
  const inFlight = Promise.withResolvers()
  let lookups = 0
  const host = controlled(t, {
    refresh() { return ++lookups === 1 ? inFlight.promise : false }
  }, { recoveryDelayMs: 10 })
  await topic(host)
  const lose = async (socket) => {
    socket.destroy()
    await turn()
  }

  await lose(await connect(host))
  const replacement = await connect(host)
  t.mock.timers.tick(10)
  assert.equal(lookups, 0)
  await lose(replacement)
  t.mock.timers.tick(10)
  assert.equal(lookups, 1)
  await lose(await connect(host))
  t.mock.timers.tick(30)
  assert.equal(lookups, 1)
  inFlight.resolve(false)
  await turn()
  t.mock.timers.tick(9)
  assert.equal(lookups, 1)
  t.mock.timers.tick(1)
  assert.equal(lookups, 2)
  await turn()

  await topic(host, next)
  t.mock.timers.tick(100)
  assert.equal(lookups, 2)
  await lose(await connect(host))
  clock += 60_000
  t.mock.timers.tick(10)
  assert.equal(lookups, 2)
  await lose(await connect(host))
  host.command({ op: 'stop' })
  assert.equal(await host.done, 0)
  t.mock.timers.tick(100)
  assert.equal(lookups, 2)
})

test('pinned Hyperswarm discovers a private loopback peer and carries ordered frames', { timeout: 6_000 }, async (t) => {
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  const dhtA = network.createNode({ firewalled: false })
  const dhtB = network.createNode({ firewalled: false })
  const a = parent(t, (hooks) => createTransport(hooks, dhtA))
  const b = parent(t, (hooks) => createTransport(hooks, dhtB))
  await Promise.all([a.observed('listening'), b.observed('listening')])
  assert.deepEqual(a.rows, startup)
  assert.deepEqual(b.rows, startup)
  const key = randomBytes(32)
  const hex = key.toString('hex')
  await topic(a, hex)

  let announced = false
  for (let attempts = 0; attempts < 20 && !announced; attempts++) {
    for await (const reply of dhtB.lookup(key)) {
      if (reply.peers.length) announced = true
    }
    if (!announced) await wait(15)
  }
  assert.equal(announced, true)
  assert.deepEqual(a.rows, startup)
  await topic(b, hex)
  await b.observed('discovered')
  await Promise.all([a.observed('connected'), b.observed('connected')])
  heartbeat(a, 97)
  heartbeat(a, 5)
  heartbeat(b, 12)
  await Promise.all([a.observed('heartbeat', 12), b.observed('heartbeat', 5)])
  assert.deepEqual(b.rows.filter((row) => row.event === 'heartbeat').map((row) => row.generation), [97, 5])

  const rotated = randomBytes(32).toString('hex')
  await topic(a, rotated)
  await topic(b, rotated)
  heartbeat(b, 13)
  await a.observed('heartbeat', 13)
  assert.equal(a.rows.some((row) => row.event === 'disconnected'), false)
  assert.equal(b.rows.some((row) => row.event === 'disconnected'), false)
  a.command({ op: 'stop' })
  b.command({ op: 'stop' })
  assert.deepEqual(await Promise.all([a.done, b.done]), [0, 0])
})

test('a survivor finds later listen-only replacements without a network-change stimulus', { timeout: 6_000 }, async (t) => {
  const Hyperswarm = require('hyperswarm')
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  const topicKey = randomBytes(32)
  const dht = network.createNode({ firewalled: false })
  const announce = dht.announce.bind(dht)
  const lookups = []
  const announced = new EventEmitter()
  dht.announce = (...args) => {
    const query = announce(...args)
    lookups.push({
      started: performance.now(),
      done: new Promise((resolve) => query.once('close', resolve))
    })
    announced.emit('lookup')
    return query
  }
  async function lookupAt(index) {
    const signal = AbortSignal.timeout(3_000)
    while (lookups.length <= index) await once(announced, 'lookup', { signal })
    await lookups[index].done
    return lookups[index].started
  }

  const retired = new Set()
  const dial = dht.connect.bind(dht)
  dht.connect = (key, options) => {
    const socket = dial(key, options)
    if (retired.has(key.toString('hex'))) queueMicrotask(() => socket.destroy())
    return socket
  }
  async function listenOnly(generation) {
    const swarm = new Hyperswarm({ dht: network.createNode({ firewalled: false }) })
    t.after(() => swarm.destroy())
    const opened = []
    swarm.on('connection', (socket) => {
      socket.on('error', () => {})
      opened.push(socket)
      void socket.opened.then((open) => {
        if (open) socket.write(frame(generation))
      })
    })
    await swarm.join(topicKey, { server: true, client: false }).flushed()
    return { swarm, opened }
  }

  let current = await listenOnly(1)
  const pace = 80
  const survivor = parent(t, (hooks) => createTransport(hooks, dht), { recoveryDelayMs: pace })
  await survivor.observed('listening')
  await topic(survivor, topicKey.toString('hex'))
  await survivor.observed('heartbeat', 1)
  for (let generation = 2; generation <= 4; generation++) {
    const firstLossLookup = lookups.length
    retired.add(current.swarm.keyPair.publicKey.toString('hex'))
    if (generation === 2) current.opened[0].write(frame(0))
    else current.opened[0].destroy()
    await survivor.observed('disconnected', undefined, generation - 1)
    const firstStarted = await lookupAt(firstLossLookup)
    const replacement = await listenOnly(generation)
    await survivor.observed('heartbeat', generation)
    const secondStarted = await lookupAt(firstLossLookup + 1)
    assert(secondStarted - firstStarted >= pace - 5)
    assert.equal(replacement.opened.length, 1)
    assert.equal(replacement.opened[0].isInitiator, false)
    current = replacement
  }

  assert.deepEqual(survivor.rows.filter(({ event }) =>
    event === 'connected' || event === 'disconnected'
  ).map(({ event }) => event), [
    'connected', 'disconnected', 'connected', 'disconnected', 'connected', 'disconnected', 'connected'
  ])
  assert.equal(survivor.rows.some(({ event }) => event === 'error'), false)
  assert.equal(survivor.rows.some(({ generation }) => generation === 0), false)
  survivor.command({ op: 'stop' })
  assert.equal(await survivor.done, 0)
})

test('four application helpers address Noise streams by handshake, not topic or peer-supplied ID', { timeout: 7_000 }, async (t) => {
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  const shared = randomBytes(32)
  const peers = []
  const senderSockets = new Map()
  const observer = network.createNode({ firewalled: false })
  for (let i = 0; i < 4; i++) {
    const dht = network.createNode({ firewalled: false })
    const peer = parent(t, (hooks) => createTransport({
      ...hooks,
      onConnection(socket, info) {
        if (i === 0) senderSockets.set(socket.remotePublicKey.toString('hex'), socket)
        hooks.onConnection(socket, info)
      }
    }, dht), { application: true })
    peers.push(peer)
    peer.command({ op: 'init', seed: randomBytes(32).toString('hex') })
    await peer.observed('listening')
    await topic(peer, shared.toString('hex'))
    let visible = false
    for (let attempt = 0; attempt < 30 && !visible; attempt++) {
      for await (const result of observer.lookup(shared)) {
        if (result.peers.some((p) => p.publicKey.toString('hex') === peer.rows[0].key)) visible = true
      }
      if (!visible) await wait(10)
    }
    assert(visible)
  }
  await Promise.all(peers.map((p) => p.observed('connected', undefined, 3)))
  const linkTo = (from, to) => from.rows.find((r) => r.event === 'connected' && r.key === to.rows[0].key)
  const handshakes = new Set()
  for (let i = 0; i < peers.length; i++) {
    for (let j = i + 1; j < peers.length; j++) {
      const a = linkTo(peers[i], peers[j])
      const b = linkTo(peers[j], peers[i])
      assert(a && b)
      assert.match(a.handshake, /^[0-9a-f]{128}$/)
      assert.equal(a.handshake, b.handshake)
      handshakes.add(a.handshake)
    }
  }
  assert.equal(handshakes.size, 6)
  const [sender, first, second, isolated] = peers
  const one = linkTo(sender, first)
  const two = linkTo(sender, second)
  const send = (link, text) => sender.command({ op: 'send', link, body: Buffer.from(text).toString('base64') })
  const received = (peer) => peer.rows.filter((r) => r.event === 'frame').map((r) => [r.link, Buffer.from(r.body, 'base64').toString()])
  send(one.link, 'only first')
  send(two.link, 'only second')
  send(one.link, 'after first')
  await Promise.all([first.observed('frame', undefined, 2), second.observed('frame'), sender.observed('sent', undefined, 3)])
  assert.deepEqual(received(first), [[linkTo(first, sender).link, 'only first'], [linkTo(first, sender).link, 'after first']])
  assert.deepEqual(received(second), [[linkTo(second, sender).link, 'only second']])
  assert.deepEqual(received(isolated), [])
  await topic(sender, null)
  const withdrawal = Buffer.from('withdraw').toString('base64')
  sender.command({ op: 'control', link: one.link, body: withdrawal })
  assert((await first.observed('frame', undefined, 3)).body === withdrawal)
  await topic(sender, randomBytes(32).toString('hex'))
  send(one.link, 'reproved on existing link')
  await first.observed('frame', undefined, 4)
  assert.equal(received(first).at(-1)[0], linkTo(first, sender).link)
  sender.command({ op: 'drop', link: one.link })
  await first.observed('disconnected')
  send(one.link, 'never redirect a retired link')
  send(two.link, 'still second')
  await second.observed('frame', undefined, 2)
  assert.equal(received(second).at(-1)[1], 'still second')
  assert.equal(received(first).length, 4)
  assert.deepEqual(received(isolated), [])
  const held = senderSockets.get(isolated.rows[0].key)
  held.cork()
  const grant = sender.writer.issue()
  sender.command({ op: 'send', link: linkTo(sender, isolated).link, body: Buffer.from('revoked').toString('base64'), grant })
  await turn()
  assert(held._writableState.buffered > 0)
  sender.writer.revoke(grant)
  held.uncork()
  await isolated.observed('disconnected')
  assert.deepEqual(received(isolated), [])
  send(two.link, 'same healthy stream after revocation')
  assert.equal((await second.observed('frame', undefined, 3)).link, linkTo(second, sender).link)
  assert.equal(received(second).at(-1)[1], 'same healthy stream after revocation')
  assert(!second.rows.some(r => r.event === 'disconnected'))
  for (const peer of peers) peer.command({ op: 'stop' })
  assert.deepEqual(await Promise.all(peers.map((p) => p.done)), [0, 0, 0, 0])
})

test('application stdio carries the full opaque frame and restart preserves only the key', { timeout: 6_000 }, async (t) => {
  const { spawn } = require('node:child_process')
  const { createInterface } = require('node:readline')
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  const dht = network.createNode({ firewalled: false })
  const a = parent(t, (hooks) => createTransport(hooks, dht), { application: true, recoveryDelayMs: 30 })
  const shared = randomBytes(32).toString('hex')
  a.command({ op: 'init', seed: randomBytes(32).toString('hex') })
  await a.observed('listening')
  await topic(a, shared)
  const seed = randomBytes(32).toString('hex')
  const wrapper = `
    const DHT = require('hyperdht')
    const { runHelper, createTransport } = require('./helper.cjs')
    const node = new DHT({ bootstrap: JSON.parse(process.argv[1]), firewalled: false, host: '127.0.0.1' })
    runHelper(process.stdin, process.stdout, hooks => createTransport(hooks, node), { application: true })
      .done.then(code => process.exit(code))
  `
  const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => /^(systemroot|windir)$/i.test(k)))
  let oldKey, oldHash
  for (let run = 1; run <= 2; run++) {
    const b = spawn(process.execPath, ['--no-global-search-paths', '-e', wrapper, JSON.stringify(network.bootstrap)],
      { cwd: __dirname, env, stdio: ['pipe', 'pipe', 'ignore'] })
    const exit = once(b, 'exit')
    t.after(async () => { if (b.exitCode === null && b.signalCode === null) b.kill(); await exit })
    const lines = createInterface({ input: b.stdout })[Symbol.asyncIterator]()
    const next = async () => {
      const line = await lines.next()
      assert(!line.done)
      return JSON.parse(line.value)
    }
    const writer = grantWriter(t)
    const command = (row) => b.stdin.write(JSON.stringify(writer.row(row)) + '\n')
    command({ op: 'init', seed })
    const identity = await next()
    assert.equal(identity.event, 'identity')
    if (oldKey) assert(identity.key === oldKey)
    oldKey = identity.key
    assert.equal((await next()).event, 'bootstrapped')
    assert.equal((await next()).event, 'listening')
    command({ op: 'topic', topic: shared })
    const remote = await next()
    const here = await a.observed('connected', undefined, run)
    assert(remote.event === 'connected' && remote.key === a.rows[0].key && here.key === identity.key)
    assert(remote.handshake === here.handshake && remote.handshake !== oldHash)
    oldHash = remote.handshake
    const body = randomBytes(32 * 1024).toString('base64')
    a.command({ op: 'send', link: here.link, body })
    const full = await next()
    assert(full.event === 'frame' && full.body === body && full.link === remote.link)
    command({ op: 'send', link: remote.link, body })
    assert((await a.observed('frame', undefined, run)).body === body)
    assert.equal((await next()).event, 'sent')
    command({ op: 'stop' })
    assert.deepEqual(await exit, [0, null])
    await a.observed('disconnected', undefined, run)
  }
})

test('simultaneous announces discover an initially invisible pair without losing healthy links', { timeout: 6_000 }, async (t) => {
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  let revealPair = false
  const keys = []
  const lookups = [0, 0, 0]
  const hosts = []
  for (let i = 0; i < 3; i++) {
    const dht = network.createNode({ firewalled: false })
    const announce = dht.announce.bind(dht)
    dht.announce = (...args) => {
      const attempt = ++lookups[i]
      const query = announce(...args)
      const replies = query[Symbol.asyncIterator].bind(query)
      query[Symbol.asyncIterator] = async function * () {
        for await (const reply of replies()) {
          if (i < 2 && (attempt === 1 || !revealPair)) {
            yield { ...reply, peers: reply.peers.filter(p => p.publicKey.toString('hex') !== keys[1 - i]) }
          } else {
            yield reply
          }
        }
      }
      return query
    }
    const host = parent(t, (hooks) => createTransport(hooks, dht), { application: true, recoveryDelayMs: 180 })
    hosts.push(host)
    host.command({ op: 'init', seed: randomBytes(32).toString('hex') })
  }
  await Promise.all(hosts.map(host => host.observed('listening')))
  keys.push(...hosts.map(host => host.rows[0].key))
  const shared = randomBytes(32).toString('hex')
  for (const host of hosts) host.command({ op: 'topic', topic: shared })
  const connected = (host) => host.rows.filter(r => r.event === 'connected')
  await Promise.all(hosts.map((host, i) => host.observed('connected', undefined, i === 2 ? 2 : 1)))
  assert(connected(hosts[0])[0].key === keys[2] && connected(hosts[1])[0].key === keys[2])
  revealPair = true
  await Promise.all(hosts.map(host => host.observed('connected', undefined, 2)))
  assert(lookups[0] > 1 || lookups[1] > 1)
  const missing = connected(hosts[0]).find(r => r.key === keys[1])
  const healthy = connected(hosts[0]).find(r => r.key === keys[2])
  const body = Buffer.from('after discovery').toString('base64')
  for (const link of [missing.link, healthy.link]) hosts[0].command({ op: 'send', link, body })
  assert((await hosts[1].observed('frame')).body === body)
  assert((await hosts[2].observed('frame')).body === body)
  assert(hosts.every(host => !host.rows.some(r => r.event === 'disconnected')))
  for (const host of hosts) host.command({ op: 'stop' })
  assert.deepEqual(await Promise.all(hosts.map(host => host.done)), [0, 0, 0])
})

test('initial application refreshes exhaust their budget and leave cancels the replacement topic burst', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const host = controlled(t, { publicKey: randomBytes(32) }, { application: true, recoveryDelayMs: 10 })
  host.command({ op: 'init', seed: randomBytes(32).toString('hex') })
  await topic(host)
  const count = () => host.actions.filter(([action]) => action === 'refresh').length
  for (let i = 0; i < 10; i++) {
    t.mock.timers.tick(10)
    await turn()
  }
  const completed = count()
  assert(completed > 0 && completed <= 3)
  await topic(host, next)
  await topic(host, null)
  t.mock.timers.tick(100)
  await turn()
  assert.equal(count(), completed)
  assert.deepEqual(host.actions.at(-1), ['leave'])
})

test('former topics cannot crowd out a new room or evict its continuing proved link', { timeout: 8_000 }, async t => {
  const network = await require('hyperdht/testnet')(2)
  t.after(() => network.destroy())
  const Hyperswarm = require('hyperswarm')
  const hub = parent(t, hooks => createTransport(hooks, network.createNode({ firewalled: false })),
    { application: true, reproofMs: 200, recoveryDelayMs: 80 })
  hub.command({ op: 'init', seed: randomBytes(32).toString('hex') })
  await hub.observed('listening')
  async function newcomer(key) {
    const swarm = new Hyperswarm({ dht: network.createNode({ firewalled: false }) })
    t.after(() => swarm.destroy())
    swarm.on('connection', socket => {
      socket.on('error', () => {})
      socket.on('data', data => socket.write(data))
    })
    await swarm.join(key, { server: true, client: false }).flushed()
    return swarm.keyPair.publicKey.toString('hex')
  }
  let total = 0
  let keeper, last
  for (const count of [3, 3, 2, 1]) {
    const key = randomBytes(32)
    const fresh = []
    for (let i = 0; i < count; i++) fresh.push(await newcomer(key))
    await topic(hub, key.toString('hex'))
    if (keeper) hub.command({ op: 'retain', link: keeper.link, current: true })
    total += count
    await hub.observed('connected', undefined, total)
    const arrivals = fresh.map(key => hub.rows.find(r => r.event === 'connected' && r.key === key))
    assert(arrivals.every(Boolean))
    for (const row of arrivals) hub.command({ op: 'retain', link: row.link, current: true })
    if (total === 6) keeper = arrivals[0]
    last = arrivals.at(-1)
  }
  assert(hub.rows.some(r => r.event === 'disconnected'))
  assert(!hub.rows.some(r => r.event === 'disconnected' && r.link === keeper.link))
  for (const [i, row] of [keeper, last].entries()) {
    const body = randomBytes(32).toString('base64')
    hub.command({ op: 'send', link: row.link, body })
    const received = await hub.observed('frame', undefined, i + 1)
    assert(received.link === row.link && received.body === body)
  }
  hub.command({ op: 'stop' })
  assert.equal(await hub.done, 0)
})
