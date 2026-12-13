'use strict'

const { existsSync } = require('node:fs')
const { isAbsolute, join } = require('node:path')
const { TextDecoder } = require('node:util')

const MAX_LINE_BYTES = 128
const MAX_FRAME_BYTES = 32 * 1024
const MAX_BODY_CHARS = 4 * Math.ceil(MAX_FRAME_BYTES / 3)
const MAX_COMMANDS_PER_SECOND = 256
const MAX_PEER_FRAMES_PER_SECOND = 64
const MAX_CANDIDATES = 8
const REPROOF_MS = 2_000
const NEW_GROUP_SLOTS = 3
const INITIAL_REFRESHES = 3
const FIRST_REFRESH_MS = 1_000
const RECOVERY_DELAY_MS = 4_000
const RECOVERY_ATTEMPTS = 8
const RECOVERY_WINDOW_MS = 60_000
const STARTUP_MS = 20_000
const LEAVE_MS = 12_000
const STOP_MS = 1_000
const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })

function lineReader(receive, invalid, maxBytes = MAX_LINE_BYTES) {
  const line = Buffer.allocUnsafe(maxBytes)
  let length = 0
  return {
    push(chunk) {
      for (let start = 0; start < chunk.length;) {
        const end = chunk.indexOf(10, start)
        const limit = end === -1 ? chunk.length : end
        const size = limit - start
        if (length + size > maxBytes) return invalid()
        chunk.copy(line, length, start, limit)
        length += size
        if (end === -1) return
        let value
        try {
          value = JSON.parse(utf8.decode(line.subarray(0, length)))
        } catch {
          return invalid()
        }
        length = 0
        if (!receive(value)) return
        start = end + 1
      }
    },
    end() {
      if (length !== 0) invalid()
    }
  }
}

function rateLimit(max) {
  let until = 0
  let count = 0
  return () => {
    const now = performance.now()
    if (now >= until) {
      count = 0
      until = now + 1_000
    }
    return ++count <= max
  }
}

function validGeneration(value) {
  return Number.isSafeInteger(value) && value > 0
}

function record(value, fields) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).length === fields
}

function errorCategory(error, fallback) {
  return error?.code === 'EACCES' || error?.code === 'EPERM' ? 'access_denied' : fallback
}

function createTransport({ onConnection, onLookup, onFailure, seed, maxLinks = 1 }, dht) {
  const Hyperswarm = require('./node_modules/hyperswarm')
  dht ??= new (require('./node_modules/hyperdht'))()

  let topic = null
  let discovery = null
  let found = false
  const allowIncoming = rateLimit(4)

  class TopicSwarm extends Hyperswarm {
    _handlePeer(peer, foundTopic) {
      if (!topic?.equals(foundTopic) || peer.publicKey.equals(this.keyPair.publicKey)) return
      if (!found) {
        found = true
        onLookup()
      }
      if (this.connections.size >= maxLinks) return
      const known = this.peers.get(peer.publicKey.toString('hex'))
      if (!known && this.peers.size >= MAX_CANDIDATES) return
      if (known?.waiting) {
        known.relayAddresses = peer.relayAddresses
        known._topic(foundTopic)
        return
      }
      super._handlePeer(peer, foundTopic)
    }

    _connect(peerInfo, queued) {
      super._connect(peerInfo, queued)
      this._maybeDeletePeer(peerInfo)
    }

    _handleFirewall(key, payload) {
      if (!topic || this.destroyed) return true
      if (this.connections.size >= maxLinks && !this._allConnections.has(key)) return true
      if (payload) {
        if (!allowIncoming()) return true
      } else {
        const known = this.peers.get(key.toString('hex'))
        if (!known?.topics.some((knownTopic) => topic.equals(knownTopic))) return true
      }
      return super._handleFirewall(key, payload)
    }
  }

  const swarm = new TopicSwarm({
    dht, seed, maxPeers: maxLinks, maxParallel: maxLinks,
    maxClientConnections: maxLinks, maxServerConnections: maxLinks
  })
  swarm.on('connection', onConnection)
  swarm.on('error', onFailure)
  swarm.server.on('error', onFailure)
  dht.on('error', onFailure)

  return {
    publicKey: swarm.keyPair.publicKey,
    async bootstrap() {
      await dht.fullyBootstrapped()
      if (dht.toArray({ limit: 1 }).length === 0) throw new Error('No routing nodes')
    },
    listen: () => swarm.listen(),
    join(nextTopic) {
      topic = Buffer.from(nextTopic, 'hex')
      found = false
      discovery = swarm.join(topic, { server: true, client: true, limit: MAX_CANDIDATES })
    },
    refresh: () => discovery.refresh({ limit: MAX_CANDIDATES }),
    leave() {
      const previous = discovery
      topic = null
      discovery = null
      return previous.destroy()
    },
    destroy() {
      topic = null
      discovery = null
      return swarm.destroy()
    }
  }
}

function runHelper(input, output, makeTransport = createTransport, {
  startupMs = STARTUP_MS, leaveMs = LEAVE_MS, stopMs = STOP_MS,
  recoveryDelayMs = RECOVERY_DELAY_MS, reproofMs = REPROOF_MS, application = false
} = {}) {
  let transport
  const grants = new WeakMap()
  let grantDir
  let reclaimTimer
  const peers = new Map()
  const maxLinks = application ? MAX_CANDIDATES : 1
  let nextLink = 1
  let desiredTopic = null
  let joinedTopic = null
  let listening = false
  let applying = false
  let stopping = false
  let outputFailed = false
  let startupTimer
  let topicTimer
  let recovery = null
  let recoveryTimer = null
  let refreshing = false
  let finish
  const done = new Promise((resolve) => { finish = resolve })

  function emit(row) {
    if (outputFailed) return
    try {
      if (!application || output.writableLength <= MAX_BODY_CHARS + 128) {
        if (output.write(JSON.stringify(row) + '\n') || application) return
      }
    } catch {}
    outputFailed = true
    stop('internal_error')
  }

  function cancelRecovery() {
    recovery = null
    clearTimeout(recoveryTimer)
    recoveryTimer = null
  }

  function queueRecovery(delay = recoveryDelayMs) {
    if (recovery === null || recoveryTimer !== null || refreshing) return
    if (recovery.remaining === 0 || performance.now() + delay >= recovery.until) {
      recovery = null
      return
    }
    recoveryTimer = setTimeout(() => {
      recoveryTimer = null
      if (performance.now() >= recovery.until) {
        recovery = null
        return
      }
      recovery.remaining--
      if (recovery.minimum) recovery.minimum--
      void refreshTopic(recovery)
    }, delay)
  }

  async function refreshTopic(plan) {
    refreshing = true
    try {
      await transport.refresh()
    } catch (error) {
      if (recovery === plan) stop(errorCategory(error, 'topic_failed'))
    } finally {
      refreshing = false
      if (recovery === plan && !plan.minimum && openPeers() >= plan.target) cancelRecovery()
      queueRecovery()
    }
  }

  function stop(reason) {
    if (stopping) return
    stopping = true
    clearTimeout(startupTimer)
    clearTimeout(topicTimer)
    clearTimeout(reclaimTimer)
    cancelRecovery()
    input.pause()
    for (const peer of peers.values()) closePeer(peer)
    if (reason) emit({ event: 'error', reason })

    const status = reason ? 1 : 0
    const deadline = setTimeout(() => finish(status), stopMs)
    const close = Promise.resolve().then(() => transport?.destroy())
    const drain = outputFailed ? undefined : new Promise((resolve) => output.write('', resolve))
    Promise.allSettled([close, drain]).then(() => {
      clearTimeout(deadline)
      finish(status)
    })
  }

  async function applyTopic() {
    if (applying || !listening || stopping || joinedTopic === desiredTopic) return
    cancelRecovery()
    applying = true
    topicTimer = setTimeout(() => stop('topic_failed'), leaveMs)
    try {
      if (joinedTopic !== null) {
        joinedTopic = null
        await transport.leave()
      }
      if (stopping) return
      joinedTopic = desiredTopic
      if (joinedTopic !== null) {
        transport.join(joinedTopic)
        if (application) {
          recovery = {
            minimum: INITIAL_REFRESHES, remaining: INITIAL_REFRESHES, target: 0,
            until: performance.now() + RECOVERY_WINDOW_MS
          }
          queueRecovery(Math.min(FIRST_REFRESH_MS, recoveryDelayMs))
        }
      }
    } catch (error) {
      stop(errorCategory(error, 'topic_failed'))
    } finally {
      clearTimeout(topicTimer)
      applying = false
    }
  }

  function openPeers() {
    let count = 0
    for (const peer of peers.values()) if (peer.open && !peer.closing) count++
    return count
  }

  function closePeer(peer) {
    if (peer.closing) return
    peer.closing = true
    peer.socket.destroy()
  }

  function reclaimSpace() {
    clearTimeout(reclaimTimer)
    if (!application || stopping || desiredTopic === null || peers.size < maxLinks) return
    const now = performance.now()
    let reserved = 0
    let earliest = Infinity
    for (const peer of peers.values()) {
      if (peer.closing) {
        reserved++
      } else if (!peer.retained) {
        if (peer.expires > now) earliest = Math.min(earliest, peer.expires)
        else {
          peer.info?.reconnect(false)
          closePeer(peer)
          reserved++
        }
      }
      if (reserved === NEW_GROUP_SLOTS) return
    }
    if (earliest < Infinity) reclaimTimer = setTimeout(reclaimSpace, Math.ceil(earliest - now))
  }

  function hasOpenKey(key) {
    for (const other of peers.values()) {
      if (other.open && other.socket.remotePublicKey.equals(key)) return true
    }
    return false
  }

  function onConnection(socket, info) {
    if (stopping || joinedTopic === null || joinedTopic !== desiredTopic || peers.size >= maxLinks) {
      socket.on('error', () => {})
      socket.destroy()
      return
    }

    const peer = {
      socket, info, link: nextLink++, open: false, closing: false, blocked: false,
      retained: false, expires: performance.now() + reproofMs
    }
    const allowFrame = rateLimit(MAX_PEER_FRAMES_PER_SECOND)
    const frames = application ? null : lineReader((row) => {
      if (!allowFrame() || !record(row, 2) || row.event !== 'heartbeat' ||
          !validGeneration(row.generation)) {
        closePeer(peer)
        return false
      }
      emit({ event: 'heartbeat', generation: row.generation })
      return !stopping
    }, () => closePeer(peer))

    peers.set(peer.link, peer)
    reclaimSpace()
    socket.on('error', () => closePeer(peer))
    socket.on('drain', () => { peer.blocked = false })
    socket.on('end', () => closePeer(peer))
    socket.on('close', () => {
      peers.delete(peer.link)
      if (!peer.open || stopping) return
      emit(application ? { event: 'disconnected', link: peer.link } : { event: 'disconnected' })
      if (stopping || joinedTopic === null) return
      recovery = {
        minimum: recovery?.minimum || 0,
        remaining: RECOVERY_ATTEMPTS, until: performance.now() + RECOVERY_WINDOW_MS,
        target: Math.max(openPeers() + 1, recovery?.target || 0)
      }
      queueRecovery()
    })
    void socket.opened.then((open) => {
      if (!open || stopping || peer.closing || !peers.has(peer.link)) return
      if (desiredTopic === null || joinedTopic !== desiredTopic) return closePeer(peer)
      if (application && (!Buffer.isBuffer(socket.remotePublicKey) || socket.remotePublicKey.length !== 32 ||
          !Buffer.isBuffer(socket.handshakeHash) || socket.handshakeHash.length !== 64 ||
          !transport.publicKey.equals(socket.publicKey) ||
          hasOpenKey(socket.remotePublicKey))) {
        closePeer(peer)
        return
      }
      if (application) {
        const writeNoise = socket._write
        socket._write = function (body, done) {
          if (body.length) {
            const grant = grants.get(body)
            grants.delete(body)
            if (peer.closing || (grant !== 0 && (!grant || !existsSync(join(grantDir, String(grant)))))) {
              return done(new Error('Write revoked'))
            }
          }
          writeNoise.call(this, body, done)
        }
      }
      peer.open = true
      if (recovery && !recovery.minimum && openPeers() >= recovery.target) cancelRecovery()
      emit(application ? {
        event: 'connected', link: peer.link,
        key: socket.remotePublicKey.toString('hex'), handshake: socket.handshakeHash.toString('hex')
      } : { event: 'connected' })
      socket.on('data', (bytes) => {
        if (stopping || peer.closing) return
        if (frames) return frames.push(bytes)
        if (!allowFrame() || bytes.length === 0 || bytes.length > MAX_FRAME_BYTES) {
          closePeer(peer)
          return
        }
        emit({ event: 'frame', link: peer.link, body: bytes.toString('base64') })
      })
    })
  }

  function sendHeartbeat(generation) {
    const peer = peers.values().next().value
    if (!peer?.open || peer.closing) return
    if (peer.blocked) {
      closePeer(peer)
      return
    }
    peer.blocked = !peer.socket.write(JSON.stringify({ event: 'heartbeat', generation }) + '\n')
  }

  async function deliver(peer, body, grant) {
    if (!peer?.open || peer.closing) return
    if ((grant !== 0 && desiredTopic === null) || peer.blocked) return closePeer(peer)
    try {
      grants.set(body, grant)
      peer.blocked = !peer.socket.write(body)
      if (!await peer.socket.flush()) return closePeer(peer)
      if (!stopping && !peer.closing) emit({ event: 'sent', link: peer.link })
    } catch {
      closePeer(peer)
    }
  }

  const allowCommand = rateLimit(MAX_COMMANDS_PER_SECOND)
  const commands = lineReader((row) => {
    if (allowCommand()) {
      if (record(row, 1) && row.op === 'stop') {
        stop()
        return false
      }
      if (application && !transport && record(row, 3) && row.op === 'init' &&
          typeof row.grants === 'string' && isAbsolute(row.grants) &&
          typeof row.seed === 'string' && row.seed.length === 64 && /^[a-f0-9]{64}$/.test(row.seed)) {
        grantDir = row.grants
        void start(Buffer.from(row.seed, 'hex'))
        return !stopping
      }
      if (record(row, 2) && row.op === 'topic' &&
          ((application && row.topic === null) ||
           (typeof row.topic === 'string' && row.topic.length === 64 && /^[a-f0-9]{64}$/.test(row.topic)))) {
        if (application && row.topic !== desiredTopic) {
          for (const peer of peers.values()) {
            peer.retained = false
            peer.expires = performance.now() + reproofMs
          }
        }
        desiredTopic = row.topic
        void applyTopic()
        reclaimSpace()
        return !stopping
      }
      if (application && record(row, 3) && row.op === 'retain' && validGeneration(row.link) &&
          typeof row.current === 'boolean') {
        const peer = peers.get(row.link)
        if (peer && peer.retained !== row.current) {
          peer.retained = row.current
          peer.expires = performance.now() + reproofMs
          reclaimSpace()
        }
        return true
      }
      if (application && record(row, 2) && row.op === 'drop' && validGeneration(row.link)) {
        const peer = peers.get(row.link)
        if (peer) closePeer(peer)
        return true
      }
      if (application && ((record(row, 4) && row.op === 'send' && validGeneration(row.grant)) ||
          (record(row, 3) && row.op === 'control')) && validGeneration(row.link) &&
          typeof row.body === 'string' && row.body.length > 0 && row.body.length <= MAX_BODY_CHARS) {
        const body = Buffer.from(row.body, 'base64')
        if (body.length > 0 && body.length <= MAX_FRAME_BYTES && body.toString('base64') === row.body) {
          void deliver(peers.get(row.link), body, row.op === 'control' ? 0 : row.grant)
          return !stopping
        }
      }
      if (!application && record(row, 2) && row.op === 'heartbeat' && validGeneration(row.generation)) {
        sendHeartbeat(row.generation)
        return !stopping
      }
    }
    stop('invalid_command')
    return false
  }, () => stop('invalid_command'), application ? MAX_BODY_CHARS + 128 : MAX_LINE_BYTES)

  startupTimer = setTimeout(() => stop('startup_timeout'), startupMs)
  input.on('error', () => stop('stdin_failed'))
  input.on('data', (bytes) => { if (!stopping) commands.push(bytes) })
  input.on('end', () => {
    commands.end()
    stop()
  })
  output.on('error', () => {
    outputFailed = true
    stop('internal_error')
  })

  async function start(seed) {
    let reason = 'bootstrap_failed'
    try {
      transport = makeTransport({
        seed, maxLinks,
        onConnection,
        onLookup() {
          if (!application && !stopping && joinedTopic === desiredTopic) emit({ event: 'discovered' })
        },
        onFailure(error) { stop(errorCategory(error, 'internal_error')) }
      })
      if (application) emit({ event: 'identity', key: transport.publicKey.toString('hex') })
      await transport.bootstrap()
      if (stopping) return
      emit({ event: 'bootstrapped' })
      if (stopping) return
      reason = 'listen_failed'
      await transport.listen()
      if (stopping) return
      clearTimeout(startupTimer)
      listening = true
      emit({ event: 'listening' })
      void applyTopic()
    } catch (error) {
      stop(errorCategory(error, reason))
    }
  }

  if (!application) void start()
  return { done, stop }
}

if (require.main === module) {
  for (const name of Object.keys(process.env)) {
    if (!/^(systemroot|windir)$/i.test(name)) delete process.env[name]
  }
  const { done, stop } = runHelper(process.stdin, process.stdout, createTransport, {
    application: process.argv[2] === '--application'
  })
  process.on('SIGINT', () => stop())
  process.on('SIGTERM', () => stop())
  process.on('uncaughtException', () => stop('internal_error'))
  process.on('unhandledRejection', () => stop('internal_error'))
  done.then((status) => process.exit(status))
}

module.exports = { createTransport, runHelper }
