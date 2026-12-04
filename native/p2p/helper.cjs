'use strict'

const { TextDecoder } = require('node:util')

const MAX_LINE_BYTES = 128
const MAX_COMMANDS_PER_SECOND = 256
const MAX_PEER_FRAMES_PER_SECOND = 64
const MAX_CANDIDATES = 8
const RECOVERY_DELAY_MS = 4_000
const RECOVERY_ATTEMPTS = 8
const RECOVERY_WINDOW_MS = 60_000
const STARTUP_MS = 20_000
const LEAVE_MS = 12_000
const STOP_MS = 1_000
const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })

function lineReader(receive, invalid) {
  const line = Buffer.allocUnsafe(MAX_LINE_BYTES)
  let length = 0
  return {
    push(chunk) {
      for (let start = 0; start < chunk.length;) {
        const end = chunk.indexOf(10, start)
        const limit = end === -1 ? chunk.length : end
        const size = limit - start
        if (length + size > MAX_LINE_BYTES) return invalid()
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

function createTransport({ onConnection, onLookup, onFailure }, dht) {
  const Hyperswarm = require('hyperswarm')
  dht ??= new (require('hyperdht'))()

  let topic = null
  let discovery = null
  let found = false
  const allowIncoming = rateLimit(4)

  class ProbeSwarm extends Hyperswarm {
    _handlePeer(peer, foundTopic) {
      if (!topic?.equals(foundTopic) || peer.publicKey.equals(this.keyPair.publicKey)) return
      if (!found) {
        found = true
        onLookup()
      }
      for (const connection of this.connections) {
        if (!peer.publicKey.equals(connection.remotePublicKey)) return
      }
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
      for (const connection of this.connections) {
        if (!key.equals(connection.remotePublicKey)) return true
      }
      if (payload) {
        if (!allowIncoming()) return true
      } else {
        const known = this.peers.get(key.toString('hex'))
        if (!known?.topics.some((knownTopic) => topic.equals(knownTopic))) return true
      }
      return super._handleFirewall(key, payload)
    }
  }

  const swarm = new ProbeSwarm({ dht, maxPeers: 1, maxParallel: 1, maxClientConnections: 1 })
  swarm.on('connection', onConnection)
  swarm.on('error', onFailure)
  swarm.server.on('error', onFailure)
  dht.on('error', onFailure)

  return {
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
  recoveryDelayMs = RECOVERY_DELAY_MS
} = {}) {
  let transport
  let connection = null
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
      if (output.write(JSON.stringify(row) + '\n')) return
    } catch {}
    outputFailed = true
    stop('internal_error')
  }

  function cancelRecovery() {
    recovery = null
    clearTimeout(recoveryTimer)
    recoveryTimer = null
  }

  function queueRecovery() {
    if (recovery === null || recoveryTimer !== null || refreshing) return
    if (recovery.remaining === 0 || performance.now() + recoveryDelayMs >= recovery.until) {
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
      void refreshAfterLoss(recovery)
    }, recoveryDelayMs)
  }

  async function refreshAfterLoss(loss) {
    refreshing = true
    try {
      await transport.refresh()
    } catch (error) {
      if (recovery === loss) stop(errorCategory(error, 'topic_failed'))
    } finally {
      refreshing = false
      queueRecovery()
    }
  }

  function stop(reason) {
    if (stopping) return
    stopping = true
    clearTimeout(startupTimer)
    clearTimeout(topicTimer)
    cancelRecovery()
    input.pause()
    if (connection) closePeer(connection)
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
      transport.join(joinedTopic)
    } catch (error) {
      stop(errorCategory(error, 'topic_failed'))
    } finally {
      clearTimeout(topicTimer)
      applying = false
    }
  }

  function closePeer(peer) {
    if (peer.closing) return
    peer.closing = true
    peer.socket.destroy()
  }

  function onConnection(socket) {
    if (stopping || joinedTopic === null || connection !== null) {
      socket.on('error', () => {})
      socket.destroy()
      return
    }

    const peer = { socket, open: false, closing: false, blocked: false }
    const allowFrame = rateLimit(MAX_PEER_FRAMES_PER_SECOND)
    const frames = lineReader((row) => {
      if (!allowFrame() || !record(row, 2) || row.event !== 'heartbeat' ||
          !validGeneration(row.generation)) {
        closePeer(peer)
        return false
      }
      emit({ event: 'heartbeat', generation: row.generation })
      return !stopping
    }, () => closePeer(peer))

    connection = peer
    socket.on('error', () => closePeer(peer))
    socket.on('drain', () => { peer.blocked = false })
    socket.on('end', () => closePeer(peer))
    socket.on('close', () => {
      connection = null
      if (!peer.open || stopping) return
      emit({ event: 'disconnected' })
      if (stopping || joinedTopic === null) return
      recovery = { remaining: RECOVERY_ATTEMPTS, until: performance.now() + RECOVERY_WINDOW_MS }
      queueRecovery()
    })
    void socket.opened.then((open) => {
      if (!open || stopping || peer.closing || connection !== peer) return
      peer.open = true
      cancelRecovery()
      emit({ event: 'connected' })
      socket.on('data', (bytes) => {
        if (!stopping && !peer.closing) frames.push(bytes)
      })
    })
  }

  function sendHeartbeat(generation) {
    const peer = connection
    if (!peer?.open || peer.closing) return
    if (peer.blocked) {
      closePeer(peer)
      return
    }
    peer.blocked = !peer.socket.write(JSON.stringify({ event: 'heartbeat', generation }) + '\n')
  }

  const allowCommand = rateLimit(MAX_COMMANDS_PER_SECOND)
  const commands = lineReader((row) => {
    if (allowCommand()) {
      if (record(row, 1) && row.op === 'stop') {
        stop()
        return false
      }
      if (record(row, 2) && row.op === 'topic' && typeof row.topic === 'string' &&
          row.topic.length === 64 && /^[a-f0-9]{64}$/.test(row.topic)) {
        desiredTopic = row.topic
        void applyTopic()
        return !stopping
      }
      if (record(row, 2) && row.op === 'heartbeat' && validGeneration(row.generation)) {
        sendHeartbeat(row.generation)
        return !stopping
      }
    }
    stop('invalid_command')
    return false
  }, () => stop('invalid_command'))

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

  async function start() {
    let reason = 'bootstrap_failed'
    try {
      transport = makeTransport({
        onConnection,
        onLookup() {
          if (!stopping && joinedTopic === desiredTopic) emit({ event: 'discovered' })
        },
        onFailure(error) { stop(errorCategory(error, 'internal_error')) }
      })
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

  void start()
  return { done, stop }
}

if (require.main === module) {
  for (const name of Object.keys(process.env)) {
    if (!/^(systemroot|windir)$/i.test(name)) delete process.env[name]
  }
  const { done, stop } = runHelper(process.stdin, process.stdout)
  process.on('SIGINT', () => stop())
  process.on('SIGTERM', () => stop())
  process.on('uncaughtException', () => stop('internal_error'))
  process.on('unhandledRejection', () => stop('internal_error'))
  done.then((status) => process.exit(status))
}

module.exports = { createTransport, runHelper }
