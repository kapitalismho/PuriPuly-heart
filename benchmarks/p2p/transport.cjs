const assert = require('node:assert/strict')
const { randomBytes } = require('node:crypto')
const { once } = require('node:events')
const { createRequire } = require('node:module')
const { resolve } = require('node:path')
const { createInterface } = require('node:readline')

const [, , prefix, flag] = process.argv
assert(prefix && (flag === undefined || flag === '--source-relay') && process.argv.length <= 4,
  'Usage: node benchmarks/p2p/transport.cjs <temporary npm prefix> [--source-relay]')
const packages = createRequire(resolve(prefix, 'package.json'))
const swarmPackages = createRequire(packages.resolve('hyperswarm'))
const dhtPackages = createRequire(swarmPackages.resolve('hyperdht'))
const rpcPackages = createRequire(dhtPackages.resolve('dht-rpc'))
assert.equal(packages('hyperswarm/package.json').version, '4.17.2')
assert.equal(swarmPackages('hyperdht/package.json').version, '6.36.0')
assert.equal(dhtPackages('dht-rpc/package.json').version, '6.28.0')
assert.equal(rpcPackages('udx-native/package.json').version, '1.22.2')

const Hyperswarm = packages('hyperswarm')
const DHT = swarmPackages('hyperdht')
const UDX = rpcPackages('udx-native')
const loopback = '127.0.0.1'
const ownedPorts = new Set()
let isolationFailure

function rejectAddress(operation, host, port) {
  isolationFailure ??= new Error(`Isolation blocked ${operation}: ${host}:${port}`)
  throw isolationFailure
}

function makeUdx() {
  const udx = new UDX()
  const createSocket = udx.createSocket.bind(udx)
  const createStream = udx.createStream.bind(udx)
  udx.lookup = (host) => rejectAddress('DNS lookup', host, 0)
  udx.createSocket = (...args) => {
    const socket = createSocket(...args)
    const bind = socket.bind.bind(socket)
    socket.bind = (port, host) => {
      if (host !== loopback) rejectAddress('bind', host, port)
      const result = bind(port, host)
      const boundPort = socket.address().port
      ownedPorts.add(boundPort)
      socket.once('close', () => ownedPorts.delete(boundPort))
      return result
    }
    guardDestination(socket, 'send', 1)
    guardDestination(socket, 'trySend', 1)
    return socket
  }
  udx.createStream = (...args) => {
    const stream = createStream(...args)
    guardDestination(stream, 'connect', 2)
    guardDestination(stream, 'changeRemote', 2)
    return stream
  }
  return udx
}

function guardDestination(endpoint, operation, portIndex) {
  const send = endpoint[operation].bind(endpoint)
  endpoint[operation] = (...args) => {
    const port = args[portIndex]
    const host = args[portIndex + 1]
    if (host !== loopback || !ownedPorts.has(port)) rejectAddress(operation, host, port)
    return send(...args)
  }
}

async function within(stage, result) {
  let timer
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Timed out: ${stage}`)), 10000)
  })
  try {
    return await Promise.race([result, deadline])
  } finally {
    clearTimeout(timer)
  }
}

async function transfer(stage, sender, receiver, payload) {
  const chunks = []
  let length = 0
  let onData, onClose, onError
  const delivery = new Promise((resolve, reject) => {
    onData = (chunk) => {
      chunks.push(chunk)
      length += chunk.length
      if (length >= payload.length) resolve()
    }
    onClose = () => reject(new Error(`Stream closed: ${stage}`))
    onError = reject
    receiver.on('data', onData).once('close', onClose).once('error', onError)
    sender.once('close', onClose).once('error', onError)
    sender.write(payload)
  })
  try {
    await within(stage, delivery)
    const received = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, length)
    assert.deepEqual(received, payload, stage)
    return received
  } finally {
    receiver.off('data', onData).off('close', onClose).off('error', onError)
    sender.off('close', onClose).off('error', onError)
  }
}

async function transferNonce(stage, sender, receiver) {
  const nonce = randomBytes(32)
  await transfer(stage, sender, receiver, nonce)
  console.log(`${stage}: receiver matched ${nonce.length} nonce bytes`)
}

async function relaySource(sender, receiver) {
  const input = createInterface({ input: process.stdin, crlfDelay: Infinity })
  let failure
  const onError = (error) => {
    failure ??= error
    input.close()
  }
  const onClose = () => onError(new Error('Source relay socket closed before stdin EOF'))
  sender.once('error', onError).once('close', onClose)
  receiver.once('error', onError).once('close', onClose)
  try {
    process.stdout.write('READY\n')
    for await (const line of input) {
      const message = JSON.parse(line)
      assert(message && Object.hasOwn(message, 'id') && typeof message.text === 'string',
        'Expected a JSON object with id and text')
      const received = await transfer('source relay delivery', sender, receiver, Buffer.from(`${line}\n`))
      if (!process.stdout.write(received)) {
        await within('source relay stdout drain', once(process.stdout, 'drain'))
      }
    }
    if (failure) throw failure
  } finally {
    input.close()
    sender.off('close', onClose)
    receiver.off('close', onClose)
  }
}

async function probe(mode, bootstrap) {
  const config = { bootstrap, host: loopback, port: [0, 0], ephemeral: true, firewalled: false }
  const host = new Hyperswarm({ dht: new DHT({ ...config, udx: makeUdx() }) })
  const guest = new Hyperswarm({ dht: new DHT({ ...config, udx: makeUdx() }) })
  const topic = randomBytes(32)
  try {
    await within(`${mode} DHT bootstrap`, Promise.all([host.dht.fullyBootstrapped(), guest.dht.fullyBootstrapped()]))
    if (mode === 'topic') {
      const discovery = host.join(topic, { server: true, client: false })
      assert.equal(await within('topic announcement', discovery.flushed()), true)
    } else {
      await within('keyed host listen', host.listen())
    }

    const connected = Promise.all([once(host, 'connection'), once(guest, 'connection')])
    if (mode === 'topic') guest.join(topic, { server: false, client: true })
    else guest.joinPeer(host.keyPair.publicKey)

    const [[accepted], [outbound]] = await within(`${mode} authenticated connection`, connected)
    assert.deepEqual(accepted.remotePublicKey, guest.keyPair.publicKey)
    assert.deepEqual(outbound.remotePublicKey, host.keyPair.publicKey)
    assert.equal(accepted.rawStream.remoteHost, loopback)
    assert.equal(outbound.rawStream.remoteHost, loopback)
    if (mode !== 'source-relay') {
      console.log(`${mode}: both authenticated remote keys matched on loopback`)
      await transferNonce(`${mode} initial delivery`, outbound, accepted)
    }

    if (mode === 'topic') {
      await within('leave topic on both peers', Promise.all([host.leave(topic), guest.leave(topic)]))
      assert.equal(host.status(topic), null)
      assert.equal(guest.status(topic), null)
      assert.deepEqual([...host.connections], [accepted])
      assert.deepEqual([...guest.connections], [outbound])
      await transferNonce('topic delivery on the same stream after leave', outbound, accepted)
    } else {
      guest.leavePeer(host.keyPair.publicKey)
      if (mode === 'source-relay') await relaySource(outbound, accepted)
    }

    const closed = Promise.all([once(accepted, 'close'), once(outbound, 'close')])
    accepted.end()
    outbound.end()
    await within(`${mode} stream shutdown`, closed)
  } finally {
    await within(`${mode} cleanup`, Promise.all([host.destroy(), guest.destroy()]))
  }
}

async function main() {
  const udx = makeUdx()
  const reservation = udx.createSocket()
  reservation.bind(0, loopback)
  const { port } = reservation.address()
  await reservation.close()
  const seed = DHT.bootstrapper(port, loopback, { host: loopback, udx })
  try {
    await within('private seed bootstrap', seed.fullyBootstrapped())
    assert.equal(seed.ephemeral, false)
    const bootstrap = [{ host: loopback, port: seed.address().port }]
    for (const mode of flag === '--source-relay' ? ['source-relay'] : ['keyed', 'topic']) {
      try {
        await probe(mode, bootstrap)
      } catch (error) {
        console.error(`${mode}:`, error)
        process.exitCode = 1
      }
      if (isolationFailure) throw isolationFailure
    }
  } finally {
    await within('private seed cleanup', seed.destroy())
  }
  if (isolationFailure) throw isolationFailure
  assert.equal(ownedPorts.size, 0, 'All owned UDP ports must close')
}

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})
