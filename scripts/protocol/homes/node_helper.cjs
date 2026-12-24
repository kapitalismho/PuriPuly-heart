'use strict'

const { join } = require('node:path')

const [folder, first] = process.argv.slice(2)
const DHT = require(join(folder, 'p2p/node_modules/hyperdht'))
const { createTransport, runHelper } = require(join(folder, 'p2p/helper.cjs'))
const [host, port] = first.split(':')
const bootstrap = [{ host, port: Number(port) }]
const helper = runHelper(process.stdin, process.stdout,
  (hooks) => createTransport(hooks, new DHT({ bootstrap })), { application: true })
helper.done.then((status) => process.exit(status))
