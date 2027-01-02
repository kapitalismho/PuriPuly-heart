'use strict'

const { join } = require('node:path')

const [folder, network, count] = process.argv.slice(2)
const DHT = require(join(folder, 'node_helper/node_modules/hyperdht'))

async function main() {
  const host = `${network}.1`
  const first = DHT.bootstrapper(49737, host, { host })
  await first.fullyBootstrapped()
  const bootstrap = [{ host, port: 49737 }]
  for (let number = 2; number <= Number(count); number++) {
    const node = new DHT({
      bootstrap, host: `${network}.${number}`, ephemeral: false, firewalled: false
    })
    await node.fullyBootstrapped()
  }
  process.stdout.write('ready\n')
  process.stdin.on('end', () => process.exit(0)).resume()
}

main()
