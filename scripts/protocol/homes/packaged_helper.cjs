'use strict'

const { spawn } = require('node:child_process')
const [program, ...words] = require('./home.json')

const home = spawn(program, [...words, ...process.argv.slice(2)], { stdio: 'inherit' })
home.on('error', () => process.exit(1))
home.on('exit', (status) => process.exit(status ?? 1))
