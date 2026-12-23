import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { createEncoder } from '../dist/extension/tiny.js'

const load = path => readFileSync(new URL(path, import.meta.url))
const weights = load('../model.bin')
const profiles = process.argv.slice(2).filter(arg => !arg.startsWith('--'))
if (!profiles.length) profiles.push('3')
const names = ['Rust-original', ...profiles.map(p => p.startsWith('rust-') ? p : `Blood-${p}`)]
const modules = [load('../dist/tiny.wasm'), ...profiles.map(p => {
  const file = p.startsWith('rust-') ? p : `blood${p === '3' ? '' : '-' + p}`
  const path = new URL(`../dist/${file}.wasm`, import.meta.url)
  assert.ok(existsSync(path), `build ${path.pathname} first`)
  return readFileSync(path)
})]
const encoders = modules.map((bytes, i) => {
  assert.ok(bytes.includes(weights), 'expected the original embedded checkpoint')
  const mod = new WebAssembly.Module(bytes)
  assert.deepEqual(WebAssembly.Module.imports(mod), [])
  const wasm = new WebAssembly.Instance(mod).exports
  assert.equal(wasm.width(), 256)
  const exports = ['embed', 'memory', 'reserve', 'width']
  if (typeof wasm.embed_post === 'function') exports.push('embed_post')
  assert.deepEqual(Object.keys(wasm).sort(), exports.sort())
  for (const input of ['', 'a\0', '\0b', ' \t', '\u0085', 'a\0\u3000', 'a\0'.repeat(100) + 'b',
                       Uint8Array.of(0xc0, 0xaf)]) {
    const data = Buffer.from(input)
    const addr = wasm.reserve(data.length)
    new Uint8Array(wasm.memory.buffer, addr, data.length).set(data)
    assert.equal(wasm.embed(), 0, `invalid input accepted by ${names[i]}`)
  }
  const one = wasm.reserve(1)
  new Uint8Array(wasm.memory.buffer)[one] = 65
  assert.ok(wasm.embed(), 'must recover after rejected inputs')
  console.log(`${names[i]}: ${bytes.length} bytes, ${gzipSync(bytes, { level: 9 }).length} gzip, ${wasm.memory.buffer.byteLength} bytes linear memory after warmup`)
  return createEncoder(bytes)
})

const sample = "I can't believe it... “Really?!” Hmm — it's raining AGAIN! 1234. 今日は☔\n"
const line = "Quick, is this working? They're probably walking home now. "
const text = n => line.repeat(Math.ceil(n / line.length)).slice(0, n)
const varied = load('../src/encoder.rs').toString().slice(0, 4096)
const workloads = [
  ['short', [sample]],
  ['512 B', [text(512)]],
  ['4096 B', [text(4096)]],
  ['4096 B source', [varied]],
  ['20 posts', Array.from({length: 20}, (_, i) => sample + text(10 + i * 20))],
]
const cases = [
  ...workloads.map(([, posts]) => posts),
  ['x'], ['!'], ["'"], ['🤷'], ['...!?..'], ['\vhi'], ['1234😀é 你好吗？'],
  ['tHis IS a Test!!!\na\tb\rc;[YES] (no) / “1” -- …'], ['we', 'we', 'they'],
  ['q'.repeat(65) + ' q3_foo4 ' + 'a'.repeat(64)],
  ['words running quickly tested missions judgment happiness ability marvelous creative hopeful careless readable visible normal glass'],
  [Array.from(load('../src/lexicon.rs').toString().matchAll(/b"([^"]+)"/g), m => m[1]).join(' ')],
  Array.from({length: 100}, (_, i) => `Hi ${i}!`),
  ['big '.repeat(20000)], ['x'],
  [Array.from({length: 4500}, (_, i) => String.fromCharCode(97 + (i % 26),
    97 + (Math.floor(i / 26) % 26), 97 + Math.floor(i / 676))).join(' ')],
]
let seed = 59
const alphabet = Array.from("abcABCXYzyZ0 1!....?,'\n😀é“—”漢")
for (const n of [2, 3, 4, 5, 63, 64, 65, 158, 159, 160, 161, 319, 320, 321, 2047, 2048, 2049, 2559, 2560, 2561, 8000]) {
  cases.push([text(n)], [Array.from({ length: n }, () => {
    seed = Math.imul(seed, 1664525) + 1013904223 >>> 0
    return alphabet[seed % alphabet.length]
  }).join('')])
}
if (process.argv.includes('--stress')) {
  // Exercise all chunk counts, asymmetric attention scores and changing
  // live regions in reused scratch memory, including repeated short inputs.
  for (let i = 0; i < 256; i++) {
    const n = (i % 16) * 160 + 1 + ((i * 73) % 160)
    const mixed = Array.from({length: n}, () => {
      seed = Math.imul(seed, 1664525) + 1013904223 >>> 0
      return String.fromCharCode(32 + (seed % 95))
    }).join('')
    cases.push([mixed], [mixed, 'x', sample, 'a'.repeat(n)], ['x'])
  }
}
const worst = encoders.map(() => 0)
const delta = encoders.map(() => 0)
const stable = encoders.map(encode => encode(['x']))
for (const [index, posts] of cases.entries()) {
  const a = encoders[0](posts)
  let reference
  for (let k = 1; k < encoders.length; k++) {
    const b = encoders[k](posts)
    reference ??= b
    if (posts.length === 1 && posts[0] === 'x') assert.deepEqual(b, stable[k])
    const error = Math.max(...a.map((x, i) => Math.abs(x - b[i])))
    assert.ok(error < 1e-5, `${names[k]} case ${index}: max component error ${error}`)
    worst[k] = Math.max(worst[k], error)
    delta[k] = Math.max(delta[k], ...reference.map((x, i) => Math.abs(x - b[i])))
    assert.ok(delta[k] < 1e-5, `${names[k]} case ${index}: differs from ${names[1]} by ${delta[k]}`)
  }
}
console.log(`${cases.length} collections; max component errors`, worst.slice(1))
if (names.length > 2) console.log(`Max delta vs ${names[1]}`, delta.slice(2))

if (process.argv.includes('--bench')) {
  console.log(process.version, process.versions.v8)
  // Measure a new instance with the engine's compiled code already available.
  // The first call decodes weights and constructs the conv1 lookup table.
  const compiled = modules.map(bytes => new WebAssembly.Module(bytes))
  const startup = modules.map(() => [])
  for (let r = 0; r < 26; r++) {
    for (let j = 0; j < compiled.length; j++) {
      const i = (j + r) % compiled.length
      const start = performance.now()
      const wasm = new WebAssembly.Instance(compiled[i]).exports
      const address = wasm.reserve(1)
      new Uint8Array(wasm.memory.buffer)[address] = 65
      const result = wasm.embed()
      const elapsed = performance.now() - start
      assert.ok(result)
      if (r >= 5) startup[i].push(elapsed)
    }
  }
  console.log('Instance + first embed:', startup.map((t, i) =>
    `${names[i]} ${t.sort((a, b) => a - b)[10].toFixed(4)} ms`).join(', '))
  for (const [label, posts] of workloads) {
    const times = encoders.map(() => [])
    const measure = (i, count) => {
      const start = performance.now()
      for (let j = 0; j < count; j++) encoders[i](posts)
      return (performance.now() - start) / count
    }
    const count = Math.max(3, Math.ceil(18 / Math.min(...encoders.map((_, i) => measure(i, 10)))))
    for (let r = 0; r < 23; r++) {
      for (let j = 0; j < encoders.length; j++) {
        const i = (j + r) % encoders.length
        const ms = measure(i, count)
        if (r >= 2) times[i].push(ms)
      }
    }
    const medians = times.map(t => t.sort((a, b) => a - b)[10])
    console.log(`${label}:`, medians.map((ms, i) => `${names[i]} ${ms.toFixed(4)} ms`).join(', '))
    if (process.argv.includes('--spread')) {
      console.log('  p25–p75:', times.map(t => `${t[5].toFixed(4)}–${t[15].toFixed(4)}`).join(', '))
    }
  }
}
