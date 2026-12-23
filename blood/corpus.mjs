// Stream individual embeddings from a preloaded corpus. Stdout is timings only.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createEncoder } from '../dist/extension/tiny.js'

const rows = JSON.parse(readFileSync(process.argv[2], 'utf8'))
// bigref_pool.json: [2023 comments, later comments, thread counts...].
// Also accept a plain JSON array of strings.
const posts = typeof rows[0] === 'string' ? rows : rows.flatMap(row => row[0])
assert.ok(posts.length && posts.every(t => typeof t === 'string' && t.trim() && !t.includes('\0')))
console.error(process.version, process.versions.v8, posts.length, 'posts,', new Set(posts).size, 'distinct')
const engines = ['blood', 'rust-indexed-3'].map(name => {
  const bytes = readFileSync(new URL(`../dist/${name}.wasm`, import.meta.url))
  return { encode: createEncoder(bytes), vectors: [], total: 0 }
})
const [blood, rust] = engines
for (const { encode } of engines) {
  for (let i = 0; i < 2000; i++) assert.equal(encode([posts[i % posts.length]]).length, 256)
}

// Alternate which engine goes first. A block is a timing interval, not a
// collection: every call returns a separate vector. Keep only the current block.
const block = 100
const results = ['posts,bytes,blood_ms,rust_ms']
let worst = 0
let bytes = 0
for (let start = 0; start < posts.length; start += block) {
  const end = Math.min(start + block, posts.length)
  for (let j = 0; j < 2; j++) {
    const engine = engines[(start / block + j) % 2]
    const { encode, vectors } = engine
    const t = performance.now()
    for (let i = start; i < end; i++) vectors[i - start] = encode([posts[i]])
    engine.total += performance.now() - t
  }
  for (let i = start; i < end; i++) {
    bytes += Buffer.byteLength(posts[i])
    const a = blood.vectors[i - start]
    const b = rust.vectors[i - start]
    for (let k = 0; k < 256; k++) worst = Math.max(worst, Math.abs(a[k] - b[k]))
    assert.ok(worst < 1e-5, `post ${i}: max component error ${worst}`)
  }
  results.push([end, bytes, blood.total.toFixed(4), rust.total.toFixed(4)].join(','))
}
console.error('Maximum component difference:', worst)
console.error('Total posts, bytes, Blood ms, Rust ms:', results.at(-1))
console.log(results.join('\n'))
