// Run after extension/build.sh: exercise the actual release Wasm, not a mock model.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { createEncoder } from '../../dist/extension/tiny.js'
import { evaluate } from '../../dist/extension/scoring/evaluate.js'
import { collectionVector } from '../../dist/extension/scoring/interpret.js'
import { prepare } from '../../dist/extension/scoring/context.js'

const bytes = readFileSync(
  process.env.NANOSIG_WASM ?? new URL('../../dist/tiny.wasm', import.meta.url),
)
const encode = createEncoder(bytes)
const samples = (prefix, n) =>
  Array.from({ length: n }, (_, i) => ({
    id: String(i),
    text: `${prefix} ${i} ${'🤔'.repeat(i % 63)}`,
  }))
const a = { id: 'a', name: 'A', samples: samples('one!!', 20) }
const b = { id: 'b', name: 'B', samples: samples('We adjourned the meeting.', 20) }
const texts = (c) => c.samples.map((s) => s.text)

test('standalone post export rejects malformed input and accepts the next post', () => {
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports
  assert.equal(typeof wasm.embed_post, 'function')
  for (const text of ['', 'a\0b', 'a\0', '\u3000', Uint8Array.of(0xc0, 0xaf), 'hello']) {
    const input = Buffer.from(text)
    const address = wasm.reserve(input.length)
    new Uint8Array(wasm.memory.buffer, address, input.length).set(input)
    assert.equal(!!wasm.embed_post(), text === 'hello')
  }
})

test('reconstruct the exact Wasm collection, including the second normalization', async () => {
  assert.equal(typeof encode.post, 'function', 'need the pre-pooling post vector')
  const { pool } = await import('../../dist/extension/scoring/post-index.js')
  const input = texts({ samples: samples('Testing…', 201) })
  for (const n of [1, 2, 17, 99, 100, 101, 201]) {
    const group = input.slice(0, n)
    assert.deepEqual(
      collectionVector((batch) => pool(batch.map(encode.post)), group),
      collectionVector(encode, group),
    )
  }
})

test('reuse posts across edits and scoring without changing any result', async () => {
  assert.ok(encode.post)
  const { buildIndex, evaluateIndexed } = await import('../../dist/extension/scoring/post-index.js')
  const calls = []
  const post = (t) => {
    calls.push(t)
    return encode.post(t)
  }
  const first = buildIndex(prepare(texts(a)), post)
  assert.equal(calls.length, 20)
  const changed = [...texts(a).slice(1), '@bob one!! 1 🤔', 'new', 'https://example.org']
  calls.length = 0
  const next = buildIndex(prepare(changed), post, first)
  assert.deepEqual(calls, ['new'])
  assert.deepEqual(next.vector, encode(prepare(changed)))
  assert.equal(next.texts.length, 20)
  const c = { id: 'c', name: 'C', samples: samples('clouds...', 101) }
  const indexes = new Map([
    [a.id, first],
    [c.id, buildIndex(prepare(texts(c)), post)],
  ])
  for (const request of [
    { kind: 'ranking', query: ['new document'], library: [a, c] },
    { kind: 'ranking', query: texts(a), sourceId: a.id, library: [c] },
    { kind: 'typicality', query: ['new document'], library: [a] },
    { kind: 'typicality', query: [texts(a)[3]], library: [a] },
    { kind: 'pair', site: null, query: texts(b), library: [a] },
    { kind: 'pair', site: null, query: [...texts(b), texts(a)[0]], library: [a] },
    { kind: 'context', query: texts(b), library: [a, c] },
  ]) {
    calls.length = 0
    const result = evaluateIndexed(request, post, indexes)
    assert.deepEqual(result, evaluate(encode, request))
    assert.equal(calls.length, new Set(calls).size)
    assert.ok(calls.every((t) => !first.texts.includes(t) && !indexes.get('c').texts.includes(t)))
    if (request.kind === 'pair') assert.equal(calls.length, 20)
  }
  // A stale snapshot with the same ID and sample count must not win.
  const request = { kind: 'ranking', query: ['example'], library: [{ ...b, id: a.id }] }
  assert.deepEqual(evaluateIndexed(request, post, indexes), evaluate(encode, request))
})
