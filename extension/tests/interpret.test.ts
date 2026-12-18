import assert from 'node:assert/strict'
import { required } from '../errors.js'
import test from 'node:test'
import {
  platform,
  distinct,
  lookup,
  pairScore,
  collectionVector,
  repetitive,
} from '../scoring/interpret.js'
import { prepare } from '../scoring/context.js'
import { trigrams } from '../trigrams.js'
import { cosine } from '../tiny.js'
import { backgrounds } from '../backgrounds.js'

test('reject incompatible embedding dimensions instead of ranking a NaN', () => {
  assert.throws(() => cosine(new Float32Array(2), new Float32Array(1)), /dimension/)
})

const collection = (...sites: (string | null)[]) => ({
  samples: sites.map((s) => (s ? { source: s + '/1' } : {})),
})

test('platform requires consistent sample provenance', () => {
  for (const id of ['x', 'reddit']) assert.equal(platform(collection(id), collection(id, id)), id)
  for (const other of [collection('x', 'hn'), collection(null), collection('reddit'), collection()])
    assert.equal(platform(collection('x'), other), null)
})

test('strip mentions and links before excluding shared posts', () => {
  const a = prepare(['hello  world', 'hello world', 'alpha', 'https://example.org'])
  const b = prepare(['@someone hello world', 'beta'])
  assert.deepEqual(distinct(a, b), [['alpha'], ['beta']])
})

test('calibration is symmetric, conservative between sizes and strict on ties', () => {
  const table = backgrounds.tables.reddit
  const cutoff = Math.max(
    ...['15-48', '20-48', '15-50', '20-50'].map((k) => required(table?.[k]?.[0])),
  )
  assert.equal(lookup('reddit', 17, 49, cutoff)?.rare, false)
  assert.equal(lookup('reddit', 49, 17, cutoff + 1)?.rare, true)
  assert.equal(lookup('reddit', 17, 101, cutoff), null)
  assert.equal(lookup(null, 50, 50, cutoff), null)
  assert.equal(lookup('x', 10, 10, 992000)?.rare, false)
  for (const cells of Object.values(backgrounds.tables)) {
    assert.equal(Object.keys(cells).length, 78)
    for (const values of Object.values(cells)) {
      assert.equal(values.length, backgrounds.tails.length)
      assert.deepEqual(
        values,
        [...values].sort((a, b) => b - a),
      )
    }
  }
})

test('unequal collections use every post exactly once when calibrated', () => {
  const calls: number[] = []
  const record = (posts: readonly string[]) => {
    calls.push(posts.length)
    return Float32Array.of(1)
  }
  const a = Array.from({ length: 48 }, (_, i) => 'first ' + i)
  const b = Array.from({ length: 93 }, (_, i) => 'second ' + i)
  const result = pairScore(record, a, b, 'reddit')
  assert.deepEqual(calls, [48, 93])
  assert.deepEqual(result.sizes, calls)
  assert.deepEqual(result, pairScore(record, b, a, 'reddit'))
})

test('large collections contribute all posts without exceeding the WASM limit', () => {
  const posts = Array.from({ length: 201 }, (_, i) => 'word ' + i)
  const seen: string[] = []
  const vector = collectionVector((batch) => {
    assert.ok(batch.length <= 100)
    seen.push(...batch)
    return Float32Array.of(0, 1)
  }, posts)
  assert.deepEqual(seen, posts)
  assert.deepEqual([...vector], [0, 1])
})

test('unrepresented writing systems fall back to regrouping on X', () => {
  const a = Array.from({ length: 14 }, (_, i) => 'привет ' + i)
  const b = Array.from({ length: 24 }, (_, i) => 'мир ' + i)
  const result = pairScore(() => Float32Array.of(1), a, b, 'x')
  assert.deepEqual(result, { sizes: [14, 24], separate: false })
  assert.deepEqual(
    result,
    pairScore(() => Float32Array.of(1), b, a, 'x'),
  )
})

test('clean references without modifying stored samples', () => {
  const posts = ['hello <@!42> <#201> <:wave:45> r/books u/reader', 'hello @bob']
  assert.deepEqual(prepare(posts), ['hello'])
  assert.equal(posts[1], 'hello @bob')
})

test('uncalibrated comparisons are symmetric, stable and never show a percentile', () => {
  const posts = (word: string) => Array.from({ length: 14 }, (_, i) => word + ' ' + i)
  const a = posts('morning'),
    b = posts('night')
  const first = pairScore(trigrams, a, b, null)
  assert.equal(first.baseline, undefined)
  assert.deepEqual(first, pairScore(trigrams, b, a, null))
  assert.ok(Math.abs(cosine(trigrams(a), trigrams(a)) - 1) < 1e-6)
})

test('templates and changing numbers do not earn a rare label on X', () => {
  const posts = (label: string) =>
    Array.from({ length: 20 }, (_, i) => label + ' price update for product ' + i)
  assert.equal(repetitive(posts('one')), true)
  assert.equal(
    pairScore(() => Float32Array.of(1), posts('one'), posts('two'), 'x').repetitive,
    true,
  )
  assert.equal(lookup('x', 10, 10, 1000000)?.rare, false)
})
