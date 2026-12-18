import test from 'node:test'
import assert from 'node:assert/strict'
import { trigrams as matcher } from '../trigrams.js'
import { libraryContext } from '../scoring/context.js'
const samples = (name: string, n: number) => Array.from({ length: n }, (_, i) => name + ' ' + i)
const corpus = (name: string, n = 14) => ({
  name,
  samples: samples(name, n).map((text) => ({ text })),
})

test('stable draws and scores when storage order changes', () => {
  const a = corpus('what?!'),
    b = corpus('The meeting is scheduled on')
  const q = samples('where?!', 20)
  const result = libraryContext(matcher, q, [a, b])
  a.samples.reverse()
  const reordered = libraryContext(matcher, q.reverse(), [b, a])
  assert.deepEqual(result.rows, reordered.rows.reverse())
  assert.equal(result.draws, 20)
  assert.equal(
    result.rows.reduce((s, r) => s + r.first, result.ties),
    20,
  )
})
test('no padded samples, fixed comparisons count once, all ties stay ties', () => {
  const query = samples('abc', 10)
  const a = corpus('hello', 10),
    b = corpus('bye', 10)
  const fake = (rows: readonly string[]) => {
    assert.equal(rows.length, 10)
    return Float32Array.of(1)
  }
  const r = libraryContext(fake, query, [a, b])
  assert.equal(r.draws, 1)
  assert.equal(r.ties, 1)
  assert.deepEqual(
    r.rows.map((v) => v.first),
    [0, 0],
  )
  assert.throws(() => libraryContext(fake, query, [a]), /Select/)
  assert.throws(() => libraryContext(fake, query, [a, corpus('few', 9)]), /few has only 9/)
})
test('whitespace duplicates removed from all collections without changing input', () => {
  const a = corpus('a', 11),
    b = corpus('b', 11)
  a.samples.push({ text: 'b   0' }, { text: 'a   0' })
  const q = samples('query', 10).concat([' a 0 '])
  const r = libraryContext(matcher, q, [a, b])
  assert.equal(r.shared, 2)
  assert.deepEqual(r.sizes, [10, 10, 10])
  assert.equal(a.samples.length, 13)
  assert.throws(() => libraryContext(matcher, q.concat(['b 1']), [a, b]), /only 9/)
})
