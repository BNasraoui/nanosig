import assert from 'node:assert/strict'
import test from 'node:test'
import { platform, prepare, distinct, lookup, pairScore, overlapPercent } from '../interpret.mjs'
import { trigrams } from '../trigrams.mjs'
import { cosine } from '../tiny.mjs'
import { backgrounds } from '../backgrounds.mjs'

const collection = (...sites) => ({ samples: sites.map((s) => ({ source: s && s + '/1' })) })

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

test('comparison counts ties and requires a large enough reference set', () => {
  const size = 10
  const values = Array(400).fill(1)
  backgrounds.fixture = { [size]: values }
  try {
    values.fill(2, 396)
    assert.equal(lookup('fixture', size, 2).rare, false)
    values[396] = 1
    assert.equal(lookup('fixture', size, 2).rare, true)
    values.pop()
    assert.equal(lookup('fixture', size, 2), null)
    assert.equal(overlapPercent(14, 300), '4.7%')
  } finally {
    delete backgrounds.fixture
  }
})

test('uncalibrated comparisons are symmetric, stable and never show a percentile', () => {
  const posts = (word) => Array.from({ length: 14 }, (_, i) => word + ' ' + i)
  const a = posts('morning'),
    b = posts('night')
  const first = pairScore(trigrams, a, b, null)
  assert.equal(first.baseline, undefined)
  assert.deepEqual(first, pairScore(trigrams, b, a, null))
  assert.ok(Math.abs(cosine(trigrams(a), trigrams(a)) - 1) < 1e-6)
})
