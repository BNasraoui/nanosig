import test from 'node:test'
import assert from 'node:assert/strict'
import { profileFor } from '../adapters/index.js'
import { parseLibrary, unique } from '../library.js'

test('distinguish a new library from damaged saved data', () => {
  assert.deepEqual(parseLibrary(undefined), [])
  const corpus = { id: 'c', name: 'one', samples: [{ id: 'x', text: 'saved' }] }
  assert.deepEqual(parseLibrary([corpus]), [corpus])
  assert.throws(() => parseLibrary([{ ...corpus, samples: [{ id: 'x', text: 99 }] }]), /library/)
  assert.throws(() => parseLibrary(null), /library/)
})

test('detect only supported profile routes', () => {
  for (const url of ['https://x.com/A_1', 'https://www.twitter.com/A_1/with_replies?x=1'])
    assert.equal(profileFor({ id: 1, url })?.name, '@A_1')
  for (const url of [
    'https://x.com/home',
    'https://x.com/user/status/4',
    'https://x.com.evil.invalid/user',
    'https://linkedin.com/user',
    'http://x.com/user',
  ])
    assert.equal(profileFor({ id: 1, url }), undefined)
  assert.equal(profileFor({ url: 'https://x.com/A_1' }), undefined)
  assert.equal(profileFor({}), undefined)
})

test('deduplicate by namespaced ID or exact text within one corpus', () => {
  const existing = [{ source: 'x/1', text: 'a' }]
  const next = [
    { source: 'x/1', text: 'b' },
    { text: 'a' },
    { source: 'other/1', text: 'c' },
    { text: 'c' },
    { text: '  ' },
  ]
  assert.deepEqual(unique(next, existing), [next[2]])
})
