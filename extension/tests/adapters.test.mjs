import test from 'node:test'
import assert from 'node:assert/strict'
import { profileFor } from '../adapters/index.mjs'
import { unique } from '../library.mjs'

test('detect only supported profile routes', () => {
  for (const url of ['https://x.com/A_1', 'https://www.twitter.com/A_1/with_replies?x=1'])
    assert.equal(profileFor({ url }).name, '@A_1')
  for (const url of [
    'https://x.com/home',
    'https://x.com/user/status/4',
    'https://x.com.evil.invalid/user',
    'https://linkedin.com/user',
    'http://x.com/user',
  ])
    assert.equal(profileFor({ url }), undefined)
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
