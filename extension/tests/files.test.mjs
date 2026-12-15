import { parseFile } from '../files.mjs'
import { profileFor } from '../adapters/index.mjs'
import assert from 'node:assert/strict'
import test from 'node:test'

test('only supported profile histories are detected', () => {
  for (const [url, name] of [
    ['https://old.reddit.com/user/alice/comments/', 'Reddit / u/alice'],
    ['https://news.ycombinator.com/threads?id=example', 'HN / example'],
    ['https://www.linkedin.com/in/a-b/recent-activity/all/', 'LinkedIn / a-b'],
  ])
    assert.equal(profileFor({ url }).name, name)
  for (const url of [
    'https://www.reddit.com/user/alice',
    'https://news.ycombinator.com/item?id=22',
    'https://www.linkedin.com/in/a-b/',
    'https://linkedin.com.example/in/a/recent-activity/all/',
  ])
    assert.equal(profileFor({ url }), undefined)
})
test('import treats sender IDs separately, ignores bot and forward fields', () => {
  const chat = {
    messages: [
      { type: 'Default', content: 'one', author: { id: 1, name: 'x' } },
      { type: 'Reply', content: 'two', author: { id: 2, name: 'x' } },
      { type: 'Default', content: 'bot', author: { id: 3, name: 'y', isBot: true } },
      { type: 'message', from_id: 'a', from: 'y', text: ['hi ', { text: 'there' }] },
      { type: 'message', from_id: 'a', from: 'y', text: 'no', forwarded_from: 'z' },
    ],
  }
  const groups = parseFile('chat.json', JSON.stringify(chat))
  assert.deepEqual(
    groups.map((g) => g.posts),
    [[{ text: 'one' }], [{ text: 'two' }], [{ text: 'hi there' }]],
  )
  assert.notEqual(groups[0].name, groups[1].name)
  assert.deepEqual(parseFile('test.txt', ' hi \r\n\nthere')[0].posts, [
    { text: 'hi' },
    { text: 'there' },
  ])
  assert.deepEqual(parseFile('example.json', '{"name":"Corpus","samples":["test"]}'), [
    { name: 'Corpus', posts: [{ text: 'test' }] },
  ])
  assert.throws(() => parseFile('bad.json', '{'))
})
