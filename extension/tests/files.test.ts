import { parseFile } from '../files.js'
import { profileFor } from '../adapters/index.js'
import assert from 'node:assert/strict'
import test from 'node:test'

test('bound imports before deduplication and sender review', () => {
  assert.equal(parseFile('posts.txt', 'ok\n'.repeat(2000))[0]?.posts.length, 2000)
  assert.throws(() => parseFile('posts.txt', 'ok\n'.repeat(2001)), /2,000/)
  assert.throws(() => parseFile('posts.json', JSON.stringify(Array(2001).fill('ok'))), /2,000/)
  const messages = Array.from({ length: 251 }, (_, i) => ({
    type: 'message',
    from_id: String(i),
    from: 'River',
    text: 'hi',
  }))
  assert.throws(() => parseFile('chat.json', JSON.stringify({ messages })), /250 senders/)
  assert.throws(
    () => parseFile('many.json', JSON.stringify({ messages: Array(10001).fill(null) })),
    /10,000/,
  )
})

test('reject oversized or invalid samples without silently truncating text', () => {
  const full = '雪'.repeat(32768)
  assert.equal(parseFile('story.txt', full)[0]?.posts[0]?.text, full)
  const messages = [{ type: 'message', from_id: 'u', text: [full, { text: '!' }] }]
  assert.throws(() => parseFile('chat.json', JSON.stringify({ messages })), /32,768/)
  assert.throws(() => parseFile('story.txt', 'before\0after'), /null character/)
  assert.throws(() => parseFile('big.txt', ' '.repeat(8000001)), /8 MB/)
})

test('bound JSON structure before decoding and ignore punctuation inside text', () => {
  const text = '["\\]'.repeat(200)
  assert.equal(parseFile('ok.json', JSON.stringify([text]))[0]?.posts[0]?.text, text)
  assert.throws(() => parseFile('nested.json', '['.repeat(65) + ']'.repeat(65)), /complex/)
})

test('only supported profile histories are detected', () => {
  for (const [url, name] of [
    ['https://old.reddit.com/user/alice/comments/', 'Reddit / u/alice'],
    ['https://news.ycombinator.com/threads?id=example', 'HN / example'],
    ['https://www.linkedin.com/in/a-b/recent-activity/all/', 'LinkedIn / a-b'],
  ] satisfies [string, string][])
    assert.equal(profileFor({ id: 1, url })?.name, name)
  for (const url of [
    'https://www.reddit.com/user/alice',
    'https://news.ycombinator.com/item?id=22',
    'https://www.linkedin.com/in/a-b/',
    'https://linkedin.com.example/in/a/recent-activity/all/',
  ])
    assert.equal(profileFor({ id: 1, url }), undefined)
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
  assert.notEqual(groups[0]?.name, groups[1]?.name)
  assert.deepEqual(parseFile('test.txt', ' hi \r\n\nthere')[0]?.posts, [
    { text: 'hi' },
    { text: 'there' },
  ])
  assert.deepEqual(parseFile('example.json', '{"name":"Corpus","samples":["test"]}'), [
    { name: 'Corpus', posts: [{ text: 'test' }] },
  ])
  assert.throws(() => parseFile('bad.json', '{'))
})
