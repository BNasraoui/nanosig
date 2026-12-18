import type { Sample, Corpus } from './types.js'
import {
  checkSample,
  maxReview,
  maxSample,
  maxText,
  reviewError,
  sampleError,
  textError,
} from './limits.js'

export const maxFileBytes = 8_000_000
export interface ImportGroup {
  name: string
  posts: Sample[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function isList(value: unknown): value is unknown[] {
  return Array.isArray(value)
}

function record(value: unknown) {
  return isRecord(value) ? value : undefined
}

function identifier(value: unknown): value is string | number {
  return (typeof value === 'string' && value.length > 0) || typeof value === 'number'
}

// Limit container depth and fan-out before JSON.parse allocates the object graph.
// Leave syntax validation to JSON.parse, including escaped quotes in strings.
function checkStructure(raw: string) {
  let quoted = false,
    depth = 0,
    entries = 0
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i]
    if (quoted && c === '\\') i++
    else if (c === '"') quoted = !quoted
    else if (!quoted) {
      if (c === '[' || c === '{') {
        depth++
        entries++
      } else if (c === ']' || c === '}') depth--
      else if (c === ',') entries++
      if (depth > 64 || entries > 200_000)
        throw Error('JSON is too complex. Split the export into smaller files.')
    }
  }
}

// File parsing stays in the extension. Sender IDs only group lines during review.
export function parseFile(name: string, raw: string) {
  if (raw.length > maxFileBytes) throw Error('Choose a file up to 8 MB.')
  const title =
    name
      .replace(/\.[^.]+$/, '')
      .trim()
      .slice(0, 80) || 'Imported'
  const groups = new Map<string, ImportGroup>()
  let length = 0
  function add(key: string, label: string, text: unknown) {
    if (typeof text !== 'string') return
    checkSample(text)
    const trimmed = text.trim()
    if (!trimmed) return
    length += trimmed.length
    if (length > maxText) throw Error(textError)
    let group = groups.get(key)
    if (!group) {
      if (groups.size >= 250) throw Error('Choose a chat with up to 250 senders.')
      group = { name: label.slice(0, 80), posts: [] }
      groups.set(key, group)
    }
    const { posts } = group
    if (posts.length >= maxReview) throw Error(reviewError)
    posts.push({ text: trimmed })
  }
  if (/\.txt$/i.test(name)) {
    for (const [line] of raw.matchAll(/[^\r\n]+/g)) add('', title, line)
  } else {
    checkStructure(raw)
    let doc: unknown
    try {
      doc = JSON.parse(raw.replace(/^\uFEFF/, ''))
    } catch {
      throw Error('Invalid JSON. Use an array of strings or a single chat export.')
    }
    const data = record(doc)
    const samples = isList(doc) ? doc : data?.samples
    if (isList(samples)) {
      if (samples.length > maxReview) throw Error(reviewError)
      const label = typeof data?.name === 'string' && data.name.trim() ? data.name.trim() : title
      for (const s of samples) {
        const value = typeof s === 'string' ? s : record(s)?.text
        if (typeof value !== 'string') throw Error('Expected a list of writing samples.')
        add('', label, value)
      }
    } else if (isList(data?.messages)) {
      if (data.messages.length > 10_000)
        throw Error('Split chat exports into up to 10,000 messages.')
      for (const item of data.messages) {
        const m = record(item)
        const author = record(m?.author)
        if (!m || m.forwarded_from || m.forwarded_from_id || m.via_bot || author?.isBot) continue
        if (
          author &&
          identifier(author.id) &&
          identifier(m.type) &&
          ['Default', 'Reply', 0, 19].includes(m.type)
        ) {
          const name = author.name || author.nickname
          add(
            'd/' + author.id,
            'Discord / ' + ((typeof name === 'string' && name) || 'Sender'),
            m.content,
          )
        } else if (m.type === 'message' && identifier(m.from_id)) {
          let text = typeof m.text === 'string' ? m.text : ''
          if (isList(m.text)) {
            for (const part of m.text) {
              const value = typeof part === 'string' ? part : record(part)?.text
              if (typeof value === 'string') text += value
              if (text.length > maxSample) throw Error(sampleError)
            }
          }
          add(
            't/' + m.from_id,
            'Telegram / ' + ((typeof m.from === 'string' && m.from) || 'Sender'),
            text,
          )
        }
      }
    }
  }
  if (!groups.size)
    throw Error('No supported samples found. Choose TXT, a JSON sample list or one chat export.')
  const used = new Set<string>()
  for (const group of groups.values()) {
    let i = 1
    const base = group.name.slice(0, 70)
    while (used.has(group.name.toLowerCase())) group.name = base + ' (' + ++i + ')'
    used.add(group.name.toLowerCase())
  }
  return [...groups.values()]
}

export function exportCorpus(corpus: Corpus) {
  const data = JSON.stringify(
    { name: corpus.name, samples: corpus.samples.map((s) => s.text) },
    null,
    2,
  )
  const url = URL.createObjectURL(new Blob([data], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = (corpus.name.replace(/[^a-zA-Z0-9_-]+/g, '_') || 'corpus') + '.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}
