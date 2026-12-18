import { required } from '../errors.js'
import type { Encoder, Sample } from '../types.js'
import { cosine } from '../tiny.js'

// Keep the original samples in storage. All scoring paths use the same copy.
const references = /https?:\/\/\S+|www\.\S+|<@!?\d+>|<#\d+>|<a?:\w+:\d+>|@\w+|\b[ur]\/\w+/giu

export function prepare(texts: readonly string[]) {
  return clean(texts.map((t) => t.replace(references, ' ')))
}

export function clean(texts: readonly string[]) {
  return [...new Set(texts.map((t) => t.replace(/\s+/gu, ' ').trim()).filter(Boolean))].sort()
}

export function sampler(values: readonly string[], size = 10) {
  if (size < 1 || size > values.length) throw Error('Not enough samples for this draw.')
  // Each corpus has its own reproducible stream, independent of library order.
  let state = 2166136261
  for (const text of values)
    for (let i = 0; i < text.length; i++) state = Math.imul(state ^ text.charCodeAt(i), 16777619)
  state ||= 1
  return () => {
    const pool = values.slice()
    for (let i = 0; i < size; i++) {
      state ^= state << 13
      state ^= state >>> 17
      state ^= state << 5
      const j = i + Math.floor(((state >>> 0) / 4294967296) * (pool.length - i))
      ;[pool[i], pool[j]] = [required(pool[j]), required(pool[i])]
    }
    return pool.slice(0, size).sort()
  }
}

export function libraryContext(
  encode: Encoder,
  query: readonly string[],
  candidates: readonly { name: string; samples: readonly Sample[] }[],
) {
  if (candidates.length < 2 || candidates.length > 10)
    throw Error('Select one to nine other collections.')
  const groups = [prepare(query), ...candidates.map((c) => prepare(c.samples.map((s) => s.text)))]
  const seen = new Set<string>(),
    shared = new Set<string>()
  for (const group of groups)
    for (const t of group) {
      if (seen.has(t)) shared.add(t)
      seen.add(t)
    }
  const eligible = groups.map((group) => group.filter((t) => !shared.has(t)))
  const short = eligible.findIndex((g) => g.length < 10)
  if (short !== -1) {
    const label = short ? required(candidates[short - 1]).name : 'The source'
    throw Error(
      label +
        ' has only ' +
        required(eligible[short]).length +
        ' distinct samples after shared text is removed. Each collection needs 10. Try a different comparison group.',
    )
  }
  const rows = candidates.map((c) => ({ name: c.name, first: 0 }))
  const [source, ...refs] = eligible.map((group) => sampler(group))
  const draws = eligible.every((g) => g.length === 10) ? 1 : 20
  let ties = 0
  for (let i = 0; i < draws; i++) {
    const queryVector = encode(required(source)())
    const values = refs.map((next) => cosine(queryVector, encode(next())))
    const max = Math.max(...values)
    const winner = values.indexOf(max)
    if (winner !== values.lastIndexOf(max)) ties++
    else required(rows[winner]).first++
  }
  return { rows, draws, ties, shared: shared.size, sizes: eligible.map((g) => g.length) }
}
