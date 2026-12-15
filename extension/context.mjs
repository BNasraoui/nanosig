import { cosine } from './tiny.mjs'

// Equal-size library comparisons. Gallery membership stays fixed for all draws.
export function clean(texts) {
  return [...new Set(texts.map((t) => t.replace(/\s+/gu, ' ').trim()).filter(Boolean))].sort()
}

export function sampler(values, size = 10) {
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
      ;[pool[i], pool[j]] = [pool[j], pool[i]]
    }
    return pool.slice(0, size).sort()
  }
}

export function libraryContext(encode, query, candidates) {
  if (candidates.length < 2 || candidates.length > 10)
    throw Error('Select one to nine other collections.')
  const groups = [clean(query), ...candidates.map((c) => clean(c.samples.map((s) => s.text)))]
  const seen = new Set(),
    shared = new Set()
  for (const group of groups)
    for (const t of group) {
      if (seen.has(t)) shared.add(t)
      seen.add(t)
    }
  const eligible = groups.map((group) => group.filter((t) => !shared.has(t)))
  const short = eligible.findIndex((g) => g.length < 10)
  if (short !== -1) {
    const label = short ? candidates[short - 1].name : 'The source'
    throw Error(
      label +
        ' has only ' +
        eligible[short].length +
        ' distinct samples after shared text is removed. Each collection needs 10. Try a different comparison group.',
    )
  }
  const rows = candidates.map((c) => ({ name: c.name, first: 0 }))
  const [source, ...refs] = eligible.map((group) => sampler(group))
  const draws = eligible.every((g) => g.length === 10) ? 1 : 20
  let ties = 0
  for (let i = 0; i < draws; i++) {
    const queryVector = encode(source())
    const values = refs.map((next) => cosine(queryVector, encode(next())))
    const max = Math.max(...values)
    const winner = values.indexOf(max)
    if (winner !== values.lastIndexOf(max)) ties++
    else rows[winner].first++
  }
  return { rows, draws, ties, shared: shared.size, sizes: eligible.map((g) => g.length) }
}
