import { clean, sampler } from './context.mjs'
import { cosine } from './tiny.mjs'
import { backgrounds } from './backgrounds.mjs'

export function platform(a, b) {
  const id = a.samples[0]?.source?.split('/')[0]
  return ['x', 'reddit'].includes(id) &&
    [a, b].every((c) => c.samples.length && c.samples.every((s) => s.source?.startsWith(id + '/')))
    ? id
    : null
}

export function prepare(posts) {
  return clean(posts.map((t) => t.replace(/https?:\/\/\S+|www\.\S+|@\w+/giu, ' ')))
}

export function distinct(left, right) {
  const a = new Set(left),
    b = new Set(right)
  return [left.filter((t) => !b.has(t)), right.filter((t) => !a.has(t))]
}

export const similarity = (a, b) => Math.round(cosine(a, b) * 1e6)
export const overlapPercent = (count, total) => Number(((100 * count) / total).toFixed(1)) + '%'

export function lookup(site, size, score) {
  const values = backgrounds[site]?.[size]
  if (!values || values.length < 400) return null
  const tail = values.filter((v) => v >= score).length
  return { site, size, tail, total: values.length, rare: tail * 100 < values.length }
}

// A fixed sample keeps a pair reproducible even when library order changes.
export function pairScore(encode, a, b, site) {
  const size = a.length >= 50 && b.length >= 50 ? 50 : 10
  const sample = (g) => (g.length === size ? g : sampler(g, size)())
  const left = sample(a),
    right = sample(b)
  const score = similarity(encode(left), encode(right))
  const baseline = lookup(site, size, score)
  if (baseline) return { size, baseline }

  // Without an external reference, compare the split with random regroupings.
  const pool = [...left, ...right].sort()
  const draw = sampler(pool, size)
  let lower = 0
  for (let i = 0; i < 99; i++) {
    const group = draw()
    const selected = new Set(group)
    const other = pool.filter((t) => !selected.has(t))
    if (similarity(encode(group), encode(other)) <= score) lower++
  }
  return { size, separate: lower < 5 }
}

export function takeaway({ baseline, separate }) {
  if (!baseline)
    return separate
      ? [
          'Different writing patterns',
          'These collections differ more than most random splits of the same posts. Topic and format can play a part.',
        ]
      : [
          'No clear difference',
          'The samples didn’t separate reliably when we shuffled them. This can happen even with different writers.',
        ]
  if (baseline.rare) return ['Unusual overlap', 'Shared topics and templates can also explain this.']
  return ['Similarities in context', 'This overlap didn’t reach the rarest 1% of comparisons.']
}
