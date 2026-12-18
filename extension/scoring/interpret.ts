import { required } from '../errors.js'
import type { Sample, Encoder, Vector, Site, Contrast } from '../types.js'
import { sampler } from './context.js'
import { cosine } from '../tiny.js'
import { backgrounds } from '../backgrounds.js'

type Provenance = { samples: readonly Pick<Sample, 'source'>[] }
export function platform(a: Provenance, b: Provenance): Site {
  const id = a.samples[0]?.source?.split('/')[0]
  return (id === 'x' || id === 'reddit') &&
    [a, b].every((c) => c.samples.length && c.samples.every((s) => s.source?.startsWith(id + '/')))
    ? id
    : null
}

export function distinct(left: readonly string[], right: readonly string[]): [string[], string[]] {
  const a = new Set(left),
    b = new Set(right)
  return [left.filter((t) => !b.has(t)), right.filter((t) => !a.has(t))]
}

export const similarity = (a: Vector, b: Vector) => Math.round(cosine(a, b) * 1e6)

// Use the least exceptional result across the surrounding size combinations.
function bounds(n: number) {
  const { sizes } = backgrounds
  const i = sizes.findIndex((size) => size >= n)
  if (i < 0) return []
  if (sizes[i] === n) return [n]
  return i === 0 ? [] : sizes.slice(i - 1, i + 1)
}

export function lookup(site: Site, left: number, right: number, score: number) {
  const table = site && backgrounds.tables[site]
  if (!table) return null
  const tails: number[] = []
  for (const a of bounds(left)) {
    for (const b of bounds(right)) {
      const cuts = table[Math.min(a, b) + '-' + Math.max(a, b)]
      if (!cuts) return null
      const index = cuts.findIndex((cut) => score > cut)
      tails.push(index < 0 ? 100 : required(backgrounds.tails[index]))
    }
  }
  if (!tails.length) return null
  const upper = Math.max(...tails)
  const index = backgrounds.tails.indexOf(upper)
  const lower = (index < 0 ? backgrounds.tails.at(-1) : backgrounds.tails[index - 1]) ?? 0
  return { site, lower, upper, rare: site === 'reddit' && upper === 0.25 }
}

// Tiny accepts up to 100 posts. Larger collections use a weighted average
// of balanced batches, outside the calibrated range.
export function collectionVector(encode: Encoder, posts: readonly string[]) {
  if (!posts.length) throw Error('No distinct writing remains after cleanup.')
  if (posts.length <= 100) return encode(posts)
  const batches = Math.ceil(posts.length / 100)
  let sum: Float64Array | undefined
  for (let i = 0; i < batches; i++) {
    const start = Math.floor((i * posts.length) / batches)
    const end = Math.floor(((i + 1) * posts.length) / batches)
    const vector = encode(posts.slice(start, end))
    sum ??= new Float64Array(vector.length)
    for (let j = 0; j < sum.length; j++)
      sum[j] = required(sum[j]) + required(vector[j]) * (end - start)
  }
  if (!sum) throw Error('No samples to encode.')
  const norm = Math.hypot(...sum)
  if (!norm) throw Error('No writing pattern found in this collection.')
  return sum.map((v) => v / norm)
}

// The X reference sample mostly uses basic Latin letters. This is a
// script coverage check, not language detection.
function covered(posts: readonly string[]) {
  let letters = 0
  let basic = 0
  for (const text of posts) {
    for (const char of text) {
      if (!/\p{L}/u.test(char)) continue
      letters++
      if (char.charCodeAt(0) < 128) basic++
    }
  }
  return letters > 0 && basic >= 0.9 * letters
}

// Count each character triple at most once per post. Normalise numbers so
// changing IDs, prices and dates do not disguise a recurring template.
export function repetitive(posts: readonly string[]) {
  const counts = new Map<string, number>()
  let total = 0
  for (const post of posts) {
    const chars = Array.from(post.toLowerCase().replace(/\p{Nd}+/gu, '0'))
    const grams = new Set<string>()
    for (let i = 2; i < chars.length; i++)
      grams.add(required(chars[i - 2]) + required(chars[i - 1]) + required(chars[i]))
    total += grams.size
    for (const gram of grams) counts.set(gram, (counts.get(gram) ?? 0) + 1)
  }
  let common = 0
  for (const count of counts.values()) {
    if (count * 2 >= posts.length) common += count
  }
  return total === 0 || common >= total * 0.3
}

export function pairScore(
  encode: Encoder,
  a: readonly string[],
  b: readonly string[],
  site: Site,
): Contrast {
  const sizes: [number, number] = [Math.min(a.length, b.length), Math.max(a.length, b.length)]
  const compare = (x: readonly string[], y: readonly string[]) =>
    similarity(collectionVector(encode, x), collectionVector(encode, y))
  const score = compare(a, b)
  const supported = site !== 'x' || (covered(a) && covered(b))
  const baseline = supported && lookup(site, ...sizes, score)
  if (baseline) {
    if (site === 'x' && (repetitive(a) || repetitive(b))) return { sizes, repetitive: true }
    return { sizes, baseline }
  }

  // Preserve unequal group sizes. At ten ties or lower scores, the corrected
  // p-value (lower + 1) / 200 cannot fall to 5% even if we finish all draws.
  const pool = [...a, ...b].sort()
  const draw = sampler(pool, sizes[0])
  let lower = 0
  for (let i = 0; i < 199; i++) {
    const group = draw()
    const selected = new Set(group)
    const other = pool.filter((t) => !selected.has(t))
    if (compare(group, other) <= score) lower++
    if (lower >= 10) return { sizes, separate: false }
  }
  return { sizes, separate: true }
}

export function takeaway({ baseline, separate, repetitive }: Contrast) {
  if (repetitive)
    return [
      'Repeated wording',
      'Recurring phrases can make unrelated accounts look alike. Try a more varied collection.',
    ]
  if (baseline?.site === 'x')
    return [
      'Writing overlap',
      'Similar X accounts often score highly. This reference is less reliable on new accounts.',
    ]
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
  if (baseline.rare)
    return ['Unusual overlap', 'Shared topics and templates can also explain this.']
  return [
    'Similarities in context',
    'The overlap didn’t clear our cutoff. Similar topics can raise this score.',
  ]
}
