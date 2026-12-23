import type { PostEncoder } from '../tiny.js'
import type { ScoreRequest, Vector } from '../types.js'
import { required } from '../errors.js'
import { evaluate } from './evaluate.js'
import { collectionVector } from './interpret.js'

export interface Fingerprint {
  texts: string[]
  vector: Vector
}

export interface PostIndex extends Fingerprint {
  posts: Float32Array[]
}

// Match Collection::push, Collection::embed and normalize in src/lib.rs.
// Both the order and the f32 rounding matter for ties in permutation tests.
export function pool(posts: readonly Float32Array[]) {
  const sum = new Float32Array(256)
  for (const post of posts) {
    for (let j = 0; j < sum.length; j++) sum[j] = required(sum[j]) + required(post[j])
  }
  const inv = Math.fround(1 / posts.length)
  let sq = 0
  for (let j = 0; j < sum.length; j++) {
    const v = Math.fround(required(sum[j]) * inv)
    sum[j] = v
    sq = Math.fround(sq + Math.fround(v * v))
  }
  const norm = Math.fround(Math.sqrt(sq))
  if (!Number.isFinite(norm) || norm < 1e-12) throw Error('Could not encode these samples.')
  for (let j = 0; j < sum.length; j++) sum[j] = required(sum[j]) / norm
  return sum
}

export function sameTexts(a: string[], b: string[]) {
  return a.length === b.length && a.every((text, i) => text === b[i])
}

function memoize(post: PostEncoder, indexes: Iterable<Fingerprint | PostIndex>) {
  const known = new Map<string, Float32Array>()
  for (const index of indexes) {
    if ('posts' in index) index.texts.forEach((t, i) => known.set(t, required(index.posts[i])))
  }
  return (text: string) => {
    let v = known.get(text)
    if (!v) {
      v = post(text)
      known.set(text, v)
    }
    return v
  }
}

// Re-pool in canonical order after edits: crossing 100 posts can repartition
// every batch. Only previously unseen cleaned text requires model inference.
export function buildIndex(texts: string[], post: PostEncoder, previous?: PostIndex): PostIndex {
  const lookup = memoize(post, previous ? [previous] : [])
  const posts = texts.map(lookup)
  const vector = collectionVector((batch) => pool(batch.map(lookup)), texts)
  return { texts, posts, vector }
}

export function evaluateIndexed(
  request: ScoreRequest,
  post: PostEncoder,
  indexes: ReadonlyMap<string, Fingerprint | PostIndex>,
) {
  // Unseen query text and temporary regroupings live only for this job.
  const lookup = memoize(post, indexes.values())
  return evaluate(
    (batch) => pool(batch.map(lookup)),
    request,
    (id, texts) => {
      const saved = indexes.get(id)
      return saved && sameTexts(saved.texts, texts) ? saved.vector : undefined
    },
  )
}
