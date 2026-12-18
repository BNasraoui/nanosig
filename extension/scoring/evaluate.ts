import type { Encoder, ScoreRequest, ScoreResult } from '../types.js'
import { required } from '../errors.js'
import { cosine } from '../tiny.js'
import { prepare, libraryContext } from './context.js'
import { distinct, collectionVector, pairScore } from './interpret.js'
// Compare every item against its peers, leaving the item itself out.
function typicality(encode: Encoder, text: string, saved: string[]) {
  const unique = prepare(saved)
  const reference = unique.filter((t) => t !== text)
  if (reference.length < 10) return null
  const vectors = [text, ...reference].map((t) => encode([t]))
  // Dot each vector with the sum of its peers in linear time.
  const sum = new Float64Array(required(vectors[0]).length)
  for (const v of vectors) {
    for (let i = 0; i < v.length; i++) sum[i] = required(sum[i]) + required(v[i])
  }
  const [query, ...peers] = vectors.map((v) => {
    let total = 0
    for (let i = 0; i < v.length; i++) {
      const value = required(v[i])
      total += value * (required(sum[i]) - value)
    }
    return total
  })
  if (query === undefined) throw Error('Missing query.')
  return {
    below: peers.filter((s) => s < query).length,
    tied: peers.filter((s) => s === query).length,
    references: reference.length,
    shared: reference.length < unique.length,
  }
}

export function evaluate(encode: Encoder, request: ScoreRequest): ScoreResult {
  const { kind, library, query } = request
  if (kind === 'context') return { kind, context: libraryContext(encode, query, library) }
  const source = prepare(query)
  if (kind === 'ranking') {
    const vector = collectionVector(encode, source)
    const scores = library.map((c) =>
      cosine(vector, collectionVector(encode, prepare(c.samples.map((s) => s.text)))),
    )
    return { kind, scores }
  }
  if (library.length !== 1) throw Error('Choose one reference collection.')
  const saved = required(library[0]).samples.map((s) => s.text)
  if (kind === 'typicality') {
    if (!source[0]) throw Error('Select some writing beyond links or mentions.')
    return { kind, typicality: typicality(encode, source[0], saved) }
  }
  const [a, b] = distinct(source, prepare(saved))
  const info = { counts: [a.length, b.length] satisfies [number, number] }
  if (Math.min(...info.counts) < 10) return { kind: 'insufficient', info }
  const contrast = pairScore(encode, a, b, request.site)
  return { kind, info, contrast: { ...contrast, shared: source.length - a.length } }
}
