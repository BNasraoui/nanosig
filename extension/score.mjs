import { encoder } from './engine.mjs'
import { cosine } from './tiny.mjs'
import { clean, sampler, libraryContext } from './context.mjs'
import { distinct, prepare, pairScore } from './interpret.mjs'

function posts(items, name) {
  if (!Array.isArray(items) || !items.length || items.some((t) => typeof t !== 'string' || !t.trim()))
    throw Error(name ? 'Check the samples in ' + name + '.' : 'Some writing is missing.')
  return items
}

function sample(group) {
  if (!group.length) throw Error('No distinct writing remains after cleanup.')
  return group.length > 100 ? sampler(group, 100)() : group
}

// Compare every item against its peers, leaving the item itself out.
function typicality(encode, text, saved) {
  const unique = clean(saved)
  const others = unique.filter((t) => t !== text)
  if (others.length < 10) return null
  const reference = sample(others)
  const vectors = [text, ...reference].map((t) => encode([t]))
  // Dot each vector with the sum of its peers in linear time.
  const sum = new Float64Array(vectors[0].length)
  for (const v of vectors) {
    for (let i = 0; i < v.length; i++) sum[i] += v[i]
  }
  const [query, ...peers] = vectors.map((v) => {
    let total = 0
    for (let i = 0; i < v.length; i++) total += v[i] * (sum[i] - v[i])
    return total
  })
  return {
    below: peers.filter((s) => s < query).length,
    tied: peers.filter((s) => s === query).length,
    references: reference.length,
    shared: others.length < unique.length,
  }
}

onmessage = async ({ data: { library, query, text, sourceName, site, contextRequest } }) => {
  try {
    const encode = await encoder()
    const input = posts(query ?? [text])
    if (contextRequest) return postMessage({ context: libraryContext(encode, input, library) })
    const groups = library.map((c) =>
      posts(
        c.samples.map((s) => s.text),
        c.name,
      ),
    )
    if (groups.length > 1) {
      const vector = encode(sample(clean(input)))
      const scores = groups.map((g) => cosine(vector, encode(sample(clean(g)))))
      return postMessage({ scores })
    }
    const [saved] = groups
    if (!sourceName) return postMessage({ typicality: typicality(encode, clean(input)[0], saved) })
    const source = prepare(input)
    const [a, b] = distinct(source, prepare(saved))
    const info = { counts: [a.length, b.length] }
    if (Math.min(...info.counts) < 10) return postMessage({ info })
    const contrast = pairScore(encode, a, b, site)
    contrast.shared = source.length - a.length
    postMessage({ contrast, info })
  } catch (error) {
    postMessage({ error: error.message })
  }
}
