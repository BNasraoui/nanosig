// Bounded histogram of overlapping character triples, including word boundaries.
// Square roots temper the contribution of repeated phrases.
export function trigrams(posts: readonly string[]) {
  const counts = new Float32Array(4096)
  let total = 0
  for (const post of posts) {
    let a = 32,
      b = 32
    for (const char of post.slice(0, 4096) + ' ') {
      const c = char.codePointAt(0) ?? 32
      const hash = Math.imul(Math.imul(a, 257) + b, 257) + c
      const index = Math.imul(hash, 0x9e3779b1) >>> 20
      counts[index] = (counts[index] ?? 0) + 1
      total++
      a = b
      b = c
    }
  }
  for (let i = 0; i < counts.length; i++) counts[i] = Math.sqrt((counts[i] ?? 0) / total)
  return counts
}
