// Unpack the v0.9.0, stable and preview ZIPs to three directories first.
import assert from 'node:assert/strict'
import { createReadStream, readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'

const [dataset, ...folders] = process.argv.slice(2)
assert.equal(folders.length, 3)
const engines = await Promise.all(
  folders.map(async (folder, i) => {
    const root = pathToFileURL(folder + '/')
    const load = (file) => import(new URL(file, root))
    const { createEncoder } = await load('tiny.js')
    const { evaluate } = await load('scoring/evaluate.js')
    const { prepare } = await load('scoring/context.js')
    const encode = createEncoder(readFileSync(new URL('tiny.wasm', root)))
    if (!i) return (request) => evaluate(encode, request)
    const { buildIndex, evaluateIndexed } = await load('scoring/post-index.js')
    return (request) => {
      const texts = prepare(request.library[0].samples.map((s) => s.text))
      const index = buildIndex(texts, encode.post)
      return evaluateIndexed(request, encode.post, new Map([['ref', index]]))
    }
  }),
)

const groups = new Map()
for await (const line of createInterface({ input: createReadStream(dataset) })) {
  const { label, is_query, text } = JSON.parse(line)
  if (!groups.has(label)) groups.set(label, { query: [], ref: [] })
  if (text.trim() && !text.includes('\0') && text.length <= 32768)
    groups.get(label)[is_query ? 'query' : 'ref'].push(text)
}
const { prepare } = await import(new URL('scoring/context.js', pathToFileURL(folders[0] + '/')))
const eligible = [...groups.values()].filter(
  (g) => prepare(g.query).length >= 10 && prepare(g.ref).length >= 10,
)
const counts = { typicality: 0, pair: 0, separate: 0 }
for (const [i, { query, ref }] of eligible.entries()) {
  const samples = ref.slice(0, 20).map((text, j) => ({ text, id: String(j) }))
  const library = [{ id: 'ref', name: 'Reference', samples }]
  for (const source of [query, eligible[(i + 1) % eligible.length].query]) {
    const requests = [
      { kind: 'typicality', query: [source.find((t) => prepare([t]).length)], library },
    ]
    if (i < 25) requests.push({ kind: 'pair', site: null, query: source.slice(0, 20), library })
    for (const request of requests) {
      const [baseline, rust, blood] = engines.map((run) => run(request))
      assert.deepEqual(rust, baseline)
      assert.deepEqual(blood, baseline)
      if (baseline.kind === 'typicality' && baseline.typicality) counts.typicality++
      if (baseline.kind === 'pair') {
        counts.pair++
        if (baseline.contrast.separate) counts.separate++
      }
    }
  }
}
console.log(dataset, 'identical responses:', counts)
