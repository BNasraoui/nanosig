// Each directory is an extracted release. Use its own JS and Wasm together.
import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'

const [directory, mode] = process.argv.slice(2)
const root = pathToFileURL(directory + '/')
const load = (file) => import(new URL(file, root))
const { createEncoder } = await load('tiny.js')
const { collectionVector } = await load('scoring/interpret.js')
const { prepare } = await load('scoring/context.js')
const encode = createEncoder(readFileSync(new URL('tiny.wasm', root)))
const indexed = mode !== 'baseline'
const index = indexed ? await load('scoring/post-index.js') : null
if (indexed) assert.equal(typeof encode.post, 'function')

for await (const line of createInterface({ input: process.stdin })) {
  const raw = JSON.parse(line)
    .map((t) => t.replaceAll('\0', ' '))
    .filter((t) => t.trim())
  const groups = [raw]
  if (process.argv.includes('--clean')) groups.push(prepare(raw))
  let previous
  for (const texts of groups) {
    assert.ok(texts.length)
    if (indexed) previous = index.buildIndex(texts, encode.post, previous)
    const v = indexed ? previous.vector : collectionVector(encode, texts)
    assert.equal(v.length, 256)
    const buffer = Buffer.from(Float64Array.from(v).buffer)
    if (!process.stdout.write(buffer)) await once(process.stdout, 'drain')
  }
}
