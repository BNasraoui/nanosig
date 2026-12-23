import { required } from './errors.js'
import type { Encoder, Vector } from './types.js'

type NanoSigExports = WebAssembly.Exports & {
  memory: WebAssembly.Memory
  width(): number
  reserve(length: number): number
  embed(): number
  embed_post?(): number
}

const encoder = new TextEncoder()

function checkExports(wasm: WebAssembly.Exports): asserts wasm is NanoSigExports {
  if (
    !(wasm.memory instanceof WebAssembly.Memory) ||
    typeof wasm.width !== 'function' ||
    typeof wasm.reserve !== 'function' ||
    typeof wasm.embed !== 'function'
  )
    throw Error('Invalid NanoSig WebAssembly exports.')
}

export type PostEncoder = (text: string) => Float32Array

export function createEncoder(bytes: BufferSource): Encoder & { post?: PostEncoder } {
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports
  checkExports(wasm)
  const width = wasm.width()
  if (!Number.isSafeInteger(width) || width <= 0) throw Error('Invalid NanoSig embedding width.')
  const run = (posts: readonly string[], embed: () => number) => {
    if (!posts.length || posts.length > 100 || posts.some((t) => !t.trim() || t.includes('\0')))
      throw Error('Expected 1 to 100 nonblank samples without null characters.')
    const input = encoder.encode(posts.join('\0'))
    const address = wasm.reserve(input.length)
    new Uint8Array(wasm.memory.buffer, address, input.length).set(input)
    const result = embed()
    if (!result) throw Error('Could not encode these samples.')
    return new Float32Array(wasm.memory.buffer, result, width).slice()
  }
  const encode: Encoder = (posts) => run(posts, wasm.embed)
  const post = wasm.embed_post
  if (typeof post !== 'function') return encode
  return Object.assign(encode, { post: (text: string) => run([text], post) })
}

export function cosine(a: Vector, b: Vector) {
  if (a.length !== b.length) throw Error('Mismatched embedding dimensions.')
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += required(a[i]) * required(b[i])
  return Math.max(-1, Math.min(1, sum))
}
