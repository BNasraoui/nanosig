const encoder = new TextEncoder()

export function createEncoder(bytes) {
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports
  const width = wasm.width()
  return (posts) => {
    if (!posts.length || posts.length > 100 || posts.some((t) => !t.trim() || t.includes('\0')))
      throw Error('Expected 1 to 100 nonblank samples without null characters.')
    const input = encoder.encode(posts.join('\0'))
    const address = wasm.reserve(input.length)
    new Uint8Array(wasm.memory.buffer, address, input.length).set(input)
    const result = wasm.embed()
    if (!result) throw Error('Could not encode these samples.')
    return new Float32Array(wasm.memory.buffer, result, width).slice()
  }
}

export function cosine(a, b) {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i]
  return Math.max(-1, Math.min(1, sum))
}
