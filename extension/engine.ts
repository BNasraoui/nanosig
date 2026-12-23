import { createEncoder } from './tiny.js'

export const mode = 'NanoSig'
export async function encoder() {
  const response = await fetch('./tiny.wasm')
  const bytes = await response.arrayBuffer()
  // Custom checkpoints can share a manifest version. Identify the actual
  // encoder, including its embedded weights, instead.
  const hash = await crypto.subtle.digest('SHA-256', bytes)
  const version = Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('')
  return Object.assign(createEncoder(bytes), { version })
}
