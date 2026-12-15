import { createEncoder } from './tiny.mjs'

export const mode = 'NanoSig Tiny'
export async function encoder() {
  const response = await fetch('./tiny.wasm')
  return createEncoder(await response.arrayBuffer())
}
