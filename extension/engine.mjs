import { createEncoder } from './tiny.mjs'

export const mode = 'NanoSig'
export async function encoder() {
  const response = await fetch('./tiny.wasm')
  return createEncoder(await response.arrayBuffer())
}
