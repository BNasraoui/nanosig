import { createEncoder } from './tiny.js'

export const mode = 'NanoSig'
export async function encoder() {
  const response = await fetch('./tiny.wasm')
  return createEncoder(await response.arrayBuffer())
}
