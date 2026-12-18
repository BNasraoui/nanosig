import type { Corpus, Sample } from './types.js'

export function unique(samples: readonly Sample[], existing: readonly Sample[] = []) {
  const texts = new Set(existing.map((s) => s.text))
  const sources = new Set(existing.map((s) => s.source).filter(Boolean))
  return samples.filter(({ text, source }) => {
    if (!text.trim() || texts.has(text) || (source && sources.has(source))) return false
    texts.add(text)
    if (source) sources.add(source)
    return true
  })
}

function isSample(value: unknown): value is Corpus['samples'][number] {
  return (
    typeof value === 'object' &&
    value !== null &&
    'id' in value &&
    typeof value.id === 'string' &&
    'text' in value &&
    typeof value.text === 'string' &&
    (!('source' in value) || typeof value.source === 'string')
  )
}

function isCorpus(value: unknown): value is Corpus {
  return (
    typeof value === 'object' &&
    value !== null &&
    'id' in value &&
    typeof value.id === 'string' &&
    'name' in value &&
    typeof value.name === 'string' &&
    'samples' in value &&
    Array.isArray(value.samples) &&
    value.samples.every(isSample)
  )
}

export function parseLibrary(value: unknown): Corpus[] {
  if (value === undefined) return []
  if (!Array.isArray(value) || !value.every(isCorpus))
    throw Error('Could not read the saved library. No changes were made.')
  return value
}

export async function read() {
  return parseLibrary((await chrome.storage.local.get('library')).library)
}

// Panels in separate windows can modify the same library.
export function update<T>(change: (library: Corpus[]) => T) {
  return navigator.locks.request('library', async () => {
    const library = await read()
    const result = change(library)
    await chrome.storage.local.set({ library })
    return result
  })
}
