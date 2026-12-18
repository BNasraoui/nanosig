import type { Corpus } from './types.js'

// String budgets use JS UTF-16 units so checks don't allocate an encoded copy.
export const maxSample = 32_768
export const maxReview = 2_000
export const maxText = 4_000_000
export const sampleError = 'Split each sample into at most 32,768 characters.'
export const reviewError = 'Split samples into batches of up to 2,000.'
export const textError = 'Choose less text (up to 4 million characters).'

export function checkSample(text: unknown): asserts text is string {
  if (typeof text !== 'string') throw Error('Expected a text sample.')
  if (text.length > maxSample) throw Error(sampleError)
  if (text.includes('\0')) throw Error('Remove null characters from the sample.')
}

// Check before copying the job into a worker and again for direct worker callers.
export function checkJob(query: readonly string[], library: readonly Corpus[]) {
  if (!hasItems(library)) throw Error('Choose a reference collection.')
  let count = 0
  let length = 0
  function check<T>(items: readonly T[], getText: (item: T) => string, name?: string) {
    if (!hasItems(items))
      throw Error(name ? 'Check the samples in ' + name + '.' : 'Some writing is missing.')
    count += items.length
    if (count > 10_000) throw Error('Compare up to 10,000 samples at once.')
    for (const item of items) {
      const text = getText(item)
      checkSample(text)
      if (!text.trim()) throw Error('Some writing is missing.')
      length += text.length
      if (length > maxText) throw Error(textError)
    }
  }
  check(query, (text) => text)
  for (const corpus of library) check(corpus.samples, (sample) => sample?.text, corpus.name)
}

function hasItems(items: readonly unknown[]): boolean {
  return Array.isArray(items) && items.length > 0
}
