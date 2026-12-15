export function unique(samples, existing = []) {
  const texts = new Set(existing.map((s) => s.text))
  const sources = new Set(existing.map((s) => s.source).filter(Boolean))
  return samples.filter(({ text, source }) => {
    if (!text.trim() || texts.has(text) || (source && sources.has(source))) return false
    texts.add(text)
    if (source) sources.add(source)
    return true
  })
}

export async function read() {
  return (await chrome.storage.local.get('library')).library ?? []
}

// Panels in separate windows can modify the same library.
export function update(change) {
  return navigator.locks.request('library', async () => {
    const library = await read()
    const result = change(library)
    await chrome.storage.local.set({ library })
    return result
  })
}
