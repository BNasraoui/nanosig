import type { PagePost, ScanLimits, ScanResult } from './index.js'

export function detect(url: URL) {
  if (url.origin !== 'https://news.ycombinator.com' || url.pathname !== '/threads') return
  const id = url.searchParams.get('id')
  if (/^[\w-]+$/.test(id ?? '')) return 'HN / ' + id
}

export function collect(expectedURL: string, name: string, limits: ScanLimits): ScanResult {
  if (location.href !== expectedURL) throw Error('Page changed.')
  const posts: PagePost[] = []
  let length = 0
  for (const row of document.querySelectorAll('tr.comtr')) {
    const author = row.querySelector<HTMLAnchorElement>('.comhead > a[href*="user?id="]')
    const body = row.querySelector('.commtext')
    if (
      !body ||
      !author ||
      author.origin !== location.origin ||
      author.pathname !== '/user' ||
      'HN / ' + new URL(author.href).searchParams.get('id') !== name ||
      'HN / ' + author.textContent.trim() !== name ||
      !/^\d+$/.test(row.id)
    )
      continue
    const copy = body.cloneNode(true)
    if (!(copy instanceof HTMLElement)) continue
    for (const el of copy.querySelectorAll('pre, blockquote, script, style')) el.remove()
    for (const el of copy.querySelectorAll('p, br')) el.before('\n')
    const raw = copy.textContent
    if (raw.length > limits.maxSample) return { limit: 'sample' }
    const text = raw
      .split('\n')
      .filter((s) => !s.trimStart().startsWith('>'))
      .join('\n')
      .trim()
    if (!text || ['[deleted]', '[dead]'].includes(text)) continue
    length += text.length + row.id.length
    if (posts.length >= limits.maxReview || length > limits.maxText) return { limit: 'page' }
    posts.push({ id: row.id, text })
  }
  return { posts, emptyReason: 'No matching comments. Open a user’s threads page and scan again.' }
}
