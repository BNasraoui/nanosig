import type { PagePost, ScanLimits, ScanResult } from './index.js'

export function detect(url: URL) {
  if (!/^https:\/\/(?:(?:www|old|new)\.)?reddit\.com$/.test(url.origin)) return
  const path = url.pathname.match(/^\/user\/([\w-]+)\/comments\/?$/i)
  if (path) return 'Reddit / u/' + path[1]
}

export function collect(expectedURL: string, name: string, limits: ScanLimits): ScanResult {
  if (location.href !== expectedURL) throw Error('Page changed.')
  const user = name.slice(name.lastIndexOf('/') + 1).toLowerCase()
  const posts: PagePost[] = []
  let length = 0
  for (const row of document.querySelectorAll<HTMLElement>('shreddit-comment, .thing.comment')) {
    const author = row.getAttribute('author') || row.dataset.author
    if (author?.toLowerCase() !== user) continue
    const id = (row.dataset.fullname || row.getAttribute('thingid') || row.id).replace(/^t1_/, '')
    if (!/^[a-z0-9]+$/i.test(id)) continue
    const body = row.querySelector(':scope > [slot="comment"], :scope > .entry .usertext-body .md')
    if (!body || body.closest('shreddit-comment, .thing.comment') !== row) continue
    const copy = body.cloneNode(true)
    if (!(copy instanceof HTMLElement)) continue
    for (const el of copy.querySelectorAll(
      'blockquote, pre, script, style, button, shreddit-comment, .thing',
    ))
      el.remove()
    for (const el of copy.querySelectorAll('p, li, br')) el.before('\n')
    const text = copy.textContent.trim()
    if (!text || ['[removed]', '[deleted]'].includes(text)) continue
    if (text.length > limits.maxSample) return { limit: 'sample' }
    length += text.length + id.length
    if (posts.length >= limits.maxReview || length > limits.maxText) return { limit: 'page' }
    posts.push({ id, text })
  }
  return {
    posts,
    emptyReason:
      'No matching comments on this page. Try the profile’s Comments tab or import a file.',
  }
}
