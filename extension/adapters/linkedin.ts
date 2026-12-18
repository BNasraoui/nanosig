import type { PagePost, ScanLimits, ScanResult } from './index.js'

export function detect(url: URL) {
  if (!/^https:\/\/(www\.)?linkedin\.com$/.test(url.origin)) return
  const path = url.pathname.match(/^\/in\/([\w%-]+)\/recent-activity\/(?:all|shares|posts)\/?$/)
  if (path) return 'LinkedIn / ' + path[1]
}

export function collect(expectedURL: string, name: string, limits: ScanLimits): ScanResult {
  if (location.href !== expectedURL) throw Error('Page changed.')
  const posts: PagePost[] = []
  let length = 0
  const selector = '[data-urn^="urn:li:activity:"], [data-id^="urn:li:activity:"]'
  for (const row of document.querySelectorAll<HTMLElement>(selector)) {
    if (row.parentElement?.closest(selector)) continue
    const id = (row.dataset.urn || row.dataset.id)?.match(/^urn:li:activity:(\d+)$/)?.[1]
    const actor = row.querySelector<HTMLAnchorElement>(
      '.update-components-actor a[href*="/in/"], a.update-components-actor__meta-link',
    )
    if (
      !id ||
      !actor ||
      actor.origin !== location.origin ||
      'LinkedIn / ' + actor.pathname.match(/^\/in\/([^/]+)\/?$/)?.[1] !== name
    )
      continue
    const body = row.querySelector('.update-components-text, .feed-shared-update-v2__description')
    if (
      !body ||
      body.closest(selector) !== row ||
      body.closest(
        '.feed-shared-mini-update-v2, .update-components-mini-update-v2, .comments-comments-list',
      ) ||
      body.querySelector(
        'button[aria-expanded="false"], .feed-shared-inline-show-more-text__see-more-less-toggle',
      )
    )
      continue
    const copy = body.cloneNode(true)
    if (!(copy instanceof HTMLElement)) continue
    for (const el of copy.querySelectorAll('button, [aria-hidden="true"], script, style'))
      el.remove()
    for (const el of copy.querySelectorAll('br')) el.replaceWith('\n')
    const text = copy.textContent.trim()
    if (!text) continue
    if (text.length > limits.maxSample) return { limit: 'sample' }
    length += text.length + id.length
    if (posts.length >= limits.maxReview || length > limits.maxText) return { limit: 'page' }
    posts.push({ id, text })
  }
  return {
    posts,
    emptyReason:
      'No complete original posts detected. Open Activity → Posts, expand long posts or select text manually.',
  }
}
