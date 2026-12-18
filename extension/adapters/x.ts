import type { PagePost, ScanLimits, ScanResult } from './index.js'

const reserved = new Set(
  'home i explore search notifications messages settings compose bookmarks login logout signup tos privacy help about intent share lists communities jobs premium grok'.split(
    ' ',
  ),
)

export function detect(url: URL) {
  if (!/^https:\/\/(www\.)?(x|twitter)\.com$/.test(url.origin)) return
  const match = url.pathname.match(/^\/([a-z0-9_]{1,15})(?:\/with_replies)?\/?$/i)
  if (match?.[1] && !reserved.has(match[1].toLowerCase())) return '@' + match[1]
}

// Serialized into Chrome's isolated world. Keep this function self-contained.
export function collect(expectedURL: string, name: string, limits: ScanLimits): ScanResult {
  if (location.href !== expectedURL) throw Error('Page changed. Try again.')
  const root =
    document.querySelector('[data-testid="primaryColumn"]') || document.querySelector('main')
  const posts = new Map<string, PagePost>()
  let length = 0
  const articles = root?.querySelectorAll('article, [data-testid="tweet"]') ?? []
  const skipped = { embedded: 0, unverified: 0, other: 0, partial: 0, empty: 0 }
  for (const article of articles) {
    if (
      article.parentElement?.closest(
        'article, [data-testid="tweet"], [data-testid="placementTracking"]',
      )
    ) {
      skipped.embedded++
      continue
    }
    // A timestamp's own anchor can have role=link. Only exclude embedded
    // containers between the candidate and this post, never its outer feed.
    function own(selector: string) {
      return [...article.querySelectorAll<HTMLElement>(selector)].find((el) => {
        for (let node = el.parentElement; node && node !== article; node = node.parentElement) {
          if (
            node.matches(
              'article, [data-testid="tweet"], [role="link"], [data-testid="card.wrapper"], [data-testid="quoteTweet"]',
            )
          )
            return false
        }
        return true
      })
    }
    const link =
      own('a[href*="/status/"]:has(time)') || own('[data-testid="User-Name"] a[href*="/status/"]')
    const status =
      link instanceof HTMLAnchorElement &&
      link.origin === location.origin &&
      link.pathname.match(/^\/(\w+)\/status\/(\d+)\/?$/)
    if (!status || !status[1] || !status[2]) {
      skipped.unverified++
      continue
    }
    if ('@' + status[1].toLowerCase() !== name.toLowerCase()) {
      skipped.other++
      continue
    }
    if (own('[data-testid="tweet-text-show-more-link"]')) {
      skipped.partial++
      continue
    }
    const copy = own('[data-testid="tweetText"]')?.cloneNode(true)
    if (!(copy instanceof HTMLElement)) {
      skipped.empty++
      continue
    }
    for (const img of copy.querySelectorAll('img')) img.replaceWith(img.alt)
    for (const br of copy.querySelectorAll('br')) br.replaceWith('\n')
    const text = copy.textContent.trim()
    if (!text) {
      skipped.empty++
      continue
    }
    if (text.length > limits.maxSample) return { limit: 'sample' }
    length += text.length + status[2].length
    if (posts.size >= limits.maxReview || length > limits.maxText) return { limit: 'page' }
    posts.set(status[2], { id: status[2], text })
  }
  if (posts.size) return { posts: [...posts.values()] }
  if (!articles.length)
    return {
      posts: [],
      emptyReason:
        'No post cards detected. Open the Posts tab and wait for posts to load, then scan again.',
    }
  const reasons = [
    [skipped.unverified, 'without a recognizable author link'],
    [skipped.other, 'by other accounts'],
    [skipped.partial, 'truncated'],
    [skipped.empty, 'without original text'],
    [skipped.embedded, 'embedded or promoted'],
  ]
    .filter(([n]) => n)
    .map(([n, label]) => n + ' ' + label)
  const hint = skipped.partial
    ? 'Expand “Show more” and scan again.'
    : 'Scroll to an original text post and scan again.'
  return {
    posts: [],
    emptyReason:
      'Post cards found: ' + articles.length + '. Skipped ' + reasons.join(', ') + '. ' + hint,
  }
}
