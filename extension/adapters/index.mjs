import * as x from './x.mjs'

import * as reddit from './reddit.mjs'
import * as hn from './hn.mjs'
import * as linkedin from './linkedin.mjs'

const adapters = [
  { id: 'x', label: 'X', scroll: true, ...x },
  { id: 'reddit', label: 'Reddit', scroll: true, ...reddit },
  { id: 'hn', label: 'Hacker News', ...hn },
  { id: 'linkedin', label: 'LinkedIn', scroll: true, ...linkedin },
]

export function profileFor(tab) {
  if (!tab?.url) return
  const url = new URL(tab.url)
  for (const adapter of adapters) {
    const name = adapter.detect(url)
    if (name) return { name, adapter, tabId: tab.id, url: tab.url }
  }
}

export async function scan({ adapter, name, tabId, url }) {
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId },
    func: adapter.collect,
    args: [url, name],
  })
  if (!Array.isArray(frame.result?.posts)) throw Error('Page changed. Scan again.')
  const posts = frame.result.posts.map(({ id, text }) => ({ source: adapter.id + '/' + id, text }))
  return { posts, emptyReason: frame.result.emptyReason }
}
