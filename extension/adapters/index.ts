import { checkSample, maxSample, maxReview, maxText, sampleError } from '../limits.js'
import * as x from './x.js'
import * as reddit from './reddit.js'
import * as hn from './hn.js'
import * as linkedin from './linkedin.js'

export interface ScanLimits {
  maxSample: number
  maxReview: number
  maxText: number
}
export interface PagePost {
  id: string
  text: string
}
export type ScanResult = { limit: 'sample' | 'page' } | { posts: PagePost[]; emptyReason?: string }
interface Adapter {
  id: string
  label: string
  scroll?: boolean
  detect(url: URL): string | undefined
  collect(expectedURL: string, name: string, limits: ScanLimits): ScanResult
}
export interface Profile {
  name: string
  adapter: Adapter
  tabId: number
  url: string
}

const adapters: Adapter[] = [
  { id: 'x', label: 'X', scroll: true, ...x },
  { id: 'reddit', label: 'Reddit', scroll: true, ...reddit },
  { id: 'hn', label: 'Hacker News', ...hn },
  { id: 'linkedin', label: 'LinkedIn', scroll: true, ...linkedin },
]

export function profileFor(tab?: Pick<chrome.tabs.Tab, 'url' | 'id'>): Profile | undefined {
  if (!tab?.url || tab.id == null) return
  const url = new URL(tab.url)
  for (const adapter of adapters) {
    const name = adapter.detect(url)
    if (name) return { name, adapter, tabId: tab.id, url: tab.url }
  }
}

export async function scan({ adapter, name, tabId, url }: Profile) {
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId },
    func: adapter.collect,
    // Injected functions run in isolation. Bound the payload before Chrome copies it.
    args: [url, name, { maxSample, maxReview, maxText }],
  })
  const result = frame?.result
  if (!result) throw Error('Page changed. Scan again.')
  if ('limit' in result)
    throw new RangeError(
      result.limit === 'sample' ? sampleError : 'Page too large. Select fewer posts.',
    )
  const posts = result.posts.map(({ id, text }) => {
    checkSample(text)
    return { source: adapter.id + '/' + id, text }
  })
  return { posts, emptyReason: result.emptyReason }
}
