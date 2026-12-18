import type { Sample } from './types.js'
import type { Profile } from './adapters/index.js'
import { scan } from './adapters/index.js'
import { unique } from './library.js'
import { maxText, textError } from './limits.js'

// Only move the original profile. Never follow links or request a timeline.
async function advance({ tabId, url }: Profile) {
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId },
    args: [url],
    func: (expected: string) => {
      if (location.href !== expected || document.hidden) return
      const before = scrollY
      window.scrollBy({ top: Math.floor(innerHeight * 0.85), behavior: 'instant' })
      return scrollY > before
    },
  })
  if (typeof frame?.result !== 'boolean') throw Error('Profile no longer visible.')
  return frame.result
}

interface CollectionOptions {
  profile: Profile
  existing: readonly Sample[]
  target: number
  signal: AbortSignal
  progress: (count: number) => void
}
export async function collectBatch({
  profile,
  existing,
  target,
  signal,
  progress,
}: CollectionOptions) {
  const posts: Sample[] = []
  let length = 0
  let stalled = 0
  let reason = 'Reached the scrolling limit.'
  const current = async () => {
    const tab = await chrome.tabs.get(profile.tabId)
    return tab.active && tab.url === profile.url && !signal.aborted
  }
  try {
    for (let step = 0; step <= 200; step++) {
      if (!(await current())) break
      const batch = await scan(profile)
      if (signal.aborted) break
      const fresh = unique(batch.posts, [...existing, ...posts])
      for (const post of fresh.slice(0, target - posts.length)) {
        length += post.text.length
        if (length > maxText) return { posts, reason: textError }
        posts.push(post)
      }
      progress(posts.length)
      if (posts.length === target) {
        reason = 'Target reached.'
        break
      }
      if (stalled >= 8 && !fresh.length) {
        reason = posts.length
          ? 'No more posts loaded.'
          : batch.emptyReason || 'No new samples loaded.'
        break
      }
      if (step === 200 || !(await current())) break
      const moved = await advance(profile)
      stalled = moved || fresh.length ? 0 : stalled + 1
      await new Promise((resolve) => setTimeout(resolve, 850))
    }
  } catch (error) {
    reason =
      error instanceof RangeError
        ? error.message
        : 'Lost access to the profile. Reopen NanoSig on the profile to retry.'
  }
  if (signal.aborted) reason = 'Collection stopped.'
  else if (posts.length < target && !(await current().catch(() => false)))
    reason = 'Active profile changed.'
  return { posts, reason }
}
