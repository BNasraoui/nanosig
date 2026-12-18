import { button, count, el, main, notice, page, revision, whenLeaving, type Action } from './ui.js'
import type { Sample } from '../types.js'
import type { Profile } from '../adapters/index.js'
import { read, update, unique } from '../library.js'
import { maxReview } from '../limits.js'
import { collectBatch } from '../collect.js'

export async function setup(profile: Profile, home: Action) {
  const rev = page('Auto-collect', home)
  const library = await read()
  if (revision !== rev) return
  const existing =
    library.find((c) => c.name.toLowerCase() === profile.name.toLowerCase())?.samples ?? []
  const target = el('input')
  target.type = 'number'
  target.min = '1'
  target.max = '500'
  target.value = '50'
  target.required = true
  target.setAttribute('aria-label', 'New samples')
  const start = button(
    'Start scrolling',
    async () => {
      if (!target.reportValidity()) return
      const goal = target.valueAsNumber
      const controller = new AbortController()
      whenLeaving(() => controller.abort())
      const meter = el('progress')
      meter.max = goal
      meter.value = 0
      const counter = el('h2', '0 / ' + goal)
      counter.setAttribute('aria-live', 'polite')
      const stop = button('Stop and review', () => controller.abort(), 'primary wide')
      main.replaceChildren(
        el('small', 'AUTO-COLLECT'),
        el('h1', profile.name),
        counter,
        meter,
        el('p', 'Keep this profile open. Samples stay in this panel until you save them.'),
        stop,
      )
      const { posts, reason } = await collectBatch({
        profile,
        existing,
        target: goal,
        signal: controller.signal,
        progress: (n) => {
          meter.value = n
          counter.textContent = n + ' / ' + goal
        },
      })
      if (revision !== rev) return
      if (posts.length) return reviewPosts(home, posts, { name: profile.name, reason })
      main.replaceChildren(
        el('h1', 'No new samples'),
        el('p', reason),
        button('Back to library', home, 'primary'),
      )
    },
    'primary wide',
  )
  main.append(
    el('strong', profile.name),
    el(
      'p',
      'NanoSig will scroll this profile and skip duplicates and the ' +
        count(existing.length) +
        ' already in its named corpus. Stop anytime to review before saving.',
    ),
    el('small', 'NEW SAMPLES · 1–500'),
    target,
    start,
  )
}

export async function reviewPosts(
  home: Action,
  posts: Sample[],
  {
    name = '',
    reason = '',
    importing = false,
  }: { name?: string; reason?: string; importing?: boolean } = {},
) {
  const rev = page(importing ? 'Review import' : name ? 'Review posts' : 'Add to corpus', home)
  const library = await read()
  if (rev !== revision) return
  const select = el('select')
  select.setAttribute('aria-label', 'Destination corpus')
  select.add(new Option('New corpus…', ''))
  for (const c of library) select.add(new Option(c.name, c.id))
  const key = (value: string) => value.trim().toLowerCase()
  select.value = importing ? '' : (library.find((c) => key(c.name) === key(name))?.id ?? '')
  const input = el('input')
  input.placeholder = 'Corpus name'
  input.maxLength = 80
  input.setAttribute('aria-label', 'Corpus name')
  input.value = name
  const list = el('div')
  const checked = new Set<Sample>()
  const all = button(
    '',
    () => {
      const boxes = [...list.querySelectorAll('input')]
      const mark = checked.size !== boxes.length
      for (const box of boxes) {
        box.checked = mark
        box.dispatchEvent(new Event('change'))
      }
    },
    'back',
  )
  const save = button(
    '',
    async () => {
      const added = await update((lib) => {
        let target = lib.find((c) => c.id === select.value)
        if (!select.value) {
          if (!input.value.trim()) throw Error('Enter a corpus name.')
          if (lib.some((c) => key(c.name) === key(input.value)))
            throw Error('Select the existing corpus above.')
          target = { id: crypto.randomUUID(), name: input.value.trim(), samples: [] }
          lib.push(target)
        }
        if (!target) throw Error('Corpus removed. Please reopen the panel.')
        const fresh = unique([...checked], target.samples)
        if (!fresh.length) throw Error('No new samples to save.')
        if (target.samples.length + fresh.length > maxReview)
          throw Error('A corpus can hold up to 2,000 samples. Choose a new corpus.')
        for (const post of fresh) target.samples.push({ ...post, id: crypto.randomUUID() })
        return fresh.length
      })
      await home()
      notice('Saved ' + count(added))
    },
    'primary wide',
  )
  function refresh() {
    save.textContent = 'Save ' + count(checked.size)
    save.disabled = !checked.size
    all.textContent = checked.size === list.children.length ? 'Clear selection' : 'Select all'
  }
  const summary = el('p')
  function refreshPosts() {
    input.hidden = !!select.value
    list.replaceChildren()
    checked.clear()
    const fresh = unique(posts, library.find((c) => c.id === select.value)?.samples)
    summary.textContent =
      (name ? name + ' · ' : '') +
      fresh.length +
      ' new · ' +
      (posts.length - fresh.length) +
      ' already saved'
    all.hidden = fresh.length < 2
    for (const post of fresh) {
      const label = el('label')
      const box = el('input')
      box.type = 'checkbox'
      box.checked = true
      checked.add(post)
      box.onchange = () => {
        if (box.checked) checked.add(post)
        else checked.delete(post)
        refresh()
      }
      label.append(box, el('span', post.text))
      list.append(label)
    }
    refresh()
  }
  select.onchange = refreshPosts
  refreshPosts()
  if (reason) main.append(el('p', reason))
  main.append(el('small', 'DESTINATION'), select, input, summary, save, all, list)
}
