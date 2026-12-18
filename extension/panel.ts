import {
  active,
  button,
  count,
  el,
  main,
  notice,
  page,
  requiredElement,
  revision,
  row,
  wave,
  whenLeaving,
} from './views/ui.js'
import { messageOf } from './errors.js'
import { parseFile, exportCorpus, maxFileBytes, type ImportGroup } from './files.js'
import { checkSample, maxSample, sampleError } from './limits.js'
import { profileFor, scan, type Profile } from './adapters/index.js'
import { read, update, unique } from './library.js'
import { reviewPosts, setup } from './views/review.js'
import { showScores } from './views/results.js'
import type { Corpus, PanelAction, PanelRequest } from './types.js'

const addSample = (text: string) => reviewPosts(home, [{ text }])

async function home() {
  const rev = page()
  const [tab, library] = await Promise.all([
    active(),
    read().catch((error: unknown) => {
      if (revision === rev) notice(messageOf(error))
      return undefined
    }),
  ])
  if (!library) return
  if (revision !== rev) return
  const profile = profileFor(tab)
  const card = el('section', null, 'hero')
  const feedback = el('p', '', 'warn')
  feedback.setAttribute('role', 'status')
  feedback.hidden = true
  function renderCard(profile?: Profile) {
    feedback.hidden = true
    card.replaceChildren()
    const controls = el('div', null, 'actions')
    card.append(
      wave(),
      el('small', profile ? profile.adapter.label + '  /  PROFILE' : 'COLLECT'),
      el('h1', profile?.name ?? 'Collect posts'),
      el(
        'p',
        profile
          ? 'Review loaded posts.'
          : 'Open X, Reddit comments, LinkedIn activity or HN threads. Click the toolbar icon.',
      ),
      controls,
    )
    controls.append(
      button(
        'Scan page  ↓',
        async () => {
          const current = profileFor(await active())
          if (!current) return notice('Open a supported profile and click NanoSig in the toolbar.')
          const { posts, emptyReason } = await scan(current)
          if (revision !== rev) return
          if (!posts.length) {
            feedback.textContent = emptyReason || 'No samples found.'
            feedback.hidden = false
            return
          }
          await reviewPosts(home, unique(posts), { name: current.name })
        },
        'accent',
      ),
    )
    if (profile?.adapter.scroll) controls.append(button('Auto-collect', () => setup(profile, home)))
  }
  renderCard(profile)
  async function refreshCard() {
    const current = await active()
    if (revision === rev) renderCard(profileFor(current))
  }
  function activated(info: chrome.tabs.OnActivatedInfo) {
    if (info.windowId === windowId) void refreshCard()
  }
  function updated(_: number, change: chrome.tabs.OnUpdatedInfo, tab: chrome.tabs.Tab) {
    if (tab.windowId === windowId && tab.active && (change.url || change.status === 'complete'))
      void refreshCard()
  }
  chrome.tabs.onActivated.addListener(activated)
  chrome.tabs.onUpdated.addListener(updated)
  whenLeaving(() => {
    chrome.tabs.onActivated.removeListener(activated)
    chrome.tabs.onUpdated.removeListener(updated)
  })
  const area = el('textarea')
  area.placeholder = 'Paste a writing sample…'
  area.setAttribute('aria-label', 'Writing sample')
  const actions = el('div', null, 'actions')
  for (const [id, label] of [
    ['match', 'Match'],
    ['compare', 'Compare'],
    ['add', '＋ Add'],
  ] satisfies [PanelAction, string][]) {
    actions.append(button(label, () => route(id, area.value), id === 'match' ? 'primary' : ''))
  }
  const title = el('h2', 'Library')
  title.append(el('span', library.length))
  const picker = el('input')
  picker.type = 'file'
  picker.accept = '.txt,.json'
  picker.hidden = true
  picker.onchange = async () => {
    const file = picker.files?.[0]
    picker.value = ''
    if (!file) return
    try {
      if (file.size > maxFileBytes) throw Error('Choose a file up to 8 MB.')
      const groups = parseFile(file.name, await file.text())
      if (revision !== rev) return
      const review = (group: ImportGroup) => {
        const posts = unique(group.posts)
        return reviewPosts(home, posts, {
          name: group.name,
          reason:
            'Review the text before saving. Choose an existing corpus only if the samples belong together.',
          importing: true,
        })
      }
      if (groups.length === 1 && groups[0]) return await review(groups[0])
      page('Choose a sender', home)
      main.append(
        el(
          'p',
          'Only the selected sender’s samples will enter review. Check names and messages for duplicates.',
        ),
      )
      for (const group of groups)
        main.append(row({ name: group.name, samples: group.posts }, () => review(group)))
    } catch (error) {
      notice(messageOf(error))
    }
  }
  const tools = el('div', null, 'tools')
  tools.append(
    title,
    button('Import file', () => picker.click(), 'back'),
    picker,
  )
  main.append(
    card,
    feedback,
    el('small', 'TEXT SAMPLE'),
    area,
    actions,
    el('p', 'Select text and right-click → NanoSig.'),
    tools,
  )
  if (!library.length) {
    const empty = el('div', null, 'empty')
    empty.append(
      el('strong', 'Your library is empty'),
      el('p', 'Add a sample or collect posts to create your first corpus.'),
    )
    main.append(empty)
  }
  for (const c of library) main.append(row(c, () => detail(c)))
}

async function detail(c: Corpus) {
  page(c.name, home)
  const actions = el('div', null, 'actions')
  actions.append(
    button(
      'Match library',
      async () => {
        const others = (await read()).filter((item) => item.id !== c.id)
        if (!others.length) return notice('Add another corpus to compare.')
        showScores({ addSample, text: '', library: others, back: () => detail(c), from: c })
      },
      'primary',
    ),
    button('Export JSON', () => exportCorpus(c)),
  )
  main.append(
    el('p', count(c.samples.length)),
    actions,
    button(
      'Delete corpus',
      async () => {
        if (!confirm('Delete this corpus and all its samples?')) return
        await update((lib) => {
          const i = lib.findIndex((item) => item.id === c.id)
          if (i >= 0) lib.splice(i, 1)
        })
        await home()
      },
      'danger',
    ),
  )
  for (const s of c.samples) {
    const item = el('article', s.text)
    item.append(
      button(
        'Remove',
        async () => {
          if (!confirm('Remove this sample? An empty corpus will be deleted.')) return
          const next = await update((lib) => {
            const current = lib.find((item) => item.id === c.id)
            if (!current) return
            current.samples = current.samples.filter((sample) => sample.id !== s.id)
            if (current.samples.length) return current
            lib.splice(lib.indexOf(current), 1)
          })
          next ? detail(next) : home()
        },
        'danger',
      ),
    )
    main.append(item)
  }
}
async function compareView(value: string, sourceId = '') {
  const rev = page('Compare with', home)
  const library = await read()
  if (rev !== revision) return
  if (!library.length) {
    main.append(el('p', 'Save a reference corpus before comparing samples.'))
    if (value)
      main.append(button('Add this sample', () => reviewPosts(home, [{ text: value }]), 'primary'))
    else main.append(button('Collect or add samples', home, 'primary'))
    return
  }
  const source = el('select')
  source.setAttribute('aria-label', 'Compare from')
  source.add(new Option('Writing sample', ''))
  if (library.length > 1) {
    for (const c of library) source.add(new Option(c.name, c.id))
    source.value = sourceId
  }
  const input = el('textarea')
  input.value = value
  input.placeholder = 'Paste a writing sample…'
  input.setAttribute('aria-label', 'Writing sample')
  const hint = el('p')
  const useSelection = button('Use page selection', async () => {
    const tab = await active()
    if (tab?.id == null) return notice('Open a page first.')
    const [frame] = await chrome.scripting
      .executeScript({
        target: { tabId: tab.id },
        args: [maxSample],
        func: (limit: number) => {
          const text = window.getSelection()?.toString() ?? ''
          return text.length > limit ? { tooLong: true } : text.trim()
        },
      })
      .catch(() => [])
    if (typeof frame?.result === 'object') return notice(sampleError)
    if (!frame?.result) {
      hint.textContent =
        'Highlight text on the page and right-click → NanoSig → Compare with…, or paste it above.'
      return
    }
    checkSample(frame.result)
    input.value = frame.result
    hint.textContent = ''
  })
  const targets = el('div')
  function refreshTargets() {
    const from = library.find((c) => c.id === source.value)
    input.hidden = useSelection.hidden = !!from
    hint.textContent = from ? count(from.samples.length) : 'Enter text, then choose a corpus below.'
    targets.replaceChildren()
    for (const c of library) {
      if (from === c) continue
      targets.append(
        row(c, () => {
          if (!from) checkSample(input.value)
          const text = from ? '' : input.value.trim()
          if (!from && !text) {
            hint.textContent = 'Paste text or use a page selection first.'
            input.focus()
            return
          }
          showScores({
            addSample,
            text,
            library: [c],
            back: () => compareView(text, source.value),
            from,
            group: library,
          })
        }),
      )
    }
  }
  source.onchange = refreshTargets
  refreshTargets()
  source.hidden = library.length < 2
  main.append(
    el('small', 'SOURCE'),
    source,
    input,
    useSelection,
    hint,
    el('small', 'CHOOSE A REFERENCE'),
    targets,
  )
}

async function route(action: PanelAction, value: string) {
  checkSample(value)
  const text = value.trim()
  if (action === 'compare') return compareView(text)
  if (!text) return notice('Select or paste some text first.')
  if (action === 'add') return reviewPosts(home, [{ text }])
  const rev = page('Library matches', home)
  const library = await read()
  if (rev !== revision) return
  main.append(el('blockquote', text))
  if (!library.length) {
    main.append(
      el('p', 'Create a reference corpus first.'),
      button('Add this sample', () => reviewPosts(home, [{ text }]), 'primary'),
    )
  } else showScores({ addSample, text, library, back: home })
}

requiredElement('#home').onclick = home
const windowId = (await chrome.windows.getCurrent()).id
const key = 'request-' + windowId
let last: string | undefined
function isRequest(value: unknown): value is PanelRequest {
  if (!value || typeof value !== 'object') return false
  if (
    !('id' in value) ||
    typeof value.id !== 'string' ||
    !('time' in value) ||
    typeof value.time !== 'number'
  )
    return false
  if ('error' in value) return typeof value.error === 'string'
  if (!('text' in value) || typeof value.text !== 'string' || !('action' in value)) return false
  const { action } = value
  return action === 'home' || action === 'match' || action === 'compare' || action === 'add'
}
function accept(request: unknown) {
  if (!isRequest(request) || last === request.id) return
  last = request.id
  chrome.storage.session.remove(key)
  if (Date.now() - request.time > 60000) return home()
  function report(message: string) {
    if (!revision) home()
    notice(message)
  }
  if ('error' in request) return report(request.error)
  if (request.action === 'home') return home()
  return route(request.action, request.text).catch((error: unknown) => report(messageOf(error)))
}
chrome.storage.session.onChanged.addListener((changes) => accept(changes[key]?.newValue))
const initial = (await chrome.storage.session.get(key))[key]
if (!last) isRequest(initial) ? accept(initial) : home()
