import { mode } from './engine.mjs'
import { platform, takeaway, overlapPercent } from './interpret.mjs'
import { parseFile, exportCorpus } from './files.mjs'
import { collectBatch } from './collect.mjs'
import { profileFor, scan } from './adapters/index.mjs'
import { read, update, unique } from './library.mjs'

const main = document.querySelector('main')
const status = document.querySelector('[role=status]')
let revision = 0,
  worker,
  timer,
  refreshCard,
  collecting
const count = (n) => n + (n === 1 ? ' sample' : ' samples')
function el(tag, text, cls) {
  const node = document.createElement(tag)
  if (text != null) node.textContent = text
  if (cls) node.className = cls
  return node
}
function button(title, action, cls = '') {
  const b = el('button', title, cls)
  b.onclick = async () => {
    b.disabled = true
    try {
      await action()
    } catch (err) {
      notice(err.message)
    } finally {
      b.disabled = false
    }
  }
  return b
}
function notice(message) {
  clearTimeout(timer)
  status.textContent = message
  timer = setTimeout(() => (status.textContent = ''), 4500)
}
function page(title, back = home) {
  collecting?.abort()
  collecting = null
  refreshCard = null
  worker?.terminate()
  main.replaceChildren()
  status.textContent = ''
  window.scrollTo(0, 0)
  if (title) main.append(button('←  Back', back, 'back'), el('h1', title))
  return ++revision
}
function wave() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('viewBox', '0 0 140 100')
  svg.setAttribute('aria-hidden', 'true')
  for (let i = 0; i < 21; i++) {
    const line = document.createElementNS(svg.namespaceURI, 'path')
    line.setAttribute(
      'd',
      'M0 50 C45 ' +
        (50 + i) +
        ' 34 ' +
        (5 + i * 4) +
        ' 65 50 S92 ' +
        (i * 5 - 20) +
        ' 140 ' +
        (25 + i * 3),
    )
    svg.append(line)
  }
  return svg
}
async function active() {
  return (await chrome.tabs.query({ active: true, currentWindow: true }))[0]
}
async function home() {
  const rev = page()
  const [tab, library] = await Promise.all([active(), read()])
  if (revision !== rev) return
  const profile = profileFor(tab)
  const card = el('section', null, 'hero')
  const feedback = el('p', '', 'warn')
  feedback.setAttribute('role', 'status')
  feedback.hidden = true
  function renderCard(profile) {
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
          saveView(unique(posts), current.name)
        },
        'accent',
      ),
    )
    if (profile?.adapter.scroll) controls.append(button('Auto-collect', () => setup(profile)))
  }
  renderCard(profile)
  refreshCard = async () => {
    const current = await active()
    if (revision === rev) renderCard(profileFor(current))
  }
  const area = el('textarea')
  area.placeholder = 'Paste a writing sample…'
  area.setAttribute('aria-label', 'Writing sample')
  const actions = el('div', null, 'actions')
  for (const [id, label] of [
    ['match', 'Match'],
    ['compare', 'Compare'],
    ['add', '＋ Add'],
  ]) {
    actions.append(button(label, () => route(id, area.value), id === 'match' ? 'primary' : ''))
  }
  const title = el('h2', 'Library')
  title.append(el('span', library.length))
  const picker = el('input')
  picker.type = 'file'
  picker.accept = '.txt,.json'
  picker.hidden = true
  picker.onchange = async () => {
    const file = picker.files[0]
    picker.value = ''
    if (!file) return
    try {
      if (file.size > 8000000) throw Error('Choose a file smaller than 8 MB.')
      const groups = parseFile(file.name, await file.text())
      if (revision !== rev) return
      const review = (group) => {
        const posts = unique(group.posts)
        if (posts.length > 2000) throw Error('Split this file into batches of up to 2,000 samples.')
        return saveView(
          posts,
          group.name,
          'Review the text before saving. Choose an existing corpus only if the samples belong together.',
          true,
        )
      }
      if (groups.length === 1) return await review(groups[0])
      page('Choose a sender')
      main.append(
        el(
          'p',
          'Only the selected sender’s samples will enter review. Check names and messages for duplicates.',
        ),
      )
      for (const group of groups)
        main.append(row({ name: group.name, samples: group.posts }, () => review(group)))
    } catch (error) {
      notice(error.message)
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

function row(c, action, prefix = '') {
  const b = button('', action, 'row')
  b.append(
    el('b', prefix || c.name.charAt(0).toUpperCase()),
    el('strong', c.name),
    el('span', count(c.samples.length)),
    el('span', '›'),
  )
  return b
}
async function detail(c) {
  page(c.name)
  const actions = el('div', null, 'actions')
  actions.append(
    button(
      'Match library',
      async () => {
        const others = (await read()).filter((item) => item.id !== c.id)
        if (!others.length) return notice('Add another corpus to compare.')
        score('', others, () => detail(c), c)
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
async function setup(profile) {
  const rev = page('Auto-collect')
  const library = await read()
  if (revision !== rev) return
  const existing =
    library.find((c) => c.name.toLowerCase() === profile.name.toLowerCase())?.samples ?? []
  const target = el('input')
  target.type = 'number'
  target.min = 1
  target.max = 500
  target.value = 50
  target.required = true
  target.setAttribute('aria-label', 'New samples')
  const start = button(
    'Start scrolling',
    async () => {
      if (!target.reportValidity()) return
      const goal = target.valueAsNumber
      const controller = new AbortController()
      collecting = controller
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
      const { posts, reason } = await collectBatch(profile, existing, goal, controller.signal, (n) => {
        meter.value = n
        counter.textContent = n + ' / ' + goal
      })
      if (revision !== rev) return
      collecting = null
      if (posts.length) return saveView(posts, profile.name, reason)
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

async function saveView(posts, name = '', reason = '', importing = false) {
  const rev = page(importing ? 'Review import' : name ? 'Review posts' : 'Add to corpus')
  const library = await read()
  if (rev !== revision) return
  const select = el('select')
  select.setAttribute('aria-label', 'Destination corpus')
  select.add(new Option('New corpus…', ''))
  for (const c of library) select.add(new Option(c.name, c.id))
  const key = (value) => value.trim().toLowerCase()
  select.value = importing ? '' : (library.find((c) => key(c.name) === key(name))?.id ?? '')
  const input = el('input')
  input.placeholder = 'Corpus name'
  input.maxLength = 80
  input.setAttribute('aria-label', 'Corpus name')
  input.value = name
  const list = el('div')
  const checked = new Set()
  const all = button(
    '',
    () => {
      const boxes = [...list.querySelectorAll('input')]
      const mark = checked.size !== boxes.length
      for (const box of boxes) {
        box.checked = mark
        box.onchange()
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
  select.onchange = () => {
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
  select.onchange()
  if (reason) main.append(el('p', reason))
  main.append(el('small', 'DESTINATION'), select, input, summary, save, all, list)
}

async function compareView(value, sourceId = '') {
  const rev = page('Compare with')
  const library = await read()
  if (rev !== revision) return
  if (!library.length) {
    main.append(el('p', 'Save a reference corpus before comparing samples.'))
    if (value) main.append(button('Add this sample', () => saveView([{ text: value }]), 'primary'))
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
    const [frame] = await chrome.scripting
      .executeScript({
        target: { tabId: tab.id },
        func: () => window.getSelection()?.toString().trim(),
      })
      .catch(() => [])
    if (!frame?.result) {
      hint.textContent =
        'Highlight text on the page and right-click → NanoSig → Compare with…, or paste it above.'
      return
    }
    input.value = frame.result
    hint.textContent = ''
  })
  const targets = el('div')
  source.onchange = () => {
    const from = library.find((c) => c.id === source.value)
    input.hidden = useSelection.hidden = !!from
    hint.textContent = from ? count(from.samples.length) : 'Enter text, then choose a corpus below.'
    targets.replaceChildren()
    for (const c of library) {
      if (from === c) continue
      targets.append(
        row(c, () => {
          const text = input.value.trim()
          if (!from && !text) {
            hint.textContent = 'Paste text or use a page selection first.'
            input.focus()
            return
          }
          score(text, [c], () => compareView(text, source.value), from, library)
        }),
      )
    }
  }
  source.onchange()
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

async function route(action, value) {
  const text = value.trim()
  if (action === 'compare') return compareView(text)
  if (!text) return notice('Select or paste some text first.')
  if (action === 'add') return saveView([{ text }])
  const rev = page('Library matches')
  const library = await read()
  if (rev !== revision) return
  main.append(el('blockquote', text))
  if (!library.length) {
    main.append(
      el('p', 'Create a reference corpus first.'),
      button('Add this sample', () => saveView([{ text }]), 'primary'),
    )
  } else score(text, library, home)
}

function contextView(source, target, others, rev) {
  const box = el('section', null, 'context')
  const summary = el('div')
  summary.setAttribute('aria-live', 'polite')
  box.append(summary)
  const eligible = others.filter((c) => c.samples.length >= 10)
  const options = el('details')
  options.append(
    el('summary', 'Choose comparison group'),
    el('p', 'Choose up to 9 other collections on a similar topic.'),
  )
  const boxes = eligible.map((c) => {
    const label = el('label'),
      check = el('input')
    check.type = 'checkbox'
    check.checked = eligible.length <= 9
    label.append(check, el('span', c.name + ' · ' + count(c.samples.length)))
    options.append(label)
    return check
  })
  const run = button('Update comparison', compare, 'primary wide')
  const hint = el('p')
  function refresh() {
    const n = boxes.filter((c) => c.checked).length
    run.disabled = n < 1 || n > 9
    hint.textContent = n + ' selected' + (run.disabled ? ' · Choose 1–9' : '')
  }
  for (const check of boxes) check.onchange = refresh
  refresh()
  options.append(hint, run)
  box.append(options)
  if (others.length > eligible.length)
    box.append(el('p', others.length - eligible.length + ' skipped with fewer than 10 samples.'))
  function compare() {
    const selected = eligible.filter((_, i) => boxes[i].checked)
    if (!selected.length || selected.length > 9) return
    options.open = false
    summary.replaceChildren(el('p', 'Checking different samples locally…'))
    worker?.terminate()
    const job = (worker = new Worker('./score.mjs?v=' + chrome.runtime.getManifest().version, {
      type: 'module',
    }))
    function fail(message) {
      job.terminate()
      if (rev !== revision || worker !== job) return
      summary.replaceChildren(el('p', message, 'warn'))
      options.open = true
    }
    job.onerror = () => fail('Unable to run this comparison.')
    job.onmessage = ({ data: { context, error } }) => {
      if (rev !== revision || worker !== job) return
      if (error) return fail(error)
      job.terminate()
      const { rows, draws, ties } = context
      const first = rows[0].first
      summary.replaceChildren(
        el('h2', 'Closest to ' + source.name),
        el(
          'p',
          draws === 1
            ? 'Only one set of 10 posts each was available.'
            : target.name +
                ' came closest in ' +
                first +
                ' of ' +
                draws +
                ' rounds using 10 posts per collection.',
        ),
      )
      for (const r of [...rows].sort((a, b) => b.first - a.first)) {
        const line = el('div', null, 'standing')
        const bar = el('span', null, 'track')
        const ink = el('span')
        ink.style.width = (100 * r.first) / draws + '%'
        bar.append(ink)
        line.append(
          el(r === rows[0] ? 'strong' : 'span', r.name),
          bar,
          el('code', r.first + ' / ' + draws),
        )
        summary.append(line)
      }
      if (ties) summary.append(el('p', ties + ' tied for first. Ties give no one a win.'))
      summary.append(
        el('p', 'The same posts can appear in several rounds. Even a weak match can come first.'),
      )
    }
    job.postMessage({
      contextRequest: true,
      query: source.samples.map((s) => s.text),
      library: [target, ...selected],
    })
  }
  if (eligible.length <= 9) compare()
  else {
    summary.append(el('strong', 'Compare with your library'))
    options.open = true
  }
  return box
}

function pairReadout(contrast) {
  const { baseline, size, shared } = contrast
  const [title, reason] = takeaway(contrast)
  const card = el('section', null, 'takeaway pair-result')
  card.setAttribute('aria-live', 'polite')
  card.append(el('small', mode + ' · ' + size + ' posts each'), el('h2', title))
  if (baseline) {
    const name =
      baseline.site === 'x'
        ? 'historical Twitter (data science)'
        : 'Reddit (books, Fitness and buildapc)'
    const line = el('p', null, 'comparison-count')
    line.append(
      el('strong', overlapPercent(baseline.tail, baseline.total)),
      document.createTextNode(
        ' of different-account pairs scored at least this high in our ' + name + ' sample.',
      ),
    )
    card.append(line)
  }
  card.append(el('p', reason))
  if (shared)
    card.append(
      el('p', 'Excluded ' + shared + ' shared ' + (shared === 1 ? 'post.' : 'posts.'), 'omitted'),
    )
  return card
}

function score(text, library, back, from, group = library) {
  const query = from ? from.samples.map((s) => s.text) : [text]
  const pair = library.length === 1
  const savedPair = pair && from
  const rev = page(savedPair ? 'Compare writing' : pair ? library[0].name : 'Library matches', back)
  const busy = el('p', 'Comparing locally…')
  if (savedPair) {
    const heading = el('blockquote', null, 'pair-heading')
    for (const c of [from, library[0]]) {
      const item = el('div')
      item.append(el('strong', c.name), el('span', count(c.samples.length)))
      heading.append(item)
    }
    main.append(heading)
  } else main.append(el('blockquote', from ? from.name + ' · ' + count(query.length) : text))
  main.append(busy)
  worker = new Worker('./score.mjs?v=' + chrome.runtime.getManifest().version, { type: 'module' })
  worker.onerror = () => {
    busy.textContent = 'Unable to load the local engine.'
  }
  worker.onmessage = ({ data: { scores, contrast, typicality, info, error } }) => {
    if (rev !== revision) return
    worker.terminate()
    if (error) {
      busy.textContent = error
      return
    }
    busy.remove()
    const texts = new Set(query)
    const duplicates = library.filter((c) => c.samples.some((s) => texts.has(s.text)))
    if (duplicates.length && !contrast)
      main.append(
        el('p', 'Exact sample already in ' + duplicates.map((c) => c.name).join(', ') + '.', 'warn'),
      )
    if (pair) {
      const reference = library[0]
      if (!from)
        main.append(el('small', 'REFERENCE  /  ' + count(reference.samples.length).toUpperCase()))
      if (contrast) {
        const others = group.filter((c) => c.id !== from.id && c.id !== reference.id)
        main.append(pairReadout(contrast))
        if (others.some((c) => c.samples.length >= 10)) {
          main.append(
            button(
              'Compare with others',
              () => {
                const next = page('Your library', () => score(text, library, back, from, group))
                main.append(contextView(from, reference, others, next))
              },
              'wide',
            ),
          )
        }
      } else if (typicality) {
        const { below, references, tied, shared } = typicality
        const block = el('section', null, 'evidence')
        const higher = references - below - tied
        const title =
          below > references / 2
            ? 'Fits the collection'
            : higher > references / 2
              ? 'Less typical here'
              : 'No clear pattern'
        block.append(
          el('small', mode),
          el('h2', title),
          el(
            'p',
            'This sample resembles the group more closely than ' +
              below +
              ' of ' +
              references +
              ' saved samples do.' +
              (tied ? ' Another ' + tied + ' tied.' : '') +
              (shared ? ' We left out the exact copy.' : ''),
          ),
          el(
            'p',
            'A single sample can fit several collections. Compare more posts before drawing a conclusion.',
          ),
        )
        main.append(block)
      } else if (!from) {
        main.append(
          el(
            'p',
            'Too little writing to judge how well this fits. Save at least 10 other distinct samples in this collection.',
            'warn',
          ),
        )
      } else {
        main.append(
          el('h2', 'Not enough writing yet'),
          el(
            'p',
            'Each collection needs 10 different samples. After cleanup, ' +
              from.name +
              ' has ' +
              info.counts[0] +
              ' and ' +
              reference.name +
              ' has ' +
              info.counts[1] +
              '.',
            'warn',
          ),
        )
      }
    } else {
      const sorted = library.map((c, i) => ({ c, value: scores[i] })).sort((a, b) => b.value - a.value)
      const top = sorted[0]
      const ties = sorted.filter((r) => r.value === top.value).length
      const intro = el('section', null, 'takeaway')
      intro.append(
        el('small', mode),
        el('h2', ties > 1 ? ties + ' collections tied for first' : top.c.name + ' came closest'),
        el(
          'p',
          from
            ? 'Ranked using up to 100 distinct samples per collection. Open a pair to see whether the result holds up with different posts.'
            : 'Even a weak match can come first. Open a collection to see whether this text fits its other samples.',
        ),
      )
      main.append(intro, el('small', 'RANKED BY SIMILARITY', 'rank-label'))
      let rank = 1
      sorted.forEach(({ c, value }, i) => {
        if (i && value !== sorted[i - 1].value) rank = i + 1
        main.append(
          row(
            c,
            () => score(text, [c], () => score(text, library, back, from), from, library),
            '#' + rank,
          ),
        )
      })
    }
    if (pair && contrast)
      main.append(el('p', 'Similar writing can’t establish who wrote it.', 'caption'))
    if (!from) main.append(button('＋ Add to corpus', () => saveView([{ text }])))
  }
  worker.postMessage({
    library,
    query,
    sourceName: from?.name,
    site: savedPair ? platform(from, library[0]) : null,
  })
}

document.querySelector('#home').onclick = home
const windowId = (await chrome.windows.getCurrent()).id
chrome.tabs.onActivated.addListener((info) => {
  if (info.windowId === windowId) refreshCard?.()
})
chrome.tabs.onUpdated.addListener((_, change, tab) => {
  if (tab.windowId === windowId && tab.active && (change.url || change.status === 'complete'))
    refreshCard?.()
})
const key = 'request-' + windowId
let last
function accept(request) {
  if (!request || last === request.id) return
  last = request.id
  chrome.storage.session.remove(key)
  if (Date.now() - request.time > 60000 || request.action === 'home') return home()
  return route(request.action, request.text)
}
chrome.storage.session.onChanged.addListener((changes) => accept(changes[key]?.newValue))
const initial = (await chrome.storage.session.get(key))[key]
if (!last) initial ? accept(initial) : home()
