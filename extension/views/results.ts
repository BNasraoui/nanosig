import { required } from '../errors.js'
import type { Corpus, Contrast, ScoreResult, ScoreRequest } from '../types.js'
import { button, count, el, page, main, revision, row, type Action } from './ui.js'
import { contextView } from './group.js'
import { mode } from '../engine.js'
import { platform, takeaway } from '../scoring/interpret.js'
import { runScore } from '../scoring/scoring-client.js'

function pairReadout(contrast: Contrast) {
  const { baseline, sizes, shared } = contrast
  const amount = sizes[0] === sizes[1] ? sizes[0] + ' posts each' : sizes.join(' and ') + ' posts'
  const [title, reason] = takeaway(contrast)
  const card = el('section', null, 'takeaway pair-result')
  card.setAttribute('aria-live', 'polite')
  card.append(el('small', mode + ' · ' + amount), el('h2', title))
  if (baseline) {
    const name = baseline.site === 'x' ? 'X' : 'Reddit'
    const line = el('p', null, 'comparison-count')
    const band = baseline.lower
      ? baseline.lower + '–' + baseline.upper + '%'
      : 'Under ' + baseline.upper + '%'
    line.append(
      el('strong', band),
      document.createTextNode(
        ' of similar-topic ' + name + ' pairs scored at least this high in our sample.',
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

interface Comparison {
  addSample: (text: string) => Promise<void>
  text: string
  library: Corpus[]
  back: Action
  from?: Corpus | undefined
  group?: Corpus[]
}

export function showScores(options: Comparison) {
  const { addSample, text, library, back, from, group = library } = options
  const reference = required(library[0])
  const query = from ? from.samples.map((s) => s.text) : [text]
  const pair = library.length === 1
  const savedPair = pair && from
  const rev = page(savedPair ? 'Compare writing' : pair ? reference.name : 'Library matches', back)
  const busy = el('p', 'Comparing locally…')
  if (savedPair && from) {
    const heading = el('blockquote', null, 'pair-heading')
    for (const c of [from, reference]) {
      const item = el('div')
      item.append(el('strong', c.name), el('span', count(c.samples.length)))
      heading.append(item)
    }
    main.append(heading)
  } else main.append(el('blockquote', from ? from.name + ' · ' + count(query.length) : text))
  main.append(busy)
  function show(result: ScoreResult) {
    const contrast = result.kind === 'pair' ? result.contrast : undefined
    const typicality = result.kind === 'typicality' ? result.typicality : undefined
    if (rev !== revision) return
    busy.remove()
    const texts = new Set(query)
    const duplicates = library.filter((c) => c.samples.some((s) => texts.has(s.text)))
    if (duplicates.length && !contrast)
      main.append(
        el(
          'p',
          'Exact sample already in ' + duplicates.map((c) => c.name).join(', ') + '.',
          'warn',
        ),
      )
    if (result.kind === 'ranking') {
      renderRanking(result.scores)
    } else {
      if (!from)
        main.append(el('small', 'REFERENCE  /  ' + count(reference.samples.length).toUpperCase()))
      if (contrast && from) {
        const others = group.filter((c) => c.id !== from.id && c.id !== reference.id)
        main.append(pairReadout(contrast))
        if (others.some((c) => c.samples.length >= 10)) {
          main.append(
            button(
              'Compare with others',
              () => {
                const next = page('Your library', () => showScores(options))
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
      } else if (result.kind === 'insufficient') {
        const { info } = result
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
    }
    if (pair && contrast)
      main.append(el('p', 'Similar writing can’t establish who wrote it.', 'caption'))
    if (!from) main.append(button('＋ Add to corpus', () => addSample(text)))
  }
  function renderRanking(scores: readonly number[]) {
    const sorted = library
      .map((c, i) => ({ c, value: required(scores[i]) }))
      .sort((a, b) => b.value - a.value)
    const top = required(sorted[0])
    const ties = sorted.filter((r) => r.value === top.value).length
    const intro = el('section', null, 'takeaway')
    intro.append(
      el('small', mode),
      el('h2', ties > 1 ? ties + ' collections tied for first' : top.c.name + ' came closest'),
      el(
        'p',
        from
          ? 'Ranked using all distinct samples per collection. Open a pair to see whether the result holds up with different posts.'
          : 'Even a weak match can come first. Open a collection to see whether this text fits its other samples.',
      ),
    )
    main.append(intro, el('small', 'RANKED BY SIMILARITY', 'rank-label'))
    let rank = 1
    sorted.forEach(({ c, value }, i) => {
      if (i && value !== sorted[i - 1]?.value) rank = i + 1
      main.append(
        row(
          c,
          () =>
            showScores({
              ...options,
              library: [c],
              back: () => showScores(options),
              group: library,
            }),
          '#' + rank,
        ),
      )
    })
  }
  const request: ScoreRequest = !pair
    ? { kind: 'ranking', library, query, ...(from && { sourceId: from.id }) }
    : from
      ? { kind: 'pair', library, query, sourceId: from.id, site: platform(from, reference) }
      : { kind: 'typicality', library, query }
  runScore(request, show, (message) => {
    busy.textContent = message
  })
}
