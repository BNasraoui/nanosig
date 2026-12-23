import type { Corpus, ScoreRequest, ScoreResult } from '../types.js'
import { runScore } from '../scoring/scoring-client.js'
import { button, count, el, revision } from './ui.js'

export function contextView(source: Corpus, target: Corpus, others: Corpus[], rev: number) {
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
    const selected = eligible.filter((_, i) => boxes[i]?.checked)
    if (!selected.length || selected.length > 9) return
    options.open = false
    summary.replaceChildren(el('p', 'Checking different samples locally…'))
    function fail(message: string) {
      if (rev !== revision) return
      summary.replaceChildren(el('p', message, 'warn'))
      options.open = true
    }
    function show(result: ScoreResult) {
      if (result.kind !== 'context') return fail('Unexpected comparison result.')
      const { context } = result
      if (rev !== revision) return
      const { rows, draws, ties } = context
      if (!rows[0]) return fail('Missing comparison group.')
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
        const bar = el('progress', null, 'track')
        bar.max = draws
        bar.value = r.first
        bar.setAttribute('aria-hidden', 'true')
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
    const request: ScoreRequest = {
      kind: 'context',
      sourceId: source.id,
      query: source.samples.map((s) => s.text),
      library: [target, ...selected],
    }
    runScore(request, show, fail)
  }
  if (eligible.length <= 9) compare()
  else {
    summary.append(el('strong', 'Compare with your library'))
    options.open = true
  }
  return box
}
