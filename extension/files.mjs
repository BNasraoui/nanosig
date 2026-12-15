// File parsing stays in the extension. Sender IDs only group lines during review.
export function parseFile(name, raw) {
  const title =
    name
      .replace(/\.[^.]+$/, '')
      .trim()
      .slice(0, 80) || 'Imported'
  const groups = new Map()
  function add(key, label, text) {
    if (typeof text !== 'string' || !text.trim()) return
    if (!groups.has(key)) groups.set(key, { name: label.slice(0, 80), posts: [] })
    groups.get(key).posts.push({ text: text.trim() })
  }
  if (/\.txt$/i.test(name)) {
    for (const line of raw.split(/\r?\n/)) add('', title, line)
  } else {
    let doc
    try {
      doc = JSON.parse(raw.replace(/^\uFEFF/, ''))
    } catch {
      throw Error('Invalid JSON. Use an array of strings or a single chat export.')
    }
    if (Array.isArray(doc) || Array.isArray(doc?.samples)) {
      const label = typeof doc.name === 'string' && doc.name.trim() ? doc.name.trim() : title
      for (const s of doc.samples ?? doc) {
        const value = typeof s === 'string' ? s : s?.text
        if (typeof value !== 'string') throw Error('Expected a list of writing samples.')
        add('', label, value)
      }
    } else if (Array.isArray(doc?.messages)) {
      for (const m of doc.messages) {
        if (!m || m.forwarded_from || m.forwarded_from_id || m.via_bot || m.author?.isBot) continue
        if (m.author?.id && ['Default', 'Reply', 0, 19].includes(m.type)) {
          add(
            'd/' + m.author.id,
            'Discord / ' + (m.author.name || m.author.nickname || 'Sender'),
            m.content,
          )
        } else if (m.type === 'message' && m.from_id) {
          const text = Array.isArray(m.text)
            ? m.text.map((t) => (typeof t === 'string' ? t : (t?.text ?? ''))).join('')
            : m.text
          add('t/' + m.from_id, 'Telegram / ' + (m.from || 'Sender'), text)
        }
      }
    }
  }
  if (!groups.size)
    throw Error('No supported samples found. Choose TXT, a JSON sample list or one chat export.')
  const used = new Set()
  for (const group of groups.values()) {
    let i = 1
    const base = group.name.slice(0, 70)
    while (used.has(group.name.toLowerCase())) group.name = base + ' (' + ++i + ')'
    used.add(group.name.toLowerCase())
  }
  return [...groups.values()]
}

export function exportCorpus(corpus) {
  const data = JSON.stringify({ name: corpus.name, samples: corpus.samples.map((s) => s.text) }, null, 2)
  const url = URL.createObjectURL(new Blob([data], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = (corpus.name.replace(/[^a-zA-Z0-9_-]+/g, '_') || 'corpus') + '.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}
