export function detect(url) {
  if (!/^https:\/\/(?:(?:www|old|new)\.)?reddit\.com$/.test(url.origin)) return
  const path = url.pathname.match(/^\/user\/([\w-]+)\/comments\/?$/i)
  if (path) return 'Reddit / u/' + path[1]
}

export function collect(expectedURL, name) {
  if (location.href !== expectedURL) throw Error('Page changed.')
  const user = name.split('/').pop().toLowerCase()
  const posts = []
  for (const row of document.querySelectorAll('shreddit-comment, .thing.comment')) {
    const author = row.getAttribute('author') || row.dataset.author
    if (author?.toLowerCase() !== user) continue
    const id = (row.dataset.fullname || row.getAttribute('thingid') || row.id).replace(/^t1_/, '')
    if (!/^[a-z0-9]+$/i.test(id)) continue
    const body = row.querySelector(':scope > [slot="comment"], :scope > .entry .usertext-body .md')
    if (!body || body.closest('shreddit-comment, .thing.comment') !== row) continue
    const copy = body.cloneNode(true)
    for (const el of copy.querySelectorAll(
      'blockquote, pre, script, style, button, shreddit-comment, .thing',
    ))
      el.remove()
    for (const el of copy.querySelectorAll('p, li, br')) el.before('\n')
    const text = copy.textContent.trim()
    if (text && !['[removed]', '[deleted]'].includes(text)) posts.push({ id, text })
  }
  return {
    posts,
    emptyReason: 'No matching comments on this page. Try the profile’s Comments tab or import a file.',
  }
}
