export function detect(url) {
  if (url.origin !== 'https://news.ycombinator.com' || url.pathname !== '/threads') return
  const id = url.searchParams.get('id')
  if (/^[\w-]+$/.test(id ?? '')) return 'HN / ' + id
}

export function collect(expectedURL, name) {
  if (location.href !== expectedURL) throw Error('Page changed.')
  const posts = []
  for (const row of document.querySelectorAll('tr.comtr')) {
    const author = row.querySelector('.comhead > a[href*="user?id="]')
    const body = row.querySelector('.commtext')
    if (
      !body ||
      !author ||
      author.origin !== location.origin ||
      author.pathname !== '/user' ||
      'HN / ' + new URL(author.href).searchParams.get('id') !== name ||
      'HN / ' + author.textContent.trim() !== name ||
      !/^\d+$/.test(row.id)
    )
      continue
    const copy = body.cloneNode(true)
    for (const el of copy.querySelectorAll('pre, blockquote, script, style')) el.remove()
    for (const el of copy.querySelectorAll('p, br')) el.before('\n')
    const text = copy.textContent
      .split('\n')
      .filter((s) => !s.trimStart().startsWith('>'))
      .join('\n')
      .trim()
    if (text && !['[deleted]', '[dead]'].includes(text)) posts.push({ id: row.id, text })
  }
  return { posts, emptyReason: 'No matching comments. Open a user’s threads page and scan again.' }
}
