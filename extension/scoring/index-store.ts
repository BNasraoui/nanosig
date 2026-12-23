import { encoder } from '../engine.js'
import { read } from '../library.js'
import { checkSample, maxReview, maxText } from '../limits.js'
import type { Corpus } from '../types.js'
import { prepare } from './context.js'
import { buildIndex, sameTexts, type Fingerprint, type PostIndex } from './post-index.js'

// Only the background service worker writes. Scoring workers can read a
// fingerprint without copying all individual vectors for a library ranking.
interface Entry extends Fingerprint {
  id: string
  version: string
}

function result<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

async function open() {
  const request = indexedDB.open('nanosig-index', 1)
  request.onupgradeneeded = () => {
    request.result.createObjectStore('collections', { keyPath: 'id' })
    request.result.createObjectStore('posts')
  }
  return result(request)
}

function write(db: IDBDatabase, id: string, index?: PostIndex & { version: string }) {
  const tx = db.transaction(['collections', 'posts'], 'readwrite')
  if (index) {
    const { posts, ...entry } = index
    tx.objectStore('collections').put({ id, ...entry })
    tx.objectStore('posts').put(posts, id)
  } else {
    tx.objectStore('collections').delete(id)
    tx.objectStore('posts').delete(id)
  }
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve()
    tx.onabort = () => reject(tx.error)
  })
}

function indexTexts({ samples }: Corpus) {
  if (samples.length > maxReview) return []
  let length = 0
  for (const { text } of samples) {
    checkSample(text)
    length += text.length
    if (length > maxText) return []
  }
  return prepare(samples.map((s) => s.text))
}

async function refresh(
  db: IDBDatabase,
  corpus: Corpus,
  model: Awaited<ReturnType<typeof encoder>> | undefined,
  old: Entry | undefined,
) {
  const { id } = corpus
  const texts = model?.post ? indexTexts(corpus) : []
  if (!model?.post || !texts.length) {
    if (old) await write(db, id)
    return
  }
  let previous: PostIndex | undefined
  if (old?.version === model.version) {
    if (sameTexts(old.texts, texts)) return
    const posts: Float32Array[] | undefined = await result(
      db.transaction('posts').objectStore('posts').get(id),
    )
    if (posts) previous = { ...old, posts }
  }
  await write(db, id, { ...buildIndex(texts, model.post, previous), version: model.version })
}

export async function readIndexes(ids: string[], version: string, withPosts: boolean) {
  const indexes = new Map<string, Fingerprint | PostIndex>()
  const db = await open()
  try {
    const tx = db.transaction(['collections', 'posts'])
    await Promise.all(
      ids.map(async (id) => {
        const [entry, posts]: [Entry | undefined, Float32Array[] | undefined] = await Promise.all([
          result(tx.objectStore('collections').get(id)),
          withPosts ? result(tx.objectStore('posts').get(id)) : undefined,
        ])
        if (entry?.version !== version || entry.vector.length !== 256) return
        if (!withPosts) indexes.set(id, entry)
        else if (posts?.length === entry.texts.length && posts.every((v) => v.length === 256))
          indexes.set(id, { ...entry, posts })
      }),
    )
    return indexes
  } finally {
    db.close()
  }
}

// Read the latest library *inside* the lock. Rapid edits in different panels
// must never let an older rebuild restore a deleted sample.
export function refreshIndexes() {
  return navigator.locks.request('nanosig-index', async () => {
    const library = await read()
    const db = await open()
    try {
      const entries: Entry[] = await result(
        db.transaction('collections').objectStore('collections').getAll(),
      )
      const saved = new Map(entries.map((entry) => [entry.id, entry]))
      const ids = new Set(library.map((c) => c.id))
      for (const id of saved.keys()) if (!ids.has(id)) await write(db, id)
      if (!library.length) return

      const model = await encoder().catch(() => undefined)
      for (const corpus of library) {
        const old = saved.get(corpus.id)
        try {
          await refresh(db, corpus, model, old)
        } catch {
          // An unindexable collection or quota failure must not leave old
          // samples behind or prevent other collections from being updated.
          if (old) await write(db, corpus.id)
        }
      }
    } finally {
      db.close()
    }
  })
}
