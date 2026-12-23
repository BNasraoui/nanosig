import type { ScoreInput, ScoreRequest, Site } from './types.js'
import { messageOf } from './errors.js'
import { encoder } from './engine.js'
import { evaluate } from './scoring/evaluate.js'
import { evaluateIndexed } from './scoring/post-index.js'
import { readIndexes } from './scoring/index-store.js'
import { checkJob } from './limits.js'

// Older panels used either a single text field or an untagged query.
type LegacyRequest = (ScoreInput | (Pick<ScoreInput, 'library'> & { text: string })) & {
  contextRequest?: boolean
  sourceName?: string
  site?: Site
}

function upgrade(data: LegacyRequest): ScoreRequest {
  const { library } = data
  const query = 'query' in data ? data.query : [data.text]
  if (data.contextRequest) return { kind: 'context', query, library }
  if (library.length > 1) return { kind: 'ranking', query, library }
  if (data.sourceName) return { kind: 'pair', query, library, site: data.site ?? null }
  return { kind: 'typicality', query, library }
}

// Keep only the model warm. Read the saved indexes afresh for every job.
let engine: ReturnType<typeof encoder> | undefined
onmessage = async ({ data }: MessageEvent<ScoreRequest | LegacyRequest>) => {
  try {
    const request = 'kind' in data ? data : upgrade(data)
    checkJob(request.query, request.library)
    const model = await (engine ??= encoder())
    const ids = request.library.map((c) => c.id).filter(Boolean)
    if (request.sourceId) ids.push(request.sourceId)
    const result = model.post
      ? evaluateIndexed(
          request,
          model.post,
          await readIndexes(ids, model.version, request.kind !== 'ranking').catch(() => new Map()),
        )
      : evaluate(model, request)
    if ('kind' in data) return postMessage(result)
    const { kind: _kind, ...legacy } = result
    postMessage(legacy)
  } catch (error) {
    postMessage({ kind: 'error', error: messageOf(error) })
  }
}
