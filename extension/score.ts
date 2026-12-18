import type { ScoreInput, ScoreRequest, Site } from './types.js'
import { messageOf } from './errors.js'
import { encoder } from './engine.js'
import { evaluate } from './scoring/evaluate.js'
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

onmessage = async ({ data }: MessageEvent<ScoreRequest | LegacyRequest>) => {
  try {
    const request = 'kind' in data ? data : upgrade(data)
    checkJob(request.query, request.library)
    const result = evaluate(await encoder(), request)
    if ('kind' in data) return postMessage(result)
    const { kind: _kind, ...legacy } = result
    postMessage(legacy)
  } catch (error) {
    postMessage({ kind: 'error', error: messageOf(error) })
  }
}
