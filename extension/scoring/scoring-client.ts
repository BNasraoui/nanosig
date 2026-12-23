import type { ScoreRequest, ScoreResponse, ScoreResult } from '../types.js'
import { messageOf } from '../errors.js'
import { checkJob } from '../limits.js'

// Each panel owns one comparison. Navigation and replacement cancel the old job.
let current: { worker: Worker; deadline: number } | undefined
let idle: { worker: Worker; expiry: number } | undefined

function release(worker: Worker) {
  worker.onmessage = null
  worker.onerror = null
  const expiry = window.setTimeout(() => {
    worker.terminate()
    idle = undefined
  }, 60_000)
  idle = { worker, expiry }
}

export function stopScoring() {
  if (!current) return
  clearTimeout(current.deadline)
  current.worker.terminate()
  current = undefined
}

export function runScore(
  request: ScoreRequest,
  success: (result: ScoreResult) => void,
  fail: (message: string) => void,
) {
  stopScoring()
  try {
    checkJob(request.query, request.library)
    const url = './score.js?v=' + chrome.runtime.getManifest().version
    const job = idle?.worker ?? new Worker(url, { type: 'module' })
    clearTimeout(idle?.expiry)
    idle = undefined
    function finish(data: ScoreResponse) {
      if (current?.worker !== job) return
      if (data.kind === 'error') {
        stopScoring()
        fail(data.error)
        return
      }
      clearTimeout(current.deadline)
      current = undefined
      release(job)
      success(data)
    }
    const deadline = window.setTimeout(() => {
      finish({ kind: 'error', error: 'Comparison timed out. Try smaller collections.' })
    }, 15_000)
    current = { worker: job, deadline }
    job.onerror = () => finish({ kind: 'error', error: 'Unable to load the local engine.' })
    job.onmessage = ({ data }: MessageEvent<ScoreResponse>) => finish(data)
    job.postMessage(request)
  } catch (error) {
    stopScoring()
    fail(messageOf(error))
  }
}
