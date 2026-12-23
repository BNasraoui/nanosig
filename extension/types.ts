import type { libraryContext } from './scoring/context.js'

export interface Sample {
  readonly text: string
  readonly source?: string
}

export interface Corpus {
  readonly id: string
  readonly name: string
  samples: (Sample & { readonly id: string })[]
}

export type Vector = Float32Array | Float64Array
export type Encoder = (posts: readonly string[]) => Vector
export type Site = 'reddit' | 'x' | null
export interface Backgrounds {
  readonly sizes: readonly number[]
  readonly tails: readonly number[]
  tables: Partial<Record<NonNullable<Site>, Record<string, number[]>>>
}

export interface Contrast {
  sizes: [number, number]
  baseline?: { site: NonNullable<Site>; lower: number; upper: number; rare: boolean }
  shared?: number
  separate?: boolean
  repetitive?: boolean
}

export type PanelAction = 'home' | 'add' | 'compare' | 'match'
export type PanelRequest = { id: string; time: number } & (
  { action: PanelAction; text: string } | { error: string }
)

export interface ScoreInput {
  readonly query: readonly string[]
  readonly sourceId?: string
  readonly library: readonly Corpus[]
}

export type ScoreRequest = ScoreInput &
  (
    | { readonly kind: 'context' }
    | { readonly kind: 'ranking' }
    | { readonly kind: 'typicality' }
    | { readonly kind: 'pair'; readonly site: Site }
  )

type PairInfo = { counts: [number, number] }
export type ScoreResult =
  | { kind: 'context'; context: ReturnType<typeof libraryContext> }
  | { kind: 'ranking'; scores: readonly number[] }
  | {
      kind: 'typicality'
      typicality: { below: number; tied: number; references: number; shared: boolean } | null
    }
  | { kind: 'insufficient'; info: PairInfo }
  | { kind: 'pair'; info: PairInfo; contrast: Contrast }

export type ScoreResponse = ScoreResult | { kind: 'error'; error: string }
