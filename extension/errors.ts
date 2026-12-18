export function required<T>(value: T | undefined): T {
  if (value === undefined) throw Error('Missing data in comparison.')
  return value
}

export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : 'Unable to complete this action.'
}
