import { stopScoring } from '../scoring/scoring-client.js'
import { messageOf } from '../errors.js'
import type { Sample } from '../types.js'

export type Action = () => void | Promise<void>
export function requiredElement(selector: string) {
  const node = document.querySelector(selector)
  if (!(node instanceof HTMLElement)) throw Error(`Missing panel element: ${selector}`)
  return node
}

export const main = requiredElement('main')
const status = requiredElement('[role=status]')
export let revision = 0
let timer: number | undefined
let onLeave: Action | undefined
export function whenLeaving(cleanup: Action) {
  onLeave = cleanup
}
export const count = (n: number) => n + (n === 1 ? ' sample' : ' samples')
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  text?: string | number | null,
  cls?: string,
) {
  const node = document.createElement(tag)
  if (node instanceof HTMLTextAreaElement || node instanceof HTMLInputElement) {
    node.spellcheck = false
    node.autocomplete = 'off'
  }
  if (text != null) node.textContent = String(text)
  if (cls) node.className = cls
  return node
}
export function button(title: string, action: Action, cls = '') {
  const b = el('button', title, cls)
  b.onclick = async () => {
    b.disabled = true
    try {
      await action()
    } catch (err) {
      notice(messageOf(err))
    } finally {
      b.disabled = false
    }
  }
  return b
}
export function notice(message: string) {
  clearTimeout(timer)
  status.textContent = message
  timer = window.setTimeout(() => (status.textContent = ''), 4500)
}
export function page(...args: [] | [title: string, back: Action]) {
  onLeave?.()
  onLeave = undefined
  stopScoring()
  main.replaceChildren()
  status.textContent = ''
  window.scrollTo(0, 0)
  if (args.length) main.append(button('←  Back', args[1], 'back'), el('h1', args[0]))
  return ++revision
}
export function wave() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('viewBox', '0 0 140 100')
  svg.setAttribute('aria-hidden', 'true')
  for (let i = 0; i < 21; i++) {
    const line = document.createElementNS(svg.namespaceURI, 'path')
    line.setAttribute(
      'd',
      'M0 50 C45 ' +
        (50 + i) +
        ' 34 ' +
        (5 + i * 4) +
        ' 65 50 S92 ' +
        (i * 5 - 20) +
        ' 140 ' +
        (25 + i * 3),
    )
    svg.append(line)
  }
  return svg
}
export async function active() {
  return (await chrome.tabs.query({ active: true, currentWindow: true }))[0]
}
export function row(c: { name: string; samples: Sample[] }, action: Action, prefix = '') {
  const b = button('', action, 'row')
  b.append(
    el('b', prefix || c.name.charAt(0).toUpperCase()),
    el('strong', c.name),
    el('span', count(c.samples.length)),
    el('span', '›'),
  )
  return b
}
