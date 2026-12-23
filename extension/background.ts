import { checkSample } from './limits.js'
import type { PanelAction, PanelRequest } from './types.js'
import { refreshIndexes } from './scoring/index-store.js'

function reindex() {
  return refreshIndexes().catch(() => {
    console.warn('Local index unavailable. Comparisons will use the saved samples.')
  })
}

chrome.storage.local.onChanged.addListener((changes) => {
  if (changes.library) void reindex()
})
chrome.runtime.onStartup.addListener(reindex)
import { messageOf } from './errors.js'

chrome.runtime.onInstalled.addListener(async () => {
  await chrome.storage.local.setAccessLevel({ accessLevel: 'TRUSTED_CONTEXTS' })
  await chrome.contextMenus.removeAll()
  for (const [id, title] of Object.entries({
    match: 'Match against library',
    compare: 'Compare with…',
    add: 'Add to corpus…',
  }))
    chrome.contextMenus.create({ id, title, contexts: ['selection'] })
  await reindex()
})

function openPanel(tab: chrome.tabs.Tab, action: PanelAction, text = '') {
  const windowId = tab.windowId
  const opening = chrome.sidePanel.open({ windowId })
  const meta = { time: Date.now(), id: crypto.randomUUID() }
  let request: PanelRequest
  try {
    checkSample(text)
    request = { ...meta, action, text }
  } catch (error) {
    request = { ...meta, error: messageOf(error) }
  }
  return Promise.all([opening, chrome.storage.session.set({ ['request-' + windowId]: request })])
}
chrome.action.onClicked.addListener((tab) => openPanel(tab, 'home'))
chrome.contextMenus.onClicked.addListener(({ menuItemId, selectionText }, tab) => {
  if (tab && (menuItemId === 'match' || menuItemId === 'compare' || menuItemId === 'add'))
    return openPanel(tab, menuItemId, selectionText)
})
