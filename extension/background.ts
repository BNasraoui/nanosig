import { checkSample } from './limits.js'
import type { PanelAction, PanelRequest } from './types.js'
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
