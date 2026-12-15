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

function openPanel(tab, action, text = '') {
  const windowId = tab.windowId
  const opening = chrome.sidePanel.open({ windowId })
  return Promise.all([
    opening,
    chrome.storage.session.set({
      ['request-' + windowId]: { action, text, time: Date.now(), id: crypto.randomUUID() },
    }),
  ])
}
chrome.action.onClicked.addListener((tab) => openPanel(tab, 'home'))
chrome.contextMenus.onClicked.addListener((info, tab) =>
  openPanel(tab, info.menuItemId, info.selectionText),
)
