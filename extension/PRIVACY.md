# NanoSig extension privacy

NanoSig compares writing locally. It has no account system, analytics, advertising, external scoring service or cloud sync.

## Data on your device

The extension reads text you select, paste, import or ask it to collect from a supported page. This can include personal information. Scanning uses the current page address to check which profile is open. Automatic collection scrolls that page. The website may load more posts through its normal network requests.

Saved collections include names, writing samples, internal IDs and available source identifiers. They stay in local extension storage until you remove them or uninstall the extension. The extension uses browser session storage to pass selected text and actions to the panel. It removes requests when the panel receives them. Unconsumed requests can remain until the browser session ends.

The model build also keeps an index of saved collections in the extension’s local IndexedDB. It contains cleaned sample text, numerical writing vectors and a collection fingerprint. A background task updates it after edits and removes entries for deleted samples and collections. Text used only for comparison is not added to the index. The panel keeps its scoring worker in memory for up to a minute between comparisons.

The extension does not transmit samples or results to the developer or third parties. Export creates a plain JSON file containing the collection name and text. Deleting a collection does not delete exported files. Anyone with access to your browser profile or exports may be able to read them.

## Permissions

* **Active tab and scripting** let NanoSig read a selection, extract posts and scroll a supported page after you invoke it.
* **Context menus** provide actions for selected text.
* **Side panel** displays the collection and comparison tools.
* **Storage** holds the local library and pending panel actions.

To remove a sample or collection, open it in the library and choose Remove or Delete corpus. Direct privacy questions to the [project issue tracker](https://github.com/BNasraoui/nanosig/issues). Use invented examples and omit private text.
