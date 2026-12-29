# Display libraries

The libraries the page uses are not kept in git. `links.json` has the link and SHA-256 of each file, and Latch downloads the missing ones when it starts (`core/libraries.py`). After that the page works offline, and it loads nothing from other sites.

| Folder | Library | Version | Source | License |
|---|---|---|---|---|
| `katex/` | [KaTeX](https://katex.org) (maths), with its `.woff2` fonts | 0.16.9 | `npm/katex@0.16.9/dist/` | MIT |
| `highlight/` | [highlight.js](https://highlightjs.org) (code colouring) and the GitHub light and dark styles | 11.9.0 | `gh/highlightjs/cdn-release@11.9.0/build/` | BSD-3-Clause |
| `marked/` | [marked](https://marked.js.org) (Markdown) | 11.1.1 | `npm/marked@11.1.1/` | MIT |
| `dompurify/` | [DOMPurify](https://github.com/cure53/DOMPurify) (cleans HTML before it is shown) | 3.2.6 | `npm/dompurify@3.2.6/dist/` | Apache-2.0 or MPL-2.0 |

Sources are relative to `https://cdn.jsdelivr.net/`. Each project's license text is in its repository, linked above. To update a library, change its links and checksums in `links.json`, delete its folder and update this table.
