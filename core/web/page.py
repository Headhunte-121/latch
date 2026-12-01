"""Turn a web page into lines of plain text a model can read."""
import re
import textwrap
from html.parser import HTMLParser
from typing import List, Optional, Set, Tuple
from urllib.parse import urljoin

_NEVER = {"script", "style", "noscript", "template", "svg", "iframe", "object", "canvas",
          "select", "button"}
_MENUS = {"nav", "footer", "aside"}  # left out unless there is little else
_MENU_ROLES = {"navigation", "search", "contentinfo"}  # the same, said another way
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
         "track", "wbr"}  # elements that are never closed
_BLOCKS = {"p", "div", "section", "article", "main", "header", "ul", "ol", "table", "tr",
           "blockquote", "dl", "dt", "dd", "figure", "figcaption", "br", "hr", "form",
           *_MENUS, *_HEADINGS}
WRAP = 400          # characters: long paragraphs are split so a page can be read in parts
LONGEST = 2000      # characters in one line of code or data
LITTLE = 200        # characters
MAX_LINK = 300


class _Reader(HTMLParser):
    def __init__(self, base: str, skip: Set[str]):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.skip = skip
        self.parts: List[str] = []
        self.title: List[str] = []
        self.skipping: List[str] = []
        self.in_title = False
        self.code = 0
        self.links: List[Tuple[int, Optional[str]]] = []

    def handle_starttag(self, tag, attrs):
        if self.skipping:
            if tag == self.skipping[-1]:
                self.skipping.append(tag)
        elif tag in self.skip or (self.skip >= _MENUS and tag not in _VOID
                                  and dict(attrs).get("role") in _MENU_ROLES):
            self.skipping.append(tag)
        elif tag == "title":
            self.in_title = True
        elif tag == "pre":
            self.code += 1
            self.parts.append("\n```\n")
        elif tag == "a":
            self.links.append((len(self.parts), dict(attrs).get("href")))
        elif tag in _HEADINGS:
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag in _BLOCKS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag not in self.skip:  # <svg/> opens nothing
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self.skipping:
            if tag == self.skipping[-1]:
                self.skipping.pop()
        elif tag == "title":
            self.in_title = False
        elif tag == "pre" and self.code:
            self.code -= 1
            self.parts.append("\n```\n")
        elif tag == "a" and self.links:
            self._close_link()
        elif tag in _BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skipping:
            return
        if self.in_title:
            self.title.append(data)
        else:
            self.parts.append(data if self.code else re.sub(r"\s+", " ", data))

    def _close_link(self):
        """Keep where a link leads, so the model can ask to read it."""
        start, href = self.links.pop()
        text = " ".join("".join(self.parts[start:]).split())
        if not href or not text or self.code:
            return
        try:
            url = urljoin(self.base, href.strip())
        except ValueError:
            return
        if (url.startswith(("http://", "https://")) and len(url) <= MAX_LINK
                and url.split("#")[0] != self.base.split("#")[0] and not re.search(r"\s", url)):
            self.parts[start:] = [f" [{text}]({url}) "]


def text_lines(text: str) -> List[str]:
    """Plain text as lines short enough to be read in parts."""
    lines: List[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.rstrip()
        lines.extend([line[i:i + LONGEST] for i in range(0, len(line), LONGEST)] or [""])
    return lines


def _tidy(raw: str) -> List[str]:
    lines: List[str] = []
    code = False
    for line in raw.split("\n"):
        if line.strip() == "```":
            code = not code
            lines.append("```")
        elif code:
            lines.extend(text_lines(line))
        else:
            clean = " ".join(line.split())
            if clean in ("-", "|"):
                continue
            if not clean:
                if lines and lines[-1]:
                    lines.append("")
            else:
                lines.extend(textwrap.wrap(clean, WRAP, break_long_words=len(clean) > LONGEST,
                                           break_on_hyphens=False))
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _parse(html: str, base: str, skip: Set[str]) -> Tuple[str, List[str]]:
    reader = _Reader(base, skip)
    reader.feed(html)
    reader.close()
    return " ".join("".join(reader.title).split())[:200], _tidy("".join(reader.parts))


def page_text(html: str, base: str) -> Tuple[str, List[str]]:
    """The page's title and its text as lines."""
    try:
        title, lines = _parse(html, base, _NEVER | _MENUS)
        if sum(map(len, lines)) < LITTLE:  # the content may be inside what was left out
            title, lines = _parse(html, base, _NEVER)
    except (AssertionError, ValueError, RecursionError):  # markup too broken to parse
        title, lines = "", _tidy(re.sub(r"<[^>]*>", " ", html))
    return title, lines
