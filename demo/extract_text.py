"""Visible text of an nps.gov page's main content (stdlib only). Keeps headings, paragraphs, list
items and photo credits; drops scripts, styles, navigation, header, footer and the live prediction
widget ("Loading…"). Main content = from the first <h1> to the end of the page's FAQ.

  python -I demo/extract_text.py page.html START_TEXT END_TEXT > source.txt
"""
import re
import sys
from html.parser import HTMLParser

SKIP = {"script", "style", "nav", "noscript", "header", "footer"}
BLOCK = {"p", "h1", "h2", "h3", "h4", "li", "br", "tr", "figcaption", "div"}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        if tag in BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
        if tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def visible_text(page: str) -> str:
    p = _Text()
    p.feed(page)
    t = "".join(p.out).replace(" ", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    return re.sub(r"\n{2,}", "\n\n", t).strip()


def main():
    page, start, end = sys.argv[1], sys.argv[2], sys.argv[3]
    t = visible_text(open(page, encoding="utf-8").read())
    a = t.index(start)
    b = t.index(end, a) + len(end)
    body = "\n".join(line for line in t[a:b].split("\n") if "Loading…" not in line)
    sys.stdout.write(re.sub(r"\n{3,}", "\n\n", body).strip() + "\n")


if __name__ == "__main__":
    main()
