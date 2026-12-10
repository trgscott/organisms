from html.parser import HTMLParser
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


class HTMLLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value is not None:
                if key in ("href", "src"):
                    self.links.append(value)
                elif key == "id":
                    self.anchors.add(value)


def markdown_anchors(text):
    anchors = set()
    counts = {}
    fenced = False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("#"):
            heading = line.lstrip("# ").strip().lower()
            base = re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")
            count = counts.get(base, 0)
            anchors.add(f"{base}-{count}" if count else base)
            counts[base] = count + 1
    return anchors


class ProjectLayoutTests(unittest.TestCase):
    def test_documentation_links_and_readme_size(self):
        self.assertLessEqual(len((ROOT / "README.md").read_text().splitlines()), 250)
        paths = [
            ROOT / "README.md",
            *sorted((ROOT / "docs").rglob("*.md")),
            *sorted((ROOT / "examples").glob("*.html")),
        ]
        anchors = {}
        links = {}
        for path in paths:
            text = path.read_text()
            if path.suffix == ".html":
                parser = HTMLLinks()
                parser.feed(text)
                links[path], anchors[path] = parser.links, parser.anchors
            else:
                links[path] = re.findall(r"\[[^\]]*\]\(([^)]+)\)", text)
                anchors[path] = markdown_anchors(text)
        for path, targets in links.items():
            for target in targets:
                url = urlsplit(target)
                if url.scheme or url.netloc:
                    continue
                destination = (path.parent / unquote(url.path)).resolve() if url.path else path
                with self.subTest(source=path.relative_to(ROOT), target=target):
                    self.assertTrue(destination.exists(), destination)
                    if url.fragment:
                        self.assertIn(unquote(url.fragment), anchors.get(destination, set()))


if __name__ == "__main__":
    unittest.main()
