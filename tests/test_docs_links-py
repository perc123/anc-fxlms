"""Every relative link and image in the Markdown docs must resolve.

Checks README.md and docs/*.md: link targets must exist, and #anchors into
Markdown files must match a heading (GitHub's slug rules, simplified).
External links (http, https, mailto) are not checked.
"""

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))]

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)


def github_slug(heading: str) -> str:
    """Approximate GitHub's anchor for a heading."""
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\- ]", "", slug)   # drop punctuation, keep - and _
    return slug.replace(" ", "-")


def anchors_of(markdown_file: Path) -> set[str]:
    text = CODE_FENCE.sub("", markdown_file.read_text(encoding="utf-8"))
    return {github_slug(m) for m in re.findall(r"^#{1,6}\s+(.+)$", text, re.MULTILINE)}


def links_of(markdown_file: Path) -> list[str]:
    text = CODE_FENCE.sub("", markdown_file.read_text(encoding="utf-8"))
    return LINK.findall(text)


CASES = [
    (doc, target)
    for doc in DOCS
    for target in links_of(doc)
    if not target.startswith(("http://", "https://", "mailto:"))
]


@pytest.mark.parametrize(
    "doc, target", CASES,
    ids=[f"{doc.name}:{target}" for doc, target in CASES],
)
def test_link_resolves(doc, target):
    path_part, _, anchor = target.partition("#")
    resolved = (doc.parent / path_part).resolve() if path_part else doc

    assert resolved.exists(), f"{doc.name}: missing target {target}"

    if anchor and resolved.suffix == ".md":
        assert anchor in anchors_of(resolved), (
            f"{doc.name}: no heading for #{anchor} in {resolved.name}"
        )