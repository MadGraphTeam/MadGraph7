"""Copy and adapt ``pyamplicol/docs`` (Jekyll/Kramdown) for Sphinx + MyST.

The upstream ``pyamplicol/docs`` tree is authored for Jekyll (Just the Docs)
with Kramdown extensions so that the standalone pyAmpliCol documentation site
renders directly from GitHub Pages.  When MadGraph7 copies those pages into
``docs/source/pyamplicol`` for its Sphinx/MyST/Furo site, several Kramdown and
Jekyll constructs do not render as intended:

* Inline Kramdown math uses ``$$...$$`` (whereas MyST ``dollarmath`` treats
  ``$$`` as a display-math delimiter unless rewritten to ``$...$``).
* Kramdown paragraph callouts (``{: .warning }``, ``{: .note }``,
  ``{: .important }``) appear as literal text instead of Sphinx admonitions.
* Kramdown page-level TOCs (``{: .no_toc }`` and ``1. TOC`` / ``{:toc}``)
  appear as literal text; Furo already provides a per-page contents sidebar.
* HTML-commented Liquid raw escapes (``<!-- {% raw %} -->``) leak into the
  output.
* ``{toctree}`` blocks marked ``:hidden:`` leave section landing pages empty
  (Jekyll's ``has_children: true`` renders child links automatically).
* Jekyll-only directories (``_data``, ``_layouts``) and excluded/redirect stubs
  (``development/loop_v2/DESIGN.md``, ``development/loop_v2/design-record.md``)
  trigger Sphinx ``toc.not_included`` warnings.

Keeping the translation here preserves upstream ``pyamplicol/docs`` verbatim so
future ``import_pyamplicol.sh`` merges remain conflict-free.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

JEKYLL_ONLY_NAMES = (
    "_config.yml",
    "_includes",
    "_layouts",
    "_data",
    "css",
    "results",
    "archive",
    "arxiv",
    ".*",
)

EXCLUDED_REL_PATHS = frozenset(
    {
        "development/loop_v2/DESIGN.md",
        "development/loop_v2/design-record.md",
    }
)

_FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_NO_TOC_RE = re.compile(r"^\s*\{:\s*\.no_toc\s*\}\s*$")
_TOC_ITEM_RE = re.compile(r"^\s*(?:1\.|-|\*)\s+TOC\s*$")
_TOC_IAL_RE = re.compile(r"^\s*\{:toc\}\s*$")
_RAW_LIQUID_RE = re.compile(
    r"^\s*(?:<!--\s*\{%\s*(?:end)?raw\s*%\}\s*-->|\{%\s*(?:end)?raw\s*%\})\s*$"
)
_CALLOUT_IAL_RE = re.compile(
    r"^(\s*)\{:\s*\.(warning|note|important|tip|caution)\s*\}\s*$"
)
_SINGLE_LINE_DD_RE = re.compile(r"^(\s*)\$\$((?:\\.|[^$\n])+?)\$\$(\s*)$")
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")
_INLINE_DD_RE = re.compile(r"\$\$((?:\\.|[^$\n])+?)\$\$")
_H2_RE = re.compile(r"^##\s+")
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_HTML_COMMENT_RE = re.compile(r"^\s*<!--.*-->\s*$")


def _split_front_matter(text: str) -> tuple[str, str]:
    """Return ``(front_matter, body)`` preserving exact line endings."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return "", text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "".join(lines[: idx + 1]), "".join(lines[idx + 1 :])
    return "", text


def _is_redirect_stub(front_matter: str) -> bool:
    """Return True if YAML front matter declares a Jekyll ``redirect_to``."""
    return bool(re.search(r"^redirect_to\s*:", front_matter, re.MULTILINE))


def _convert_inline_math(line: str) -> str:
    """Convert Kramdown inline ``$$...$$`` to MyST ``$...$`` outside code spans."""
    if "$$" not in line:
        return line

    parts: list[str] = []
    pos = 0
    for match in _INLINE_CODE_RE.finditer(line):
        segment = line[pos : match.start()]
        parts.append(_INLINE_DD_RE.sub(r"$\1$", segment))
        parts.append(match.group(0))
        pos = match.end()
    parts.append(_INLINE_DD_RE.sub(r"$\1$", line[pos:]))
    return "".join(parts)


def _fence_delimiter(body_lines: list[str]) -> str:
    """Pick a MyST colon fence longer than any colon run in ``body_lines``."""
    longest = 2
    for line in body_lines:
        for run in re.findall(r":+", line):
            if len(run) > longest:
                longest = len(run)
    return ":" * (longest + 1)


def convert_kramdown_to_myst(text: str) -> str:
    """Convert Kramdown/Jekyll constructs in a pyAmpliCol Markdown page to MyST."""
    front_matter, body = _split_front_matter(text)
    lines = body.splitlines()
    had_trailing_newline = text.endswith("\n")

    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    in_toctree = False
    in_display_math = False
    has_h2 = False

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        # Handle fenced code / directive blocks.
        if fence_char is not None:
            close_re = re.compile(
                rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$"
            )
            if close_re.match(line):
                fence_char = None
                fence_len = 0
                in_toctree = False
                out.append(line)
            elif in_toctree and line.strip() == ":hidden:":
                indent = line[: len(line) - len(line.lstrip())]
                out.append(f"{indent}:maxdepth: 1")
            else:
                out.append(line)
            i += 1
            continue

        # Handle multi-line display math blocks (``$$`` on its own line).
        if in_display_math:
            if line.strip() == "$$":
                in_display_math = False
            out.append(line)
            i += 1
            continue

        m_fence = _FENCE_OPEN_RE.match(line)
        if m_fence:
            info = m_fence.group(3).strip()
            fence_char = m_fence.group(2)[0]
            fence_len = len(m_fence.group(2))
            in_toctree = info == "{toctree}"
            if in_toctree and has_h2:
                # Separate child-page links from the last H2 section on
                # content-rich parent pages (e.g. one-loop.md, development/README.md).
                # Drop any immediately preceding Sphinx helper comment line first.
                insert_at = len(out)
                while insert_at > 0 and (
                    out[insert_at - 1].strip() == ""
                    or _HTML_COMMENT_RE.match(out[insert_at - 1])
                ):
                    insert_at -= 1
                header_block = ["", "## In this section", ""]
                out[insert_at:insert_at] = header_block
            out.append(line)
            i += 1
            continue

        if line.strip() == "$$":
            in_display_math = True
            out.append(line)
            i += 1
            continue

        # Strip Liquid raw-escape comments and tags.
        if _RAW_LIQUID_RE.match(line):
            i += 1
            continue

        # Strip Kramdown ``{: .no_toc }`` lines.
        if _NO_TOC_RE.match(line):
            i += 1
            continue

        # Strip Kramdown ``1. TOC`` / ``{:toc}`` blocks (Furo has a right-hand TOC).
        if (
            _TOC_ITEM_RE.match(line)
            and i + 1 < n
            and _TOC_IAL_RE.match(lines[i + 1])
        ):
            i += 2
            # Collapse duplicate blank lines created by removing the TOC block.
            while i < n and lines[i].strip() == "" and out and out[-1].strip() == "":
                i += 1
            continue

        # Convert Kramdown callout paragraph IALs into MyST admonitions.
        m_callout = _CALLOUT_IAL_RE.match(line)
        if m_callout:
            indent, kind = m_callout.group(1), m_callout.group(2)
            para: list[str] = []
            while out:
                prev = out[-1]
                if (
                    prev.strip() == ""
                    or _HEADING_RE.match(prev)
                    or _HTML_COMMENT_RE.match(prev)
                ):
                    break
                para.append(out.pop())
            para.reverse()
            if para:
                stripped = [
                    p[len(indent) :] if indent and p.startswith(indent) else p
                    for p in para
                ]
                colons = _fence_delimiter(stripped)
                out.append(f"{indent}{colons}{{{kind}}}")
                for p in stripped:
                    out.append(f"{indent}{p}" if p else "")
                out.append(f"{indent}{colons}")
            i += 1
            continue

        # Track H2 headings on the page.
        if _H2_RE.match(line):
            has_h2 = True

        # Preserve standalone single-line ``$$expr$$`` surrounded by blank lines
        # as a multi-line display equation; otherwise convert inline ``$$...$$``
        # to MyST ``$...$``.
        m_single = _SINGLE_LINE_DD_RE.match(line)
        if m_single and "$$" not in m_single.group(2):
            prev_blank = i == 0 or lines[i - 1].strip() == ""
            next_blank = i + 1 >= n or lines[i + 1].strip() == ""
            if prev_blank and next_blank:
                indent = m_single.group(1)
                out.append(f"{indent}$$")
                out.append(f"{indent}{m_single.group(2).strip()}")
                out.append(f"{indent}$$")
                i += 1
                continue

        out.append(_convert_inline_math(line))
        i += 1

    converted_body = "\n".join(out)
    if had_trailing_newline and not converted_body.endswith("\n"):
        converted_body += "\n"
    return front_matter + converted_body


def prepare_pyamplicol_docs(
    source: str | os.PathLike[str], target: str | os.PathLike[str]
) -> None:
    """Copy ``source`` (``pyamplicol/docs``) into ``target`` for Sphinx."""
    source_path = Path(source).resolve()
    target_path = Path(target)
    shutil.rmtree(target_path, ignore_errors=True)
    ignore = shutil.ignore_patterns(*JEKYLL_ONLY_NAMES)
    shutil.copytree(source_path, target_path, ignore=ignore)

    for md_path in sorted(target_path.rglob("*.md")):
        rel = md_path.relative_to(target_path).as_posix()
        text = md_path.read_text(encoding="utf-8")
        front_matter, _ = _split_front_matter(text)
        if rel in EXCLUDED_REL_PATHS or _is_redirect_stub(front_matter):
            md_path.unlink()
            continue
        md_path.write_text(convert_kramdown_to_myst(text), encoding="utf-8")
