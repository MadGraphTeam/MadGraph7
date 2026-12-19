"""Unit tests for ``docs/prepare_pyamplicol_docs.py``."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from prepare_pyamplicol_docs import (
    convert_kramdown_to_myst,
    prepare_pyamplicol_docs,
)


class TestConvertKramdownToMyst(unittest.TestCase):
    def test_inline_math_and_code_protection(self) -> None:
        src = (
            "The virtual correction $$2\\,\\mathrm{Re}\\,\\langle M_0 \\vert M_1 \\rangle$$ "
            "and square $$\\lvert M_1 \\rvert^2$$ keep `$$literal$$` and `` `$$x$$` ``.\n"
        )
        got = convert_kramdown_to_myst(src)
        self.assertEqual(
            got,
            "The virtual correction $2\\,\\mathrm{Re}\\,\\langle M_0 \\vert M_1 \\rangle$ "
            "and square $\\lvert M_1 \\rvert^2$ keep `$$literal$$` and `` `$$x$$` ``.\n",
        )

    def test_wrapped_inline_math_stays_inline(self) -> None:
        src = (
            "- **One-loop corrections**: the virtual correction\n"
            "  $$2\\,\\mathrm{Re}\\,\\langle M_0 \\vert M_1 \\rangle$$\n"
            "  with its poles.\n"
        )
        got = convert_kramdown_to_myst(src)
        self.assertEqual(
            got,
            "- **One-loop corrections**: the virtual correction\n"
            "  $2\\,\\mathrm{Re}\\,\\langle M_0 \\vert M_1 \\rangle$\n"
            "  with its poles.\n",
        )

    def test_display_math_preserved(self) -> None:
        src = (
            "Before:\n\n"
            "$$\n"
            "a + b = c\n"
            "$$\n\n"
            "Standalone single-line:\n\n"
            "$$E = mc^2$$\n\n"
            "After.\n"
        )
        got = convert_kramdown_to_myst(src)
        self.assertEqual(
            got,
            "Before:\n\n"
            "$$\n"
            "a + b = c\n"
            "$$\n\n"
            "Standalone single-line:\n\n"
            "$$\n"
            "E = mc^2\n"
            "$$\n\n"
            "After.\n",
        )

    def test_code_fences_untouched(self) -> None:
        src = (
            "```markdown\n"
            "$$x + y$$\n"
            "{: .warning }\n"
            "1. TOC\n"
            "{:toc}\n"
            "<!-- {% raw %} -->\n"
            "```\n"
        )
        self.assertEqual(convert_kramdown_to_myst(src), src)

    def test_callout_admonitions_and_math_inside(self) -> None:
        src = (
            "Lead paragraph.\n\n"
            "At LC, `g g > h` is $$\\tfrac{9}{8}$$ of full color.\n"
            "{: .warning }\n\n"
            "Second note with ::: colons.\n"
            "{: .note }\n"
        )
        got = convert_kramdown_to_myst(src)
        self.assertEqual(
            got,
            "Lead paragraph.\n\n"
            ":::{warning}\n"
            "At LC, `g g > h` is $\\tfrac{9}{8}$ of full color.\n"
            ":::\n\n"
            "::::{note}\n"
            "Second note with ::: colons.\n"
            "::::\n",
        )

    def test_strip_kramdown_toc_and_liquid_raw(self) -> None:
        src = (
            "---\n"
            "title: Example\n"
            "---\n"
            "# Example\n"
            "{: .no_toc }\n\n"
            "Intro.\n\n"
            "1. TOC\n"
            "{:toc}\n\n"
            "<!-- {% raw %} -->\n"
            "```cpp\n"
            "int x{{{0}}};\n"
            "```\n"
            "<!-- {% endraw %} -->\n"
        )
        got = convert_kramdown_to_myst(src)
        self.assertEqual(
            got,
            "---\n"
            "title: Example\n"
            "---\n"
            "# Example\n\n"
            "Intro.\n\n"
            "```cpp\n"
            "int x{{{0}}};\n"
            "```\n",
        )

    def test_toctree_unhidden_landing_vs_content_page(self) -> None:
        landing = (
            "# Guides\n\n"
            "Intro.\n\n"
            "<!-- Page hierarchy -->\n"
            "```{toctree}\n"
            ":hidden:\n\n"
            "models\n"
            "```\n"
        )
        got_landing = convert_kramdown_to_myst(landing)
        self.assertIn(":maxdepth: 1", got_landing)
        self.assertNotIn(":hidden:", got_landing)
        self.assertNotIn("## In this section", got_landing)

        rich = (
            "# One-loop\n\n"
            "## See also\n\n"
            "- Item\n\n"
            "<!-- Page hierarchy -->\n"
            "```{toctree}\n"
            ":hidden:\n\n"
            "one-loop-stability\n"
            "```\n"
        )
        got_rich = convert_kramdown_to_myst(rich)
        self.assertIn("## In this section", got_rich)
        self.assertIn(":maxdepth: 1", got_rich)
        self.assertNotIn(":hidden:", got_rich)

    def test_prepare_real_pyamplicol_docs(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        source = repo_root / "pyamplicol" / "docs"
        self.assertTrue(source.is_dir(), f"missing {source}")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pyamplicol"
            prepare_pyamplicol_docs(source, target)

            self.assertFalse((target / "_data").exists())
            self.assertFalse((target / "_layouts").exists())
            self.assertFalse((target / "_includes").exists())
            self.assertFalse((target / "_config.yml").exists())
            self.assertFalse((target / "development" / "loop_v2" / "DESIGN.md").exists())
            self.assertFalse(
                (target / "development" / "loop_v2" / "design-record.md").exists()
            )

            md_files = sorted(target.rglob("*.md"))
            self.assertGreaterEqual(len(md_files), 55)

            for md in md_files:
                text = md.read_text(encoding="utf-8")
                in_fence = False
                in_disp = False
                for lineno, line in enumerate(text.splitlines(), 1):
                    if re.match(r"^\s*```", line):
                        in_fence = not in_fence
                        continue
                    if in_fence:
                        self.assertNotEqual(
                            line.strip(),
                            ":hidden:",
                            f"remaining :hidden: in {md.relative_to(target)}:{lineno}",
                        )
                        continue
                    if line.strip() == "$$":
                        in_disp = not in_disp
                        continue
                    if in_disp:
                        continue
                    no_code = re.sub(r"(`+)(?:(?!\1).)*?\1", "", line)
                    self.assertNotIn(
                        "$$",
                        no_code,
                        f"remaining inline $$ in {md.relative_to(target)}:{lineno}",
                    )
                    self.assertIsNone(
                        re.search(r"\{:[^}]+\}", no_code),
                        f"remaining Kramdown IAL in {md.relative_to(target)}:{lineno}",
                    )
                    self.assertNotIn(
                        "{% raw %}",
                        no_code,
                        f"remaining Liquid raw in {md.relative_to(target)}:{lineno}",
                    )


if __name__ == "__main__":
    unittest.main()
