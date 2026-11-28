"""Sphinx configuration for the interpretune examples documentation.

Built on Read the Docs as a subproject of interpretune.org, served at ``interpretune.org/projects/examples/``. The theme
configuration follows interpretune's own ``docs/source/conf.py`` so the two read as one site, and intersphinx links
the tutorials to interpretune's API and usage pages.
"""

import json
import re
from pathlib import Path

_DOCS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DOCS_DIR.parent

project = "interpretune examples"
author = "Daniel Dale"
copyright = "2023-2026, Daniel Dale"

extensions = [
    "sphinx.ext.intersphinx",
    # myst_nb supersedes myst_parser (it activates it internally) and adds .ipynb as a source suffix. Do NOT also list
    # myst_parser: registering both raises an extension conflict.
    "myst_nb",
    "sphinx_copybutton",
]

myst_enable_extensions = ["colon_fence", "deflist", "fieldlist", "linkify", "dollarmath"]
myst_heading_anchors = 3
# As in interpretune's docs: a `$` in prose opens a math span that closes at the next `$` on the line, so spaced and
# digit-adjacent delimiters are refused at the parser.
myst_dmath_allow_space = False
myst_dmath_allow_digits = False

# --- Notebooks ---------------------------------------------------------------------------------------------------------
# NEVER execute a notebook at build time. The tutorials need GPUs, gated weights, the git-pinned adapter stack and, for
# the local-dashboard paths, a live Neuronpedia webapp. Outputs are baked in ahead of time (`nbpress-render`), so the
# docs render whatever the executed copy carries and the build stays a pure-CPU one.
nb_execution_mode = "off"
nb_merge_streams = True

# The notebooks live outside the pages' tree, so they are STAGED into `docs/notebooks/` (gitignored) at build time.
# Two sources, in priority order:
#   1. `docs/notebook_artifacts/`: executed copies WITH outputs, rendered on a host that can run them. These are what a
#      reader should see.
#   2. `tutorials/publish/`: the stripped, runnable notebooks users clone. A tutorial with no executed copy yet still
#      gets a page, code-only.
_NOTEBOOK_SOURCES = (_DOCS_DIR / "notebook_artifacts", _REPO_ROOT / "tutorials" / "publish")
_NOTEBOOK_STAGE_DIR = _DOCS_DIR / "notebooks"


_RAW_ANCHOR_ID = re.compile(r"""<a\s+(?:[^>]*\s)?id=["']([^"']+)["']""")
# Link text may itself be bracketed, as in the tutorials' `[[1]](#ref-1)` reference markers.
_LOCAL_LINK = re.compile(r"\[((?:[^\[\]\n]|\[[^\[\]\n]*\])+)\]\(#([^)\s]+)\)")


def _rewrite_raw_anchor_links(notebook) -> None:
    """Write each in-page link to a raw-HTML anchor as raw HTML, in the staged copy only.

    The tutorials number their references with ``<a id="ref-1"></a>`` targets and ``[1](#ref-1)`` links, which work in
    Jupyter, on GitHub and in the rendered page. MyST cannot see an id written in raw HTML, so it reports every such link
    as a missing cross-reference although the link works. Writing the link as ``<a href="#ref-1">`` renders the same
    HTML without asking MyST to resolve it. Only links whose target id is defined in the same notebook are rewritten, so
    a link to an anchor that does not exist still warns.
    """
    markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]
    for cell in markdown_cells:
        if not isinstance(cell["source"], str):
            cell["source"] = "".join(cell["source"])
    anchor_ids = {anchor for cell in markdown_cells for anchor in _RAW_ANCHOR_ID.findall(cell["source"])}
    if not anchor_ids:
        return

    def _as_html(match: re.Match) -> str:
        text, target = match.groups()
        return f'<a href="#{target}">{text}</a>' if target in anchor_ids else match.group(0)

    for cell in markdown_cells:
        cell["source"] = _LOCAL_LINK.sub(_as_html, cell["source"])


def _add_plotly_html(notebook) -> None:
    """Replace each Plotly figure output with its HTML rendering, in the staged copy only.

    An executed Plotly figure is saved as ``application/vnd.plotly.v1+json`` alone, which myst-nb cannot render: it
    skips the output with a warning and the page shows no chart. The staged copy replaces it with an HTML rendering from
    Plotly's own writer, loading plotly.js from its CDN, so the page shows the interactive chart. (myst-nb warns on the
    JSON form even beside an HTML one, so the JSON form is dropped from the staged copy.)
    """
    import plotly.io as pio

    for cell in notebook["cells"]:
        for output in cell.get("outputs", ()):
            data = output.get("data", {})
            figure = data.pop("application/vnd.plotly.v1+json", None)
            if figure is not None and "text/html" not in data:
                data["text/html"] = pio.to_html(
                    pio.from_json(json.dumps(figure)), include_plotlyjs="cdn", full_html=False
                )


def _stage_notebooks() -> None:
    """Copy the tutorials (and their sidecar assets) into the Sphinx source tree.

    A later source never overwrites an earlier one, so an executed copy always wins over the stripped fallback for the
    same relative path. The docs-excluded cells (the commented-out installer) are stripped here, with nbpress's own
    rules, so the rule holds for both sources.
    """
    import shutil

    from nbpress import render

    if _NOTEBOOK_STAGE_DIR.exists():
        shutil.rmtree(_NOTEBOOK_STAGE_DIR)
    staged: set[Path] = set()
    for source_dir in _NOTEBOOK_SOURCES:
        if not source_dir.is_dir():
            continue
        for source_path in sorted(source_dir.rglob("*")):
            if source_path.is_dir() or source_path.name.startswith("."):
                continue
            relative_path = source_path.relative_to(source_dir)
            if relative_path in staged:
                continue
            target_path = _NOTEBOOK_STAGE_DIR / relative_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if source_path.suffix == ".ipynb":
                notebook, _ = render.strip_docs_excluded_cells(render.load_notebook(source_path))
                _rewrite_raw_anchor_links(notebook)
                _add_plotly_html(notebook)
                render.save_notebook(notebook, target_path)
            else:
                shutil.copy2(source_path, target_path)
            staged.add(relative_path)


_stage_notebooks()

templates_path = ["_templates"]
# The executed copies are staged into `notebooks/`; the originals are not pages of their own.
exclude_patterns = ["_build", "notebook_artifacts", "requirements.txt"]

intersphinx_mapping = {
    "interpretune": ("https://interpretune.org/en/latest/", None),
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

linkcheck_ignore = [
    r"https://colab\.research\.google\.com/.*",
    r"https?://(localhost|127\.0\.0\.1)[:/].*",
]

html_theme = "pydata_sphinx_theme"
html_title = "Interpretune examples"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "_static/images/logos/logo_interpretune.svg"
html_favicon = "_static/images/logos/icon_interpretune.svg"
html_theme_options = {
    "github_url": "https://github.com/interpretune/examples",
    "navbar_align": "content",
    "show_toc_level": 2,
    "show_nav_level": 0,
    "navigation_with_keys": False,
    # The library's docs are the parent site; the header points back to them on every page.
    "external_links": [{"name": "Interpretune docs", "url": "https://interpretune.org/en/latest/"}],
}
html_sidebars = {"**": ["sidebar-nav-global.html"]}
html_context = {
    "github_user": "interpretune",
    "github_repo": "examples",
    "github_version": "main",
    "doc_path": "docs",
}

suppress_warnings = [
    # The tutorials are authored for readers running them, where heading level is a styling choice rather than an
    # outline. Skipping a level or opening at H2 is deliberate there.
    "myst.header",
]
