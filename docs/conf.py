"""Sphinx configuration of pyTensCalc's documentation.

Build from the repository root::

    uv run --group docs sphinx-build -W --keep-going docs docs/_build/html
"""

project = "pyTensCalc"
author = "João Hespanha"
copyright = "2026, João Hespanha"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
]

# docstrings: Google style, with types in the Args sections
napoleon_google_docstring = True
napoleon_numpy_docstring = False
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
# defaults as written in the source (`OptimizeOptions()`, not every field of its value)
autodoc_preserve_defaults = True
autodoc_default_options = {"members": True, "show-inheritance": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

exclude_patterns = ["_build"]
html_theme = "furo"
html_title = "pyTensCalc"
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def _builtin_type_references(app, doctree) -> None:
    """Point the references to a bare ``type`` at the builtin class.

    Two attributes are named ``type`` (``BlockInstruction.type`` and ``InstructionGroup.type``), so
    Sphinx found two targets for the annotations ``-> type`` and the Returns sections ``type:``.
    The text shown stays ``type``.
    """
    from sphinx.addnodes import pending_xref

    for node in doctree.findall(pending_xref):
        if node.get("refdomain") == "py" and node.get("reftarget") == "type":
            node["reftarget"] = "builtins.type"
            node["refspecific"] = False


def setup(app) -> None:
    app.connect("doctree-read", _builtin_type_references)
