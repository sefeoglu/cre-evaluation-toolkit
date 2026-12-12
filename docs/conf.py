import os
import sys

sys.path.insert(0, os.path.abspath(".."))

import CREvaluator

project = "CREvaluator"
author = "Sefika Efeoglu"
copyright = "2025-2026, Sefika Efeoglu"
version = release = CREvaluator.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Optional framework integrations are documented without installing them.
autodoc_mock_imports = ["torch", "transformers", "pyshacl", "rdflib", "pykeen"]

html_theme = "sphinx_rtd_theme"
html_logo = "assets/crevaluator-logo.svg"
html_static_path = []
html_theme_options = {"logo_only": False}
