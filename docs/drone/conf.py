project = "The drone, step by step"
author = "robot-playground"
extensions = ["myst_parser", "sphinxcontrib.video"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
exclude_patterns = ["_build", "_generated"]

numfig = True
math_numfig = True
numfig_secnum_depth = 1

html_theme = "furo"
html_title = "The drone, step by step"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False
html_copy_source = False
html_theme_options = {
    "source_repository": "https://github.com/prem-chand/robot-playground/",
    "source_branch": "main",
    "source_directory": "docs/drone/",
}
