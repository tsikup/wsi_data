"""Hook of MkDocs: makes the first page of the website from README.md, so that its text exists only once."""
from pathlib import Path

from mkdocs.structure.files import File

REPLACED = {
    "](docs/": "](",
    "](LICENSE)": "](https://github.com/tsikup/wsi_data/blob/master/LICENSE)",
    "<details>": '<details markdown="1">',  # otherwise the table and the lists inside are shown as plain text
}


def on_files(files, config):
    text = (Path(config.config_file_path).parent / "README.md").read_text(encoding="utf-8")
    for old, new in REPLACED.items():
        text = text.replace(old, new)
    files.append(File.generated(config, "index.md", content=text))
    return files
