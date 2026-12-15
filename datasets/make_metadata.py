#!/usr/bin/env python3
"""Writes each dataset folder's dataset-metadata.json, Kaggle's metadata format, from its meta.json and README.md.

The README becomes the dataset's description on Kaggle; meta.json holds the rest (id, title, subtitle, license,
sources, a description of each file and column, and "public"). "isPrivate" is written out explicitly, as the opposite
of "public" (private when absent): `kaggle datasets metadata --update` makes a dataset public when the field is
missing, so visibility only changes when meta.json says so.

Usage: python3 datasets/make_metadata.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def metadata(folder: Path) -> dict:
    """Kaggle's dataset-metadata.json for one dataset folder, checked against Kaggle's length limits"""
    meta = json.loads((folder / "meta.json").read_text())
    if not 6 <= len(meta["title"]) <= 50:
        raise ValueError(f"{folder.name}: Kaggle needs a title of 6 to 50 characters")
    if not 20 <= len(meta["subtitle"]) <= 80:
        raise ValueError(f"{folder.name}: Kaggle needs a subtitle of 20 to 80 characters")
    return {
        "id": meta["id"],
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "description": (folder / "README.md").read_text().strip(),
        "isPrivate": not meta.get("public", False),
        "licenses": [{"name": meta["license"]}],
        "keywords": [],
        "collaborators": [],
        "userSpecifiedSources": meta["sources"],
        "resources": meta["resources"],
    }


def main() -> None:
    for folder in sorted(path for path in HERE.iterdir() if (path / "meta.json").is_file()):
        (folder / "dataset-metadata.json").write_text(json.dumps(metadata(folder), indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {folder.name}/dataset-metadata.json")


if __name__ == "__main__":
    main()
