"""Builds the Kaggle notebook: the public 0.479 notebook, unchanged, with this repository's layers appended.

The layers run after the 0.479 notebook's own final layer (its cell 17) and before its report cells. Each layer reads
the files the earlier stages left in /kaggle/working and may rewrite submission.csv; a layer that fails or produces an
invalid file leaves submission.csv as it was (see public/layers/00_guard.py).

Usage: python3 public/build.py OUT_DIR [--layers NAME ...] [--title TITLE]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "base479" / "notebook.ipynb"
BASE_METADATA = HERE / "base479" / "kernel-metadata.json"
OWNER = "turhantas"
INSERT_BEFORE = "## 4. What this run did"


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def build(out_dir: Path, layers: list[str], title: str, extra_datasets: list[str]) -> Path:
    notebook = json.loads(BASE.read_text())
    cells = notebook["cells"]
    at = next(i for i, c in enumerate(cells)
              if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(INSERT_BEFORE))
    sources = [(HERE / "layers" / f"{name}.py").read_text() for name in layers]
    notebook["cells"] = cells[:at] + [code_cell(s) for s in sources] + cells[at:]
    notebook["metadata"]["casmi"]["repository_layers"] = layers
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "notebook.ipynb").write_text(json.dumps(notebook, indent=1))
    base_meta = json.loads(BASE_METADATA.read_text())
    slug = title.lower().replace(" ", "-")
    metadata = {
        "id": f"{OWNER}/{slug}", "title": title, "code_file": "notebook.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": base_meta["dataset_sources"] + extra_datasets,
        "kernel_sources": [], "competition_sources": base_meta["competition_sources"], "model_sources": [],
        "docker_image": base_meta["docker_image"], "docker_image_pinning_type": "original",
        "machine_shape": base_meta["machine_shape"]}
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir / "notebook.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--layers", nargs="*", default=["00_guard", "01_diagnostics"])
    parser.add_argument("--title", default="casmi26 public base layers")
    parser.add_argument("--datasets", nargs="*", default=[])
    args = parser.parse_args()
    print(build(args.out_dir, args.layers, args.title, args.datasets))


if __name__ == "__main__":
    main()
