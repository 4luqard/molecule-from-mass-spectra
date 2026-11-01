"""Builds the Kaggle notebook: the public 0.479 notebook, unchanged, with this repository's layers appended.

The layers run after the 0.479 notebook's own final layer (its cell 17) and before its report cells. Each layer reads
the files the earlier stages left in /kaggle/working and may rewrite submission.csv; a layer that fails or produces an
invalid file leaves submission.csv as it was (see public/layers/00_guard.py).

Usage: python3 public/build.py OUT_DIR [--layers NAME ...] [--pre NAME ...] [--patches NAME ...] [--title TITLE]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "base479" / "notebook.ipynb"
BASE_METADATA = HERE / "base479" / "kernel-metadata.json"
OWNER = "turhantas"
INSERT_BEFORE = "## 4. What this run did"


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


PIPELINE_CELL = "BUNDLE = materialise_sources()"


def patch_frozen(cells: list[dict], name: str) -> str:
    """Applies public/patches/NAME.py to the pinned pipeline in the sources cell; returns the new pinned SHA-256."""
    spec = importlib.util.spec_from_file_location(name, HERE / "patches" / f"{name}.py")
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    index = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "FROZEN_B64 = '" in "".join(c["source"]))
    source = "".join(cells[index]["source"])
    encoded = re.search(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", source, re.M)
    pinned = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", source, re.M)
    raw = base64.b64decode(encoded.group(1))
    assert hashlib.sha256(raw).hexdigest() == pinned.group(1), "the base's pinned pipeline does not match its hash"
    frozen = patch.apply(json.loads(raw))
    new_raw = json.dumps(frozen).encode()
    digest = hashlib.sha256(new_raw).hexdigest()
    source = source.replace(encoded.group(0), f"FROZEN_B64 = '{base64.b64encode(new_raw).decode()}'")
    source = source.replace(pinned.group(0), f"FROZEN_SHA256 = '{digest}'")
    cells[index]["source"] = source
    return digest


def build(out_dir: Path, layers: list[str], title: str, extra_datasets: list[str], pre: list[str] = (),
          patches: list[str] = ()) -> Path:
    notebook = json.loads(BASE.read_text())
    cells = notebook["cells"]
    digests = {name: patch_frozen(cells, name) for name in patches}
    at = next(i for i, c in enumerate(cells)
              if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(INSERT_BEFORE))
    sources = [(HERE / "layers" / f"{name}.py").read_text() for name in layers]
    cells = cells[:at] + [code_cell(s) for s in sources] + cells[at:]
    if pre:
        run = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith(PIPELINE_CELL))
        cells = cells[:run] + [code_cell((HERE / "layers" / f"{name}.py").read_text()) for name in pre] + cells[run:]
    notebook["cells"] = cells
    notebook["metadata"]["casmi"]["repository_layers"] = list(layers)
    notebook["metadata"]["casmi"]["repository_pre_layers"] = list(pre)
    notebook["metadata"]["casmi"]["repository_patches"] = digests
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
    parser.add_argument("--pre", nargs="*", default=[], help="layers run before the pipeline")
    parser.add_argument("--patches", nargs="*", default=[], help="public/patches/ modules applied to the pinned pipeline")
    args = parser.parse_args()
    print(build(args.out_dir, args.layers, args.title, args.datasets, args.pre, args.patches))


if __name__ == "__main__":
    main()
