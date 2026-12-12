import importlib.util
import json
from pathlib import Path

from PIL import Image

from thyrovision.data.split import write_manifest

_SPEC = importlib.util.spec_from_file_location(
    "check_size_shortcut",
    Path(__file__).resolve().parents[1] / "scripts" / "check_size_shortcut.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

SIZES = {"lanhtinh": (8, 6), "actinh": (12, 6)}


def _build(tmp_path, size_by_label=True):
    root = tmp_path / "data"
    for folder in ("train/images", "train/labels_orig", "test/images"):
        (root / folder).mkdir(parents=True)
    rows = []
    pid = 90000
    for split, per_class in (("train", 6), ("validation", 3), ("test", 1)):
        for label in ("lanhtinh", "actinh"):
            for _ in range(per_class):
                pid += 1
                for k in (1, 2):
                    image_id = f"{pid}_ab_{k}"
                    size = SIZES[label] if size_by_label else (10, 6)
                    folder = "test" if split == "test" else "train"
                    Image.new("L", size).save(
                        root / folder / "images" / f"{image_id}.png"
                    )
                    if split != "test":  # test labels are never created: never read
                        (
                            root / "train" / "labels_orig" / f"{image_id}.json"
                        ).write_text(json.dumps({"label": label}), encoding="utf-8")
                    rows.append((split, str(pid), image_id))
    manifest = tmp_path / "manifest.csv"
    write_manifest(rows, manifest)
    return manifest, root, rows


def test_size_linked_to_label_gives_high_auroc(tmp_path):
    manifest, root, _ = _build(tmp_path, size_by_label=True)
    r = mod.run(manifest, root)
    assert r["auroc"] > 0.95
    assert (r["train_patients"], r["val_patients"]) == (12, 6)
    assert (r["train_images"], r["val_images"]) == (24, 12)


def test_size_unrelated_to_label_gives_chance(tmp_path):
    manifest, root, _ = _build(tmp_path, size_by_label=False)
    assert abs(mod.run(manifest, root)["auroc"] - 0.5) < 0.05


def test_output_has_no_identifiers(tmp_path, capsys, monkeypatch):
    manifest, root, rows = _build(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--manifest", str(manifest), "--root", str(root)],
    )
    mod.main()
    out = capsys.readouterr().out
    assert "AUROC" in out
    assert not any(r[2] in out or r[1] in out for r in rows)
