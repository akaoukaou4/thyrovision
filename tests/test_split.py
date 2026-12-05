import pytest

from thyrovision.data.split import (
    HEADER,
    Record,
    build_split,
    canonical_bytes,
    manifest_hash,
    verify_manifest,
    write_manifest,
)


def make_records():
    recs = []
    for i in range(60):  # 15 malignant, 45 benign train patients
        for k in range(2):
            recs.append(
                Record("train", f"P{i:03d}", f"P{i:03d}_{k}", 1 if i % 4 == 0 else 0)
            )
    for i in range(60, 80):
        for k in range(2):
            recs.append(Record("test", f"P{i:03d}", f"P{i:03d}_{k}", i % 2))
    return recs


def patients_of(rows, split):
    return {p for s, p, _ in rows if s == split}


def test_no_patient_in_two_splits():
    rows = build_split(make_records())
    tr, va, te = (patients_of(rows, s) for s in ("train", "validation", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_every_image_assigned_once_and_test_untouched():
    recs = make_records()
    rows = build_split(recs)
    assert len(rows) == len({r[2] for r in rows}) == len(recs)
    assert {r[2] for r in rows if r[0] == "test"} == {
        r.image_id for r in recs if r.split == "test"
    }


def test_validation_is_stratified_by_patient_label():
    rows = build_split(make_records())
    val = patients_of(rows, "validation")
    malignant = [p for p in val if int(p[1:]) % 4 == 0]
    assert len(val) == 9 and len(malignant) == 2  # 15% of 15 and of 45, rounded


def test_removal_happens_before_split_and_only_in_train():
    rows = build_split(make_records(), remove_image_ids=["P001_0"])
    assert "P001_0" not in {r[2] for r in rows}
    assert "P001_1" in {r[2] for r in rows}
    with pytest.raises(ValueError):
        build_split(make_records(), remove_image_ids=["P070_0"])  # a test image


def test_deterministic_and_seed_matters():
    assert build_split(make_records()) == build_split(make_records())
    assert build_split(make_records(), seed=1) != build_split(make_records(), seed=2)


def test_conflicting_labels_and_shared_patients_raise():
    recs = make_records() + [Record("train", "P000", "P000_9", 0)]
    with pytest.raises(ValueError):
        build_split(recs)
    recs = make_records() + [Record("test", "P000", "P000_8", 1)]
    with pytest.raises(ValueError):
        build_split(recs)


def test_hash_is_stable_and_canonical():
    rows = build_split(make_records())
    assert manifest_hash(rows) == manifest_hash(list(reversed(rows)))
    data = canonical_bytes(rows)
    assert data.startswith(b"split,patient_id,image_id\n") and b"\r" not in data
    changed = rows[:-1] + [(rows[-1][0], rows[-1][1], "other")]
    assert manifest_hash(changed) != manifest_hash(rows)


def test_hash_normalizes_unicode_to_nfc():
    composed = [("train", "P\u00e9", "a")]
    decomposed = [("train", "Pe\u0301", "a")]
    assert manifest_hash(composed) == manifest_hash(decomposed)


def write_valid(tmp_path):
    rows = build_split(make_records())
    path = tmp_path / "m.csv"
    write_manifest(rows, path)
    return rows, path


def make_images(root, rows):
    for split, _, image_id in rows:
        folder = root / ("test" if split == "test" else "train") / "images"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{image_id}.png").touch()


def test_valid_manifest_passes(tmp_path):
    rows, path = write_valid(tmp_path)
    make_images(tmp_path / "data", rows)
    errors, summary = verify_manifest(path, tmp_path / "data")
    assert errors == []
    assert summary["images"]["test"] == 40 and summary["patients"]["test"] == 20
    assert summary["sha256"] == manifest_hash(rows)


def test_patient_in_two_splits_fails(tmp_path):
    rows, path = write_valid(tmp_path)
    train_patient = next(p for s, p, _ in rows if s == "train")
    write_manifest(rows + [("test", train_patient, "extra_image")], path)
    errors, _ = verify_manifest(path)
    assert any("more than one split" in e for e in errors)


def test_image_assigned_twice_fails(tmp_path):
    rows, path = write_valid(tmp_path)
    write_manifest(rows + [("test", "P070", rows[0][2])], path)
    errors, _ = verify_manifest(path)
    assert any("more than once" in e for e in errors)


def test_bad_header_fails(tmp_path):
    path = tmp_path / "m.csv"
    path.write_bytes(b"patient_id,split,image_id\nP1,train,a\n")
    errors, _ = verify_manifest(path)
    assert errors and "header" in errors[0]


def test_missing_image_fails(tmp_path):
    rows, path = write_valid(tmp_path)
    make_images(tmp_path / "data", rows[1:])
    errors, _ = verify_manifest(path, tmp_path / "data")
    assert any("not found" in e for e in errors)


def test_non_canonical_file_fails(tmp_path):
    rows, path = write_valid(tmp_path)
    path.write_bytes(canonical_bytes(rows).replace(b"\n", b"\r\n"))
    errors, _ = verify_manifest(path)
    assert any("canonical" in e for e in errors)


def test_header_constant():
    assert HEADER == ("split", "patient_id", "image_id")
