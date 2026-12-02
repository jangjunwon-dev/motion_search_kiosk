"""training/filter_overlap.py — 추가 HaGRID 사진 중 기존 데이터와 겹치는 것/시험용과 같은 사람 빼기."""

import json

from training.filter_overlap import filter_overlap, user_index


def _put(root, split, stem):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (root / "images" / split / f"{stem}.jpg").write_bytes(b"x")
    (root / "labels" / split / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n")


def test_remove_duplicates_and_test_users(tmp_path):
    ref, extra, ann = tmp_path / "ref", tmp_path / "extra", tmp_path / "ann"
    _put(ref, "train", "a")
    _put(ref, "test", "t1")
    for s in ("a", "t2", "b"):
        _put(extra, "train", s)
    ann.mkdir()
    (ann / "one.json").write_text(json.dumps({
        "a": {"user_id": "u1"}, "t1": {"user_id": "u9"}, "t2": {"user_id": "u9"},
        "b": {"user_id": "u2"}}))
    res = filter_overlap(extra, ref, user_index(ann))
    assert res == {"같은 사진": 1, "시험용과 같은 사람": 1, "남음": 1}
    assert [p.stem for p in (extra / "images/train").iterdir()] == ["b"]
    assert [p.stem for p in (extra / "labels/train").iterdir()] == ["b"]
