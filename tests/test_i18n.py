"""번역(한국어·English·日本語) 누락 검사 — 화면에 한국어가 섞여 나오지 않게."""

import json
import re

from kiosk.config import ROOT

WEB = ROOT / "web"
LANGS = ("en", "ja")


def _keys_by_lang():
    """web/i18n.js 의 I18N = { ko: {...}, en: {...}, ja: {...} } 에서 언어별 키 목록."""
    src = (WEB / "i18n.js").read_text(encoding="utf-8")
    body = src[src.index("const I18N = {"):src.index("let LANG")]
    starts = {m.group(1): m.end() for m in re.finditer(r"^  (ko|en|ja): \{", body, re.M)}
    order = sorted(starts, key=starts.get)
    out = {}
    for i, lang in enumerate(order):
        end = starts[order[i + 1]] if i + 1 < len(order) else len(body)
        block = re.sub(r"//[^\n]*", "", body[starts[lang]:end])
        out[lang] = set(re.findall(r"\b(\w+):\s*\"", block))
    return out


def test_화면_문구는_세_언어_모두_있음():
    keys = _keys_by_lang()
    assert set(keys) == {"ko", "en", "ja"} and len(keys["ko"]) > 50
    for lang in LANGS:
        missing = keys["ko"] - keys[lang]
        assert not missing, f"{lang} 번역 없음: {sorted(missing)}"


def test_화면_틀이_쓰는_키는_문구표에_있음():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'data-i18n(?:-html|-alt)?="(\w+)"', html))
    assert used and not (used - _keys_by_lang()["ko"])


def test_메뉴_데이터_번역():
    c = json.loads((WEB / "content" / "kiosk_content.json").read_text(encoding="utf-8"))
    for lang in LANGS:
        assert c["i18n"][lang]["title"] and c["i18n"][lang]["set_desc"]
        for cat in c["categories"]:
            assert cat["i18n"][lang]["name"], f"{cat['id']} {lang}"
            for it in cat["items"]:
                tr = it.get("i18n", {}).get(lang, {})
                assert tr.get("title") and tr.get("body") and tr.get("subtitle"), f"{it['title']} {lang}"


def test_데모_표기는_모든_언어에_있음():
    """언어마다 '수업용 데모 · 롯데리아와 무관' 안내가 그 언어로 들어 있어야 함 (프로젝트 규칙)."""
    src = (WEB / "i18n.js").read_text(encoding="utf-8")
    assert "수업용 데모 · 롯데리아와 무관" in src
    assert "Not affiliated with Lotteria" in src
    assert "ロッテリアとは無関係" in src
    assert 'note.textContent = t("demo_note")' in src
