"""Both Streamlit apps open without errors on synthetic data."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).parents[1] / "app"


@pytest.mark.parametrize("lang", ["en", "es"])
def test_main_app_creates_a_campaign_and_logs_a_call(lang, tmp_path, monkeypatch):
    monkeypatch.setenv("REPURCHASE_DB", str(tmp_path / "calls.db"))
    monkeypatch.setenv("APP_LANG", lang)
    for v in ("REPURCHASE_SOURCE", "REPURCHASE_CONTACTS", "REPURCHASE_NAMES"):
        monkeypatch.delenv(v, raising=False)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=180).run()
    assert not at.exception
    create = {"en": "Create campaign", "es": "Crear campaña"}[lang]
    next(b for b in at.button if b.label == create).click().run()
    assert not at.exception
    save = {"en": "Save and next", "es": "Guardar y seguir"}[lang]
    next(b for b in at.button if b.label == save).click().run()
    assert not at.exception

    from repurchase.calls import CallStore
    store = CallStore(tmp_path / "calls.db")
    assert len(store.calls(int(store.campaigns()["id"].iloc[0]))) == 1


def test_bot_demo_runs_a_round():
    at = AppTest.from_file(str(APP / "demo_bot.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.session_state["resultado"]) == 10
