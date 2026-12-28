from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "src" / "app.py"


def test_the_dashboard_opens_on_a_sample():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    assert not app.warning  # a warning here means the trained model did not load
    assert any("lane lines found" in text.value or "lines" in text.value for text in app.markdown)
