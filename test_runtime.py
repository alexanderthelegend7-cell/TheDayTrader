import pytest

def test_streamlit_initial_render():
    pytest.importorskip('streamlit'); pytest.importorskip('yfinance')
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file('app.py',default_timeout=30).run()
    assert not app.exception
    assert any('V6' in x.value for x in app.title)
