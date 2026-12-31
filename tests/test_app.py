"""Run the actual Streamlit script and interact with the historical replay."""

from streamlit.testing.v1 import AppTest

from energy.data import ROOT


def test_replay_reveal_and_last_available_origin():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["Forecast replay", "Test results", "History & method"]
    assert len(app.get("plotly_chart")) == 3
    assert app.dataframe[0].value["Next Wh"].sum() == 510
    assert app.dataframe[0].value["Previous Wh"].sum() == 920
    assert len(app.dataframe[1].value) == 14
    app.toggle[0].set_value(False).run()
    assert not app.exception and not app.error
    assert "Next Wh" not in app.dataframe[0].value
    app.selectbox[0].select(app.selectbox[0].options[-1]).run()
    assert app.selectbox[1].options[-1] == "17:00"
    app.selectbox[1].select("17:00").run()
    app.toggle[0].set_value(True).run()
    assert not app.exception and not app.error
    assert "17:10 through 18:00" in app.caption[0].value
    assert len(app.dataframe[0].value["Next Wh"]) == 6
