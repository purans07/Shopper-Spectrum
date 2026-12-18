from streamlit.testing.v1 import AppTest
import pytest


def open_page(i):
    app=AppTest.from_file("../app.py",default_timeout=40).run()
    app.button(key=f"nav{i}").click().run()
    assert not app.exception and not app.error
    return app


def click(app,title):
    next(b for b in app.button if b.label==title).click().run()
    assert not app.error and not app.exception


@pytest.mark.parametrize("index",range(6))
def test_pages(index):
    a=open_page(index)
    if index==0:
        assert len(a.get("plotly_chart"))==6
        click(a,"Predict Customer Segment")
        assert len(a.number_input)==3
    if index==4:
        assert len(a.get("plotly_chart"))==7


def test_profiles(monkeypatch):
    from sklearn.pipeline import Pipeline
    monkeypatch.setattr(Pipeline,"fit",lambda *args:pytest.fail("training"))
    a=open_page(1)
    for name in ["High-Value","Regular","Occasional","At-Risk"]:
        click(a,name)
        click(a,"Predict Cluster")
        assert a.subheader[0].value==name
    a.number_input[0].set_value(50).run()
    assert not a.subheader
    click(a,"Reset")
    assert a.number_input[0].value==30
    assert a.number_input[0].min==0 and a.number_input[1].min==1


def test_search():
    a=open_page(2)
    for q in ["white hanging heart t-light holder","HEART T-LIGHT HOLDER","zzz utterly unknown","21655"]:
        a.text_input[0].set_value(q).run()
        click(a,"Get Recommendations")
        if q.startswith("white"):
            buttons=[b for b in a.button if b.label.startswith("Explore")]
            assert len(buttons)==5
            click(a,buttons[0].label)
            assert a.text_input[0].value=="21733"
        elif q.startswith("HEART"):
            assert len(a.selectbox[0].options)==2
            a.selectbox[0].select("21814").run()
            assert a.subheader
        elif q.startswith("zzz"):
            assert a.info
        else:
            assert "fallback" in a.subheader[-1].value
    click(a,"Clear Search")
    assert not a.text_input[0].value


def test_filters():
    a=open_page(3)
    a.selectbox[1].select("France").run()
    assert any("1 market(s)" in x.value for x in a.caption)
    a.selectbox[0].select("Product Performance").run()
    a.text_input[0].set_value("zzzzzzz unknown").run()
    assert a.info and not a.get("plotly_chart")
    for name in ["Purchase Trends","Customer Behaviour"]:
        a.selectbox[0].select(name).run()
        assert len(a.get("plotly_chart"))==4


def test_missing(monkeypatch):
    import ui.views.customer as sp
    def missing():
        raise ValueError("private-path")
    monkeypatch.setattr(sp,"load_segmentation_bundle",missing)
    a=AppTest.from_file("../app.py",default_timeout=30).run()
    click(a,"Find Similar Products")
    a.button(key="nav1").click().run()
    assert a.error and "private-path" not in a.error[0].value

def test_missing_catalog(monkeypatch):
    import ui.views.products as products
    def broken():
        raise ValueError("private-path")
    monkeypatch.setattr(products,"load_recommendation_artifacts",broken)
    a=AppTest.from_file("../app.py",default_timeout=40).run()
    a.button(key="nav2").click().run()
    assert "six matching files" in a.error[0].value and "private-path" not in a.error[0].value
