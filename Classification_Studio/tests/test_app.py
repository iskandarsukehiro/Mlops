from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]


def button(app,label):
    return next(b for b in app.button if b.label==label)


def test_train_predict_persistence_and_workspace_invalidation():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
    assert not app.exception
    app.radio(key='route').set_value('Experiments').run()
    button(app,'Train selected models').click().run()
    assert not app.exception and not app.error
    assert len(app.session_state['run']['results'])==2
    app.checkbox[0].set_value(False).run()
    assert app.session_state['run'] is not None
    app.radio(key='route').set_value('Predict').run()
    button(app,'Classify document').click().run()
    assert app.session_state['single_prediction']['output'].prediction.iloc[0]
    app.radio(key='route').set_value('Overview').run()
    app.radio(key='route').set_value('Predict').run()
    assert app.session_state['single_prediction']['output'].prediction.iloc[0]
    app.radio(key='route').set_value('Data workspace').run()
    next(c for c in app.checkbox if c.label=='Remove numbers').check()
    button(app,'Apply workspace').click().run()
    assert not app.exception
    assert app.session_state['run'] is None
    app.radio(key='route').set_value('Guide').run()
    assert not app.exception
