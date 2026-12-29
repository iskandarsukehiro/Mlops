from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]


def button(app,label): return next(b for b in app.button if b.label==label)


def test_chat_evidence_persistence_and_index_invalidation():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
    assert not app.exception
    app.radio(key='route').set_value('Ask your documents').run()
    button(app,'How early should I book a research lab?').click().run()
    assert not app.exception and not app.error
    assert len(app.session_state['chat'])==1
    assert '24 hours' in app.session_state['chat'][0]['answer']
    app.radio(key='route').set_value('Retrieval lab').run()
    button(app,'Retrieve passages').click().run()
    assert app.session_state['retrieval']['hits']
    app.radio(key='route').set_value('Knowledge base').run()
    next(r for r in app.radio if r.label=='Add sources').set_value('Paste text').run()
    next(t for t in app.text_area if t.label=='Document text').set_value('The library reading room closes at 6 PM.')
    button(app,'Add text source').click().run()
    assert app.session_state['index'] is None
    assert not app.session_state['chat']
    button(app,'Build index').click().run()
    assert app.session_state['index'] is not None
    app.radio(key='route').set_value('Guide').run()
    assert not app.exception
