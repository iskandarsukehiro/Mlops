import json
from pathlib import Path
import re
import numpy as np
import pytest
from rag_studio.engine import build_index, retrieve, evidence_answer, chunk_documents, normalize_documents, extract_documents
from rag_studio.local_ai import build_prompt

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def documents(): return json.loads((ROOT/'samples/demo_knowledge.json').read_text())


def test_keyword_retrieval_citations_abstention_and_topk(documents):
    index=build_index(documents)
    hits=retrieve(index,'How early should I book a research lab?',k=20)
    assert 1<=len(hits)<=len(index.chunks)
    assert hits[0]['source']=='Demo_Lab_Booking.txt'
    assert [h['citation'] for h in hits]==[f'S{i}' for i in range(1,len(hits)+1)]
    answer=evidence_answer(index,'How early should I book a research lab?',hits)
    assert '24 hours' in answer and '[S1]' in answer
    assert not retrieve(index,'zxqvblarp wqzxpno',minimum=.01)
    assert 'could not find' in evidence_answer(index,'unknown',[])
    with pytest.raises(ValueError,match='semantic index'):
        retrieve(index,'research lab',mode='Semantic')


def test_chunks_preserve_exact_source_offsets_and_overlap():
    text=' '.join(f'word{i}' for i in range(200))
    docs=[{'source':'long.txt','page':2,'text':text}]
    chunks=chunk_documents(docs,200,40)
    assert len(chunks)>1
    for row in chunks.to_dict('records'):
        assert text[row['start']:row['end']]==row['text']
        assert row['page']==2 and row['source']=='long.txt'
    assert chunks.start.iloc[1]<chunks.end.iloc[0]
    with pytest.raises(ValueError,match='overlap'):
        chunk_documents(docs,200,120)
    assert len(normalize_documents(docs+docs))==1


class FakeEmbedder:
    def encode(self,texts,**kwargs):
        words=['lab','book','grant','report','upload']
        return np.array([[.01+t.lower().count(word) for word in words] for t in texts],dtype=float)


def test_semantic_normalization_hybrid_ranking_and_bounded_k(documents):
    model=FakeEmbedder()
    index=build_index(documents,embedder=model)
    assert np.allclose(np.linalg.norm(index.embeddings,axis=1),1)
    for mode in ['Semantic','Hybrid']:
        hits=retrieve(index,'book lab',k=2,mode=mode,embedder=model,minimum=.01)
        assert len(hits)==2
        assert hits[0]['source']=='Demo_Lab_Booking.txt'
        assert hits[0]['retrieval_score']>0


class WordTokenizer:
    def encode(self,text,add_special_tokens=True): return text.split()
    def decode(self,tokens,**kwargs): return ' '.join(tokens)


def test_prompt_budget_preserves_question_and_cited_context():
    hits=[{'citation':f'S{i}','text':'evidence '*2000} for i in range(1,5)]
    prompt,used,truncated=build_prompt(WordTokenizer(),'When is the report due?',hits,max_input=200)
    assert len(prompt.split())<=200
    assert 'Question: When is the report due?' in prompt
    assert used==['S1','S2','S3'] and truncated
    with pytest.raises(ValueError,match='Shorten your question'):
        build_prompt(WordTokenizer(),'long '*500,hits,max_input=200)


def test_text_and_table_import_and_markdown_is_literal():
    docs=extract_documents(b'Lab booking requires 24 hours notice.','notes.txt')
    assert docs[0]['source']=='notes.txt'
    table=extract_documents(b'name,value\nnotice,24 hours\n','facts.csv')
    assert 'name: notice' in table[0]['text']
    malicious=[{'source':'demo.txt','page':None,'text':'Booking ![image](https://example.com/pixel) requires notice.'}]
    index=build_index(malicious)
    answer=evidence_answer(index,'Booking notice',retrieve(index,'Booking notice'))
    assert '\\!\\[image\\]' in answer
