from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from classification_studio.engine import train_experiment, predict_texts, score_table, explain_text, MODELS
from classification_studio.text import CleaningConfig, prepare_frame

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def frame():
    raw=pd.read_csv(ROOT/'samples/support_tickets.csv')
    return prepare_frame(raw,'text','label')[0]


def test_vocabulary_is_learned_only_from_training_rows():
    raw=pd.DataFrame({'text':[f'common item token{i} category{j}' for j in range(2) for i in range(j*12,(j+1)*12)],
                      'label':['A']*12+['B']*12})
    data,_=prepare_frame(raw,'text','label',CleaningConfig(stopwords='None'))
    run=train_experiment(data,MODELS[:2],CleaningConfig(stopwords='None'),{'ngram_max':1})
    for result in run['results'].values():
        vocabulary=result['pipeline'].named_steps['features'].vectorizer_.vocabulary_
        for i in run['test_idx']:
            token=f'token{i}'
            assert token not in vocabulary
        assert set(result['errors'].row_id)==set(data.iloc[run['test_idx']].row_id)
    assert set(run['train_idx']).isdisjoint(run['test_idx'])


@pytest.mark.parametrize('name',MODELS)
def test_all_classifiers_and_unfamiliar_input(frame,name):
    run=train_experiment(frame,[name],CleaningConfig(),{'extra_features':True},trees=50,cv=name==MODELS[0])
    pipeline=run['results'][name]['pipeline']
    output,_=predict_texts(pipeline,['Please refund the duplicate payment.','','zxqvblarp'])
    assert output.prediction.iloc[0] in pipeline.classes_
    assert output.prediction.iloc[1:].eq('').all()
    assert output.review.iloc[2]=='No known vocabulary'
    scores,kind=score_table(pipeline,'Please refund the duplicate payment.')
    assert len(scores)==4
    if name=='Linear SVM': assert kind=='decision_margin'
    else: assert np.isclose(scores.probability.sum(),1)
    assert 0<=run['results'][name]['metrics']['macro_f1']<=1


def test_binary_linear_contributions_agree_with_decision():
    data,_=prepare_frame(pd.DataFrame({'text':['red apple fruit','sweet apple harvest','apple orchard fresh','green apple juice',
                                               'diesel truck road','large truck highway','truck engine fuel','freight truck transport'],
                                      'label':['fruit']*4+['truck']*4}),'text','label')
    run=train_experiment(data,['Linear SVM'],CleaningConfig(),{'ngram_max':1})
    pipeline=run['results']['Linear SVM']['pipeline']
    label=pipeline.predict(['fresh apple fruit'])[0]
    explanation=explain_text(pipeline,'fresh apple fruit',label,1000)
    model=pipeline.named_steps['model']
    sign=1 if label==pipeline.classes_[1] else -1
    expected=float(pipeline.decision_function(['fresh apple fruit'])[0])*sign
    assert np.isclose(explanation.contribution.sum()+model.intercept_[0]*sign,expected)


def test_singleton_label_is_rejected():
    frame=pd.DataFrame({'text':['apple fruit','truck freight','diesel transport'],'label':['A','B','B']})
    with pytest.raises(ValueError,match='at least two unique'):
        train_experiment(frame,['Logistic Regression'],CleaningConfig(),{})
