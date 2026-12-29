"""Supervised experiments with a single stratified split and train-only pipelines."""
from dataclasses import asdict
from datetime import datetime, timezone
from time import perf_counter
import math

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .text import TextFeatures, clean_text

MODELS = ["Logistic Regression", "Linear SVM", "Random Forest", "Multinomial Naive Bayes"]


def make_model(name, seed=42, c=1.0, trees=150, balance=True):
    weight = "balanced" if balance else None
    if name == MODELS[0]:
        return LogisticRegression(C=c, max_iter=2500, class_weight=weight, random_state=seed)
    if name == MODELS[1]:
        return LinearSVC(C=c, class_weight=weight, random_state=seed, max_iter=5000)
    if name == MODELS[2]:
        return RandomForestClassifier(n_estimators=trees, random_state=seed,
                                      class_weight=weight, n_jobs=2)
    if name == MODELS[3]:
        return MultinomialNB(alpha=1.0, fit_prior=not balance)
    raise ValueError("Choose a supported model.")


def train_experiment(frame, models, cleaning, feature_config, test_size=.25, seed=42,
                     c=1.0, trees=150, balance=True, cv=False):
    counts = frame.label.value_counts()
    if len(counts) < 2:
        raise ValueError("Training needs at least two target classes.")
    if len(counts) > 30:
        raise ValueError("Use a target with at most 30 classes in this interactive app.")
    if counts.min() < 2:
        raise ValueError("Each class needs at least two unique documents for a stratified split.")
    if not models:
        raise ValueError("Select at least one classifier.")
    n_test = max(len(counts), math.ceil(len(frame) * test_size))
    if len(frame) - n_test < len(counts):
        raise ValueError("The chosen test split leaves too few training rows. Add data or reduce the split.")
    train_idx, test_idx = train_test_split(np.arange(len(frame)), test_size=n_test,
                                          stratify=frame.label, random_state=seed)
    train = frame.iloc[train_idx]
    test = frame.iloc[test_idx]
    baseline = DummyClassifier(strategy="most_frequent").fit(train.text, train.label)
    baseline_accuracy = accuracy_score(test.label, baseline.predict(test.text))
    results, leaderboard = {}, []
    for name in models:
        pipeline = Pipeline([("features", TextFeatures(cleaning=cleaning, **feature_config)),
                             ("model", make_model(name, seed, c, trees, balance))])
        start = perf_counter()
        try:
            pipeline.fit(train.text.tolist(), train.label)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}. Reduce minimum document frequency or check your text.") from exc
        seconds = perf_counter() - start
        predictions = pipeline.predict(test.text.tolist())
        labels = pipeline.classes_
        report = pd.DataFrame(classification_report(test.label, predictions, labels=labels,
                                                    output_dict=True, zero_division=0)).T
        errors = test[["row_id","text","label"]].copy()
        errors["prediction"] = predictions
        errors["correct"] = errors.label == errors.prediction
        record = {"model":name, "accuracy":accuracy_score(test.label,predictions),
                  "macro_f1":f1_score(test.label,predictions,average="macro",zero_division=0),
                  "weighted_f1":f1_score(test.label,predictions,average="weighted",zero_division=0),
                  "balanced_accuracy":balanced_accuracy_score(test.label,predictions),
                  "fit_seconds":seconds, "cv_macro_f1":None}
        cv_note = "Not requested"
        if cv:
            folds = min(3, int(train.label.value_counts().min()))
            if folds >= 2:
                scores = cross_val_score(pipeline, train.text.tolist(), train.label, scoring="f1_macro",
                                         cv=StratifiedKFold(folds,shuffle=True,random_state=seed),n_jobs=1)
                record["cv_macro_f1"] = float(np.mean(scores))
                cv_note = f"{folds}-fold training-only CV; SD {np.std(scores):.3f}"
            else:
                cv_note = "Skipped: a training class has fewer than two rows"
        results[name] = dict(pipeline=pipeline, report=report, errors=errors,
                              confusion=confusion_matrix(test.label,predictions,labels=labels),
                              labels=labels, metrics=record, cv_note=cv_note)
        leaderboard.append(record)
    return dict(results=results, leaderboard=pd.DataFrame(leaderboard).sort_values("macro_f1",ascending=False),
                baseline_accuracy=baseline_accuracy, train_rows=len(train), test_rows=len(test),
                train_idx=train_idx, test_idx=test_idx,
                settings=dict(cleaning=asdict(cleaning), features=feature_config, test_fraction=len(test)/len(frame),
                              seed=seed, regularization_c=c, trees=trees, balanced=balance, models=models, cv=cv),
                created_at=datetime.now(timezone.utc).isoformat())


def predict_texts(pipeline, texts, threshold=.60):
    texts = list(texts)
    features = pipeline.named_steps["features"]
    cleaned = [clean_text(t,features.cleaning) for t in texts]
    known = np.asarray(features.vectorizer_.transform(cleaned).getnnz(axis=1)).ravel()
    pred = pipeline.predict(texts)
    probabilities = pipeline.predict_proba(texts) if hasattr(pipeline,"predict_proba") else None
    out = pd.DataFrame({"text":texts,"prediction":pred,"known_features":known})
    if probabilities is not None:
        out["probability"] = probabilities.max(axis=1)
        out["review"] = np.where(out.probability < threshold,"Low probability","Ready")
    else:
        out["review"] = "Ready (margin model)"
    empty = np.array([not x.strip() for x in cleaned])
    out.loc[known==0,"review"] = "No known vocabulary"
    out.loc[empty,"review"] = "Empty after cleaning"
    out.loc[(known==0)|empty,"prediction"] = ""
    if "probability" in out:
        out.loc[(known==0)|empty,"probability"] = np.nan
    return out, probabilities


def score_table(pipeline, text):
    labels = pipeline.classes_
    if hasattr(pipeline,"predict_proba"):
        values = pipeline.predict_proba([text])[0]
        return pd.DataFrame({"class":labels,"probability":values}), "probability"
    margin = np.asarray(pipeline.decision_function([text]))
    values = np.array([-margin[0],margin[0]]) if margin.ndim==1 else margin[0]
    return pd.DataFrame({"class":labels,"decision_margin":values}), "decision_margin"


def explain_text(pipeline, text, label, limit=18):
    model = pipeline.named_steps["model"]
    if not hasattr(model,"coef_"):
        return pd.DataFrame()
    features = pipeline.named_steps["features"]
    names = features.get_feature_names_out()
    index = int(np.flatnonzero(pipeline.classes_==label)[0])
    weights = model.coef_[0] * (1 if index==1 else -1) if len(pipeline.classes_)==2 else model.coef_[index]
    values = features.transform([text]).tocsr()
    contributions = values.data * weights[values.indices]
    out = pd.DataFrame({"term":names[values.indices],"contribution":contributions})
    if out.empty:
        return out
    return out.loc[out.contribution.abs().nlargest(limit).index].sort_values("contribution")


def top_model_terms(pipeline, limit=10):
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["features"].get_feature_names_out()
    if not hasattr(model,"coef_"):
        return pd.DataFrame()
    rows=[]
    for i,label in enumerate(pipeline.classes_):
        weights = model.coef_[0] * (1 if i==1 else -1) if len(pipeline.classes_)==2 else model.coef_[i]
        for j in np.argsort(weights)[-limit:][::-1]:
            rows.append({"class":label,"term":names[j],"weight":weights[j]})
    return pd.DataFrame(rows)
