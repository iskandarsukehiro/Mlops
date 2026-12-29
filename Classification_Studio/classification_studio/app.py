from pathlib import Path
import io
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from . import engine
from .io_utils import read_table, pdf_pages, split_text, csv_bytes
from .text import json_bytes
from .ui import (PALETTE, setup, hero, cards, sidebar, metrics, plot, downloads,
                 init_workspace, data_workspace, explore, feature_controls, footer, navigate)

ROOT=Path(__file__).resolve().parents[1]


def overview():
    frame=st.session_state.workspace
    run=st.session_state.run
    metrics([("Documents",f"{len(frame):,}"),("Target classes",frame.label.nunique()),
             ("Average words",f"{frame.clean_text.str.split().str.len().mean():.0f}"),
             ("Trained models",len(run["results"]) if run else 0)])
    st.write("")
    cards([("Prepare your data","Edit a dataset, map the text and label columns, and inspect the cleaning report."),
           ("Compare classifiers","Evaluate up to four models on the same stratified holdout and inspect their mistakes."),
           ("Explain predictions","Classify new documents, inspect class scores, and export results for review.")])
    st.write("")
    st.button("Open model experiments",type="primary",on_click=navigate,args=("Experiments",))
    st.caption("The bundled dataset is synthetic. Use your own representative data to measure real performance.")
    explore(frame,True)


def experiments():
    st.subheader("Train and compare")
    st.caption("Every model uses the same held-out rows. Vocabulary, IDF and feature scaling are fitted only on training rows.")
    with st.form("train_models"):
        selected=st.multiselect("Classifiers",engine.MODELS,default=engine.MODELS[:2])
        a,b,c=st.columns(3)
        split=a.slider("Holdout fraction",.10,.50,.25,.05)
        seed=b.number_input("Random seed",0,999999,42)
        strength=c.select_slider("Regularization C",options=[.1,.5,1.,2.,5.,10.],value=1.)
        a,b,c=st.columns(3)
        trees=a.slider("Random Forest trees",50,400,150,50)
        balance=b.checkbox("Balance class weights",value=True)
        cv=c.checkbox("Training-only cross-validation",value=False)
        features=feature_controls()
        submitted=st.form_submit_button("Train selected models",type="primary",width="stretch")
    if submitted:
        try:
            with st.spinner("Training pipelines and evaluating the shared holdout..."):
                run=engine.train_experiment(st.session_state.workspace,selected,st.session_state.cleaning,
                                            features,split,int(seed),strength,int(trees),balance,cv)
            st.session_state.run=run
            st.session_state.history.append({"time":run["created_at"],**run["leaderboard"].iloc[0].to_dict()})
            st.session_state.history=st.session_state.history[-15:]
            for key in ["single_prediction","batch_prediction","active_model","prediction_model","model_export"]:
                st.session_state.pop(key,None)
            st.success("Training completed. Results remain available as you explore the workspace.")
        except Exception as exc:
            st.error(f"Training could not complete: {exc}")
    run=st.session_state.run
    if run is None:
        st.info("Select your models and train to create a comparison.")
        return
    st.divider()
    st.subheader("Experiment results")
    board=run["leaderboard"]
    st.dataframe(board.style.format({"accuracy":"{:.3f}","macro_f1":"{:.3f}","weighted_f1":"{:.3f}",
                                     "balanced_accuracy":"{:.3f}","fit_seconds":"{:.2f}","cv_macro_f1":"{:.3f}"},na_rep="—"),
                 width="stretch",hide_index=True)
    st.caption(f"{run['train_rows']:,} train / {run['test_rows']:,} holdout rows · majority-class baseline {run['baseline_accuracy']:.1%} accuracy · seed {run['settings']['seed']}")
    st.caption("The leaderboard is an exploratory comparison. Confirm a selected model on fresh data before reporting final performance.")
    plot(px.bar(board,x="model",y=["accuracy","macro_f1"],barmode="group",
                color_discrete_sequence=PALETTE,labels={"value":"Score","model":"Classifier"}),"model_scores",300)
    name=st.selectbox("Inspect model",list(run["results"]),key="active_model")
    result=run["results"][name]
    score=result["metrics"]
    metrics([("Accuracy",f"{score['accuracy']:.1%}"),("Macro F1",f"{score['macro_f1']:.3f}"),
             ("Balanced accuracy",f"{score['balanced_accuracy']:.1%}"),("Training time",f"{score['fit_seconds']:.2f} s")])
    a,b=st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        normalized=st.checkbox("Normalize by true class",value=False)
        matrix=result["confusion"].astype(float)
        if normalized:
            matrix=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
        fig=px.imshow(matrix,x=result["labels"],y=result["labels"],text_auto=".2f" if normalized else True,
                      color_continuous_scale=["#eef8f8","#087f8c"],labels={"x":"Predicted class","y":"True class","color":"Proportion" if normalized else "Documents"})
        plot(fig,"confusion",380)
    with b:
        st.subheader("Per-class performance")
        st.dataframe(result["report"].round(3),width="stretch")
        st.caption(result["cv_note"])
    tabs=st.tabs(["Error analysis","Model vocabulary","Export experiment"])
    with tabs[0]:
        errors=result["errors"].copy()
        only=st.checkbox("Show misclassified documents only",value=True)
        if only:
            errors=errors[~errors.correct]
        query=st.text_input("Search evaluation documents")
        if query:
            errors=errors[errors.text.str.contains(query,case=False,regex=False)]
        st.dataframe(errors,width="stretch",hide_index=True)
        st.caption(f"{len(errors)} matching holdout documents")
        downloads(result["errors"],"holdout_predictions","holdout")
    with tabs[1]:
        terms=engine.top_model_terms(result["pipeline"])
        if terms.empty:
            st.info("Per-class signed term weights are available for Logistic Regression and Linear SVM.")
        else:
            label=st.selectbox("Class to explain",list(result["labels"]))
            subset=terms[terms["class"]==label].sort_values("weight")
            plot(px.bar(subset,x="weight",y="term",orientation="h",color_discrete_sequence=PALETTE),"model_terms")
            st.caption("These coefficients describe model association, not causal effects.")
        st.caption(f"Training vocabulary: {len(result['pipeline'].named_steps['features'].vectorizer_.vocabulary_):,} features")
    with tabs[2]:
        metadata={"created_at":run["created_at"],"settings":run["settings"],
                  "train_rows":run["train_rows"],"test_rows":run["test_rows"],
                  "baseline_accuracy":run["baseline_accuracy"],
                  "leaderboard":board.astype(object).where(pd.notna(board),None).to_dict("records")}
        st.download_button("Download experiment settings (JSON)",json_bytes(metadata),"classification_experiment.json","application/json")
        st.download_button("Download comparison (CSV)",csv_bytes(board),"model_comparison.csv","text/csv")
        if st.button("Prepare trained model download"):
            buffer=io.BytesIO()
            joblib.dump({"pipeline":result["pipeline"],"model_name":name,"metadata":metadata},buffer)
            st.session_state.model_export=(name,buffer.getvalue())
        ready=st.session_state.get("model_export")
        if ready and ready[0]==name:
            st.download_button("Download trained pipeline",ready[1],"trained_classifier.joblib","application/octet-stream")
        st.caption("The exported pipeline uses the training partition. Keep this app package and the same dependency versions when loading it in Python.")
    with st.expander("Recent runs in this session"):
        st.dataframe(pd.DataFrame(st.session_state.history),width="stretch",hide_index=True)


def predict():
    run=st.session_state.run
    if run is None:
        st.info("Train a model in Experiments to unlock predictions.")
        st.button("Open Experiments",on_click=navigate,args=("Experiments",))
        return
    name=st.selectbox("Prediction model",list(run["results"]),key="prediction_model")
    pipeline=run["results"][name]["pipeline"]
    threshold=st.slider("Flag probabilities below",.30,.95,.60,.05,disabled=not hasattr(pipeline,"predict_proba"))
    if not hasattr(pipeline,"predict_proba"):
        st.caption("Linear SVM returns decision margins. Margins are not probabilities; the probability threshold does not apply.")
    single,batch=st.tabs(["Single document","Batch prediction"])
    with single:
        with st.form("single_predict"):
            text=st.text_area("Text to classify",value="My payment was charged twice. Please refund the duplicate transaction.",height=150)
            submit=st.form_submit_button("Classify document",type="primary")
        if submit:
            out,_=engine.predict_texts(pipeline,[text],threshold)
            st.session_state.single_prediction={"model":name,"output":out,"text":text,"run":run["created_at"]}
        saved=st.session_state.get("single_prediction")
        if saved and saved["model"]==name and saved["run"]==run["created_at"]:
            out=saved["output"]
            st.caption(f"Result for submitted text: {saved['text'][:160]}")
            if not out.prediction.iloc[0]:
                st.warning(out.review.iloc[0]+". Enter text with vocabulary covered by the training data.")
            else:
                st.success(f"Predicted class: {out.prediction.iloc[0]}")
                if "probability" in out and out.probability.iloc[0]<threshold:
                    st.warning("Low model probability. Review this prediction.")
                scores,kind=engine.score_table(pipeline,saved["text"])
                plot(px.bar(scores,x="class",y=kind,color="class",color_discrete_sequence=PALETTE),"prediction_scores",300)
                if kind=="probability":
                    st.caption("Probabilities are model estimates; they have not been calibrated on a separate validation set.")
                contributions=engine.explain_text(pipeline,saved["text"],out.prediction.iloc[0])
                if not contributions.empty:
                    st.subheader("Words behind the prediction")
                    plot(px.bar(contributions,x="contribution",y="term",orientation="h",color="contribution",
                                color_continuous_scale=["#dc5574","#f4f7fb","#087f8c"]),"explanation")
                    st.caption("Signed feature contributions to the selected class's linear score. The intercept is not shown.")
    with batch:
        upload=st.file_uploader("Upload documents for prediction",type=["csv","xlsx","pdf","txt"],key="batch_upload")
        if upload is None:
            st.caption("CSV / Excel: choose a text column. PDF / TXT: split extracted text into documents.")
            return
        try:
            if upload.name.lower().endswith((".pdf",".txt")):
                mode=st.selectbox("Split document into",["Paragraphs","Lines","Fixed chunks"])
                size=st.slider("Chunk length",200,2000,800,100)
                if upload.name.lower().endswith(".pdf"):
                    parts=pdf_pages(upload.getvalue(),upload.name)
                    raw=pd.concat([split_text(p["text"],mode,size) for p in parts],ignore_index=True)
                else:
                    raw=split_text(upload.getvalue().decode("utf-8-sig"),mode,size)
                text_col="text"
            else:
                raw=read_table(upload.getvalue(),upload.name)
                options=raw.columns.tolist()
                text_col=st.selectbox("Batch text column",options,index=options.index("text") if "text" in options else 0)
            if len(raw)>20000:
                raise ValueError("Batch prediction accepts at most 20,000 documents.")
            st.dataframe(raw.head(20),width="stretch",hide_index=True)
            if st.button("Classify batch",type="primary"):
                texts=raw[text_col].fillna("").astype(str).tolist()
                out,_=engine.predict_texts(pipeline,texts,threshold)
                result=raw.reset_index(drop=True).copy()
                for column in out.columns:
                    if column!="text": result["model_"+column]=out[column]
                st.session_state.batch_prediction={"output":result,"model":name,"run":run["created_at"],"file":upload.name}
            saved=st.session_state.get("batch_prediction")
            if saved and saved["model"]==name and saved["run"]==run["created_at"]:
                st.caption(f"Saved results for {saved['file']}")
                st.dataframe(saved["output"],width="stretch",hide_index=True)
                downloads(saved["output"],"classified_documents","batch")
        except Exception as exc:
            st.error(f"Could not classify this batch: {exc}")


def guide():
    st.subheader("A practical classification workflow")
    st.markdown("""
1. **Prepare labeled text.** One row per document; one column for its class. Use at least two unique documents per class, preferably many more.
2. **Apply your workspace.** Select text and label columns, review cleaning, and correct conflicting labels. English and Malay stop-word lists are optional.
3. **Compare models.** Accuracy counts all correct predictions. Macro F1 gives every class equal weight. Balanced accuracy averages class recall.
4. **Inspect errors.** The confusion matrix shows true classes on rows and predictions on columns. Training-only cross-validation refits vocabulary in every fold.
5. **Predict and export.** Use single text, CSV, Excel, PDF or TXT. Empty text and unfamiliar vocabulary are marked for review.

The holdout is never used to learn vocabulary or scaling. Cleaned duplicates are consolidated before splitting. Linear SVM scores are margins, while the other classifiers expose uncalibrated probabilities. Numeric length features are optional and scaled rather than appended as large raw counts.

Runs live in this session; export results before closing it. Files are processed on the machine hosting the app. A public CSV URL requests that public data source; no API key or external AI service is used.
""")
    with st.expander("Technical references"):
        st.markdown("[Scikit-learn: preventing data leakage](https://scikit-learn.org/stable/common_pitfalls.html) · [Streamlit app testing](https://docs.streamlit.io/develop/api-reference/app-testing)")


def main():
    setup("Classification Studio | TextLab")
    init_workspace(ROOT/"samples"/"support_tickets.csv",True)
    route=sidebar("Classification Studio",["Overview","Data workspace","Experiments","Predict","Guide"],"Supervised text classification with transparent model evaluation.")
    subtitles={"Overview":"Turn labeled text into clear decisions. Explore your data, compare models, and understand every prediction.",
               "Data workspace":"Prepare reliable inputs with editable tables, column mapping, and language-aware cleaning.",
               "Experiments":"Compare classifiers with reproducible splits, interactive diagnostics, and useful error analysis.",
               "Predict":"Classify a single document or a full batch, with scores and explanations for review.",
               "Guide":"Understand the workflow, the metrics, and the limits of each experiment."}
    hero("Classification Studio" if route=="Overview" else route,subtitles[route],chips=["Supervised learning","4 classifiers","CSV · Excel · PDF"])
    if route=="Overview": overview()
    elif route=="Data workspace": data_workspace(ROOT/"samples"/"support_tickets.csv",True)
    elif route=="Experiments": experiments()
    elif route=="Predict": predict()
    else: guide()
    footer()
