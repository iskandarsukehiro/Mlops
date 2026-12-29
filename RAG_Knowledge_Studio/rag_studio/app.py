from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import plotly.express as px
import streamlit as st

from . import engine
from .local_ai import load_embedder, load_generator, generate_answer
from .text import CleaningConfig, json_bytes
from .io_utils import csv_bytes
from .ui import PALETTE, setup, hero, cards, sidebar, metrics, plot, footer, navigate

ROOT=Path(__file__).resolve().parents[1]
QUESTIONS=["How early should I book a research lab?", "What file formats can I upload?", "How often are research progress reports due?"]


def demo_documents():
    return json.loads((ROOT/"samples"/"demo_knowledge.json").read_text())


def initialize():
    if st.session_state.get("initialized"):
        return
    docs=engine.normalize_documents(demo_documents())
    index=engine.build_index(docs)
    st.session_state.update(initialized=True,documents=docs,index=index,chat=[],retrieval=None,
                            embedder=None,data_name="Example Research Hub · synthetic demo")


def change_documents(documents, name=None):
    st.session_state.documents=engine.normalize_documents(documents) if documents else []
    st.session_state.index=None
    st.session_state.embedder=None
    st.session_state.chat=[]
    st.session_state.retrieval=None
    if name: st.session_state.data_name=name


def index_required():
    if st.session_state.index is None:
        st.info("Build the updated index in Knowledge base before searching or asking a question.")
        st.button("Open Knowledge base",on_click=navigate,args=("Knowledge base",))
        return False
    return True


def overview():
    index=st.session_state.index
    documents=st.session_state.documents
    metrics([("Source documents",len(set(d["source"] for d in documents))),
             ("Indexed passages",len(index.chunks) if index else 0),
             ("Search vocabulary",f"{len(index.features.vectorizer_.vocabulary_):,}" if index else "—"),
             ("Questions answered",len(st.session_state.chat))])
    st.write("")
    cards([("Build your collection","Bring in PDFs, text, tables, or images with optional OCR. Preserve filenames and page references."),
           ("Inspect the evidence","Tune chunking, preview retrieved passages, and compare keyword, semantic, or hybrid retrieval."),
           ("Ask with sources","Read exact evidence excerpts offline, or enable a local language model for generated answers.")])
    st.write("")
    st.button("Ask the demo documents",type="primary",on_click=navigate,args=("Ask your documents",))
    st.info("The included Research Hub handbook is fictional demo content. Replace it with your own documents for real use.")
    if index is not None:
        a,b=st.columns(2)
        with a:
            st.subheader("Knowledge coverage")
            counts=index.chunks.groupby("source").size().rename("passages").reset_index()
            plot(px.bar(counts,x="passages",y="source",orientation="h",color_discrete_sequence=PALETTE),"coverage",350)
        with b:
            st.subheader("Passage lengths")
            plot(px.histogram(index.chunks,x="characters",nbins=15,color_discrete_sequence=PALETTE),"passage_lengths",350)
        st.caption(f"Active retrieval engine: {index.backend}. Default operation needs no API key and no model downloads.")


def knowledge_base():
    st.subheader("Manage source documents")
    st.caption("Changing the collection clears its index and chat history. Build the index again to use the updated sources.")
    mode=st.radio("Add sources",["Upload files","Paste text","Demo collection"],horizontal=True)
    if mode=="Upload files":
        files=st.file_uploader("PDF, TXT, MD, CSV, XLSX or images",type=["pdf","txt","md","csv","xlsx","png","jpg","jpeg","tif","tiff"],accept_multiple_files=True)
        ocr=st.selectbox("Image OCR language",["eng","msa","eng+msa"],format_func=lambda x:{"eng":"English","msa":"Malay","eng+msa":"English + Malay"}[x])
        st.caption("OCR needs the optional Python package and a Tesseract installation. Text PDFs work in the default installation.")
        if st.button("Add uploaded sources",type="primary"):
            if not files:
                st.warning("Choose at least one file.")
            else:
                try:
                    collected=[]
                    with st.spinner("Extracting document text..."):
                        for upload in files:
                            collected.extend(engine.extract_documents(upload.getvalue(),upload.name,ocr))
                    change_documents(st.session_state.documents+collected,"Uploaded document collection")
                    st.success(f"Added {len(collected)} document sections. Build the index below.")
                except Exception as exc:
                    st.error(f"No files in this batch were added: {exc}")
    elif mode=="Paste text":
        with st.form("paste_source"):
            title=st.text_input("Source name",value="Research notes",max_chars=150)
            content=st.text_area("Document text",height=210)
            add=st.form_submit_button("Add text source",type="primary")
        if add:
            if not content.strip():
                st.warning("Paste readable text before adding a source.")
            else:
                try:
                    change_documents(st.session_state.documents+[{"source":title.strip() or "Research notes","page":None,"text":content}],"Custom document collection")
                    st.success("Text source added. Build the index below.")
                except ValueError as exc: st.error(str(exc))
    else:
        st.info("Six fictional handbook documents are included for teaching and testing.")
        if st.button("Replace collection with demo"):
            change_documents(demo_documents(),"Example Research Hub · synthetic demo")
            st.success("Demo restored. Build the index below.")
    docs=st.session_state.documents
    if docs:
        listing=pd.DataFrame(docs)
        listing["characters"]=listing.text.str.len()
        st.dataframe(listing[["source","page","characters"]],width="stretch",hide_index=True)
        with st.expander("Read or remove a source"):
            sources=list(dict.fromkeys(d["source"] for d in docs))
            chosen=st.selectbox("Source to inspect",sources)
            for section in [d for d in docs if d["source"]==chosen][:20]:
                if section["page"] is not None: st.caption(f"Page {section['page']}")
                st.text(section["text"])
            remove=st.multiselect("Sources to remove",sources)
            if st.button("Remove selected sources",disabled=not remove):
                change_documents([d for d in docs if d["source"] not in remove])
                st.rerun()
        st.download_button("Export source collection (JSON)",json_bytes(docs),"knowledge_sources.json","application/json")
    else:
        st.info("Your collection is empty. Add text or reload the demo.")
    st.divider()
    st.subheader("Build the retrieval index")
    with st.form("index_settings"):
        a,b,c=st.columns(3)
        size=a.slider("Chunk length (characters)",200,1600,800,100)
        overlap=b.slider("Overlap (characters)",0,300,120,20)
        stopwords=c.selectbox("Stop words",["English","Malay","English + Malay","None"])
        semantic=st.checkbox("Enable MiniLM semantic embeddings",value=False)
        allow=st.checkbox("Allow downloading optional AI model files",value=False)
        st.caption("Keyword search runs immediately. Semantic search requires requirements-ai.txt; model downloads need internet and are cached on the hosting machine.")
        build=st.form_submit_button("Build index",type="primary",width="stretch")
    if build:
        try:
            with st.spinner("Chunking documents and building the retrieval index..."):
                embedder=load_embedder(allow) if semantic else None
                candidate=engine.build_index(st.session_state.documents,size,overlap,CleaningConfig(stopwords=stopwords),embedder)
            st.session_state.index=candidate
            st.session_state.embedder=embedder
            st.session_state.chat=[]
            st.session_state.retrieval=None
            st.success(f"Index ready: {len(candidate.chunks):,} passages · {candidate.backend}")
        except Exception as exc:
            st.error(f"Index could not be built: {exc}")
    index=st.session_state.index
    if index is not None:
        metrics([("Passages",len(index.chunks)),("Chunk length",index.settings["chunk_size"]),
                 ("Overlap",index.settings["overlap"]),("Indexed terms",len(index.features.vectorizer_.vocabulary_))])
        with st.expander("Inspect the chunks"):
            st.dataframe(index.chunks,width="stretch",hide_index=True)
            st.download_button("Download passage inventory (CSV)",csv_bytes(index.chunks),"indexed_passages.csv","text/csv")


def retrieval_controls(prefix):
    index=st.session_state.index
    a,b,c=st.columns(3)
    options=["Keyword","Semantic","Hybrid"] if index.embeddings is not None else ["Keyword"]
    mode=a.selectbox("Retrieval method",options,key=prefix+"mode")
    k=b.slider("Passages to retrieve",1,8,4,key=prefix+"k")
    minimum=c.slider("Minimum cosine similarity",0.,.80,.08,.02,key=prefix+"minimum")
    diverse=st.checkbox("Reduce repeated or overlapping passages",value=True,key=prefix+"diverse")
    return mode,k,minimum,diverse


def source_panels(hits,prefix):
    for hit in hits:
        page=f" · page {int(hit['page'])}" if pd.notna(hit.get("page")) else ""
        with st.expander(f"[{hit['citation']}] {hit['source']}{page}"):
            st.caption(f"Keyword cosine {hit['keyword_cosine']:.3f} · Semantic cosine {hit['semantic_cosine']:.3f} · Characters {hit['start']}–{hit['end']}")
            st.text(hit["text"])
            st.caption(f"Chunk ID: {hit['chunk_id']}")


def retrieval_lab():
    if not index_required(): return
    st.subheader("See what the retriever finds")
    with st.form("retrieval_search"):
        query=st.text_input("Search question",value=QUESTIONS[0])
        mode,k,minimum,diverse=retrieval_controls("lab_")
        search=st.form_submit_button("Retrieve passages",type="primary")
    if search:
        try:
            start=perf_counter()
            hits=engine.retrieve(st.session_state.index,query,k,minimum,mode,st.session_state.embedder,diverse)
            st.session_state.retrieval={"query":query,"hits":hits,"seconds":perf_counter()-start,"mode":mode}
        except Exception as exc: st.error(str(exc))
    result=st.session_state.get("retrieval")
    if result is None:
        st.info("Run a search to inspect ranking scores and source passages.")
        return
    st.caption(f"Results for: {result['query']} · {result['seconds']:.3f} s · {result['mode']} retrieval")
    hits=result["hits"]
    if not hits:
        st.warning("No passages met the similarity threshold. Adjust the question, threshold, or collection.")
        return
    summary=pd.DataFrame(hits)[["citation","source","page","retrieval_score","keyword_cosine","semantic_cosine"]]
    plot(px.bar(summary,x="citation",y="retrieval_score",color="source",color_discrete_sequence=PALETTE),"retrieval_scores",310)
    st.dataframe(summary,width="stretch",hide_index=True)
    st.caption("Cosine and reciprocal-rank fusion scores describe retrieval relevance; they are not answer confidence or probabilities.")
    source_panels(hits,"lab")
    with st.expander("Inspect the retrieved context"):
        context="\n\n".join(f"[{h['citation']}] {h['source']}\n{h['text']}" for h in hits)
        st.code(context,language=None)
        st.caption("A small language model may use only part of this context. The answer view reports any truncation.")
    st.download_button("Download retrieval evidence (JSON)",json_bytes(result),"retrieval_evidence.json","application/json")


def ask():
    if not index_required(): return
    with st.expander("Answer and retrieval settings",expanded=not bool(st.session_state.chat)):
        mode,k,minimum,diverse=retrieval_controls("ask_")
        answer_mode=st.selectbox("Answer mode",["Evidence excerpts (offline)","Local FLAN-T5 (optional)"])
        allow=st.checkbox("Allow local AI model download",value=False)
        st.caption("Evidence mode quotes source text. Local FLAN-T5 generates text on the hosting machine and requires optional AI packages. Each question is retrieved independently; include context in follow-up questions.")
    pending=None
    if not st.session_state.chat:
        st.subheader("Try a question from the demo")
        for column,question in zip(st.columns(3),QUESTIONS):
            if column.button(question,width="stretch"): pending=question
    for i,entry in enumerate(st.session_state.chat):
        with st.chat_message("user"): st.write(entry["question"])
        with st.chat_message("assistant"):
            st.markdown(entry["answer"])
            st.caption(f"{entry['answer_mode']} · {entry['seconds']:.2f} s · {len(entry['hits'])} retrieved passages")
            if entry.get("note"): st.info(entry["note"])
            source_panels(entry["hits"],f"chat{i}")
    question=st.chat_input("Ask a question about your indexed documents",max_chars=2000) or pending
    if question:
        try:
            start=perf_counter()
            with st.spinner("Retrieving source evidence..."):
                index=st.session_state.index
                hits=engine.retrieve(index,question,k,minimum,mode,st.session_state.embedder,diverse)
                answer=engine.evidence_answer(index,question,hits)
                used_mode="Evidence excerpts"
                note=None
                if hits and answer_mode.startswith("Local"):
                    try:
                        tokenizer,model=load_generator(allow)
                        generated=generate_answer(tokenizer,model,question,hits)
                        if generated["valid_citations"]:
                            answer=generated["answer"]
                            used_mode="Local FLAN-T5"
                            note="Generated text can contain mistakes; check the source passages."
                        else:
                            note="The local model did not return valid source references. Showing literal evidence excerpts."
                        if generated["context_truncated"]:
                            note=(note or "")+" Some context was shortened to fit the local model's token budget."
                    except Exception as exc:
                        note=f"Local AI is unavailable: {exc}. Showing evidence excerpts."
            st.session_state.chat.append({"question":question,"answer":answer,"hits":hits,"answer_mode":used_mode,
                                           "note":note,"seconds":perf_counter()-start,"time":datetime.now(timezone.utc).isoformat()})
            st.rerun()
        except Exception as exc:
            st.error(f"Could not answer: {exc}. Evidence excerpts mode works without optional AI packages.")
    if st.session_state.chat:
        st.divider()
        a,b,c=st.columns(3)
        a.download_button("Download chat (JSON)",json_bytes(st.session_state.chat),"document_chat.json","application/json",width="stretch")
        transcript="# Document conversation\n\n"+"\n\n".join(f"## Question\n{e['question']}\n\n{e['answer']}\n\nSources: "+", ".join(f"[{h['citation']}] {h['source']}" for h in e["hits"]) for e in st.session_state.chat)
        b.download_button("Download chat (Markdown)",transcript.encode(),"document_chat.md","text/markdown",width="stretch")
        if c.button("Clear conversation",width="stretch"):
            st.session_state.chat=[]
            st.rerun()


def guide():
    st.subheader("A practical retrieval and answer workflow")
    st.markdown("""
1. **Add sources.** Upload readable PDFs, plain text, Markdown or tables. Images use optional Tesseract OCR; scanned PDFs must be OCR processed first.
2. **Build an index.** Chunks keep their source name, page, offsets and document ID. Overlap preserves context across chunk boundaries.
3. **Inspect retrieval.** Keyword search uses sparse TF-IDF cosine similarity. Optional MiniLM embeddings enable semantic search; hybrid retrieval combines ranks. Scores are not answer probabilities.
4. **Ask a specific question.** The default mode quotes relevant source sentences with source IDs. It does not synthesize a new answer. The optional FLAN-T5 mode generates from a bounded context and falls back to excerpts when source references are invalid.
5. **Verify and export.** Open the source passages and save your evidence or conversation. A relevant passage does not guarantee that a generated claim is correct.

The demo handbook is fictional. Files and questions are processed on the hosting machine. The default mode needs no internet connection after installation. AI model downloads contact the model host only when enabled; your documents are not sent to an external model API.

Limits: 15 MB per file, 150 PDF pages, 1,000 rows per knowledge table, 2 million source characters, 4,000 chunks, and 2,000 characters per question. Semantic MiniLM works best with short English passages; keyword mode also supports Malay text. The source collection and chat history last for this session.
""")
    with st.expander("Enable semantic retrieval and local generation"):
        st.code("python -m pip install -r requirements-ai.txt",language="bash")
        st.write("Build a semantic index in Knowledge base. Allow downloads for the first use, or pre-cache the models. Local generation uses google/flan-t5-small; semantic retrieval uses sentence-transformers/all-MiniLM-L6-v2. FAISS is used when installed; normalized NumPy search is the fallback.")
    with st.expander("Enable image OCR"):
        st.code("python -m pip install -r requirements-ocr.txt",language="bash")
        st.write("Install Tesseract separately and put it on PATH. For Malay OCR, install the msa language pack. See README.md for Windows, macOS and Linux setup.")


def main():
    setup("RAG Knowledge Studio | TextLab")
    initialize()
    route=sidebar("RAG Knowledge Studio",["Overview","Knowledge base","Retrieval lab","Ask your documents","Guide"],"Source-grounded document search with an offline evidence mode and optional local AI.")
    descriptions={"Overview":"Make your documents searchable and useful. Find relevant evidence, inspect its sources, and ask focused questions.",
                  "Knowledge base":"Bring your own documents, preserve their provenance, and build an index you can inspect.",
                  "Retrieval lab":"See the passages behind each result. Tune ranking, similarity thresholds, and context diversity.",
                  "Ask your documents":"Ask a focused question and follow the evidence back to its original source.",
                  "Guide":"Understand chunking, retrieval, answer modes, optional AI models, and source verification."}
    hero("RAG Knowledge Studio" if route=="Overview" else route,descriptions[route],chips=["Source citations","Offline evidence mode","Optional semantic search + local AI"])
    if route=="Overview": overview()
    elif route=="Knowledge base": knowledge_base()
    elif route=="Retrieval lab": retrieval_lab()
    elif route=="Ask your documents": ask()
    else: guide()
    footer()
