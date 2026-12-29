"""Document-aware retrieval with an offline baseline and optional semantic embeddings."""
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .io_utils import MAX_BYTES, pdf_pages, read_table
from .text import CleaningConfig, TextFeatures, clean_text

MAX_CHUNKS=4000
MAX_CHARACTERS=2_000_000


def normalize_documents(documents):
    result=[]
    seen=set()
    for item in documents:
        text=str(item.get("text","")).strip()
        if not text:
            continue
        source=str(item.get("source","Pasted document"))
        page=item.get("page")
        identity=hashlib.sha256(f"{source}|{page}|{text}".encode()).hexdigest()[:16]
        if identity in seen:
            continue
        seen.add(identity)
        result.append({"document_id":identity,"source":source,"page":page,"text":text})
    if sum(len(d["text"]) for d in result)>MAX_CHARACTERS:
        raise ValueError("The knowledge base exceeds 2 million characters. Remove documents or create a smaller collection.")
    if not result:
        raise ValueError("Add at least one document with readable text.")
    return result


def extract_documents(content, name, ocr_language="eng"):
    if len(content)>MAX_BYTES:
        raise ValueError("Each file must be smaller than 15 MB.")
    name=Path(name).name
    suffix=Path(name).suffix.lower()
    if suffix==".pdf":
        return pdf_pages(content,name)
    if suffix in (".txt",".md"):
        try:
            text=content.decode("utf-8-sig")
        except UnicodeError:
            text=content.decode("cp1252")
        if not text.strip():
            raise ValueError("The text file is empty.")
        return [{"source":name,"page":None,"text":text}]
    if suffix in (".csv",".xlsx"):
        frame=read_table(content,name)
        if len(frame)>1000:
            raise ValueError("Knowledge tables are limited to 1,000 rows. Upload a smaller table.")
        rows=[]
        for i,record in enumerate(frame.to_dict("records"),2):
            text="; ".join(f"{k}: {v}" for k,v in record.items() if pd.notna(v))
            if text.strip():
                rows.append({"source":f"{name} · row {i}","page":None,"text":text})
        return rows
    if suffix in (".png",".jpg",".jpeg",".tif",".tiff"):
        try:
            import pytesseract
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise ValueError("Image OCR requires requirements-ocr.txt and the Tesseract program. See the setup guide.") from exc
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.width*image.height>20_000_000:
                    raise ValueError("Use an image smaller than 20 megapixels.")
                gray=ImageOps.autocontrast(ImageOps.exif_transpose(image).convert("L"))
                text=pytesseract.image_to_string(gray,lang=ocr_language,timeout=30).strip()
        except pytesseract.TesseractNotFoundError as exc:
            raise ValueError("Install the Tesseract program before using image OCR. See README.md.") from exc
        if not text:
            raise ValueError("OCR found no readable text. Try a sharper image and the matching language pack.")
        return [{"source":name,"page":1,"text":text}]
    raise ValueError("Supported files: PDF, TXT, Markdown, CSV, XLSX, PNG, JPG and TIFF.")


def chunk_documents(documents, size=800, overlap=120):
    if size<100 or overlap<0 or overlap>=size//2:
        raise ValueError("Choose a chunk length of at least 100 and overlap smaller than half the chunk length.")
    chunks=[]
    for doc in normalize_documents(documents):
        text=doc["text"]
        start=0
        ordinal=0
        while start<len(text):
            raw_end=min(len(text),start+size)
            end=raw_end
            if raw_end<len(text):
                boundary=text.rfind(" ",start+int(size*.6),raw_end)
                if boundary>start:
                    end=boundary
            raw=text[start:end]
            leading=len(raw)-len(raw.lstrip())
            value=raw.strip()
            if value:
                ordinal+=1
                chunks.append({"chunk_id":f"{doc['document_id']}-{ordinal}","document_id":doc["document_id"],
                               "source":doc["source"],"page":doc["page"],"start":start+leading,
                               "end":start+leading+len(value),"text":value,"characters":len(value)})
            if end>=len(text):
                break
            next_start=end-overlap
            # Start overlapping chunks at a word boundary, while guaranteeing progress.
            while next_start>start and text[next_start-1].isalnum() and text[next_start].isalnum():
                next_start-=1
            start=next_start if next_start>start else end
            if len(chunks)>MAX_CHUNKS:
                raise ValueError(f"The index exceeds {MAX_CHUNKS:,} chunks. Increase chunk length or remove documents.")
    if not chunks:
        raise ValueError("No readable chunks were created.")
    if len(chunks)>MAX_CHUNKS:
        raise ValueError(f"The index exceeds {MAX_CHUNKS:,} chunks. Increase chunk length or remove documents.")
    return pd.DataFrame(chunks)


@dataclass
class KnowledgeIndex:
    documents: list
    chunks: pd.DataFrame
    features: TextFeatures
    matrix: object
    embeddings: object=None
    faiss_index: object=None
    backend: str="TF-IDF cosine"
    settings: dict=None


def build_index(documents, size=800, overlap=120, cleaning=None, embedder=None):
    documents=normalize_documents(documents)
    chunks=chunk_documents(documents,size,overlap)
    features=TextFeatures(cleaning=cleaning or CleaningConfig(),max_features=20000,ngram_max=2)
    try:
        matrix=features.fit_transform(chunks.text.tolist()).tocsr()
    except ValueError as exc:
        raise ValueError("The documents contain no searchable vocabulary. Change cleaning or add more text.") from exc
    index=KnowledgeIndex(documents,chunks,features,matrix,settings={"chunk_size":size,"overlap":overlap,
                         "embedding_model":"sentence-transformers/all-MiniLM-L6-v2" if embedder else None,
                         "stopwords":features.cleaning.stopwords})
    if embedder is not None:
        embeddings=np.asarray(embedder.encode(chunks.text.tolist(),normalize_embeddings=True,
                                               convert_to_numpy=True,show_progress_bar=False),dtype=np.float32)
        embeddings/=np.maximum(np.linalg.norm(embeddings,axis=1,keepdims=True),1e-12)
        index.embeddings=embeddings
        index.backend="MiniLM cosine (NumPy) + TF-IDF"
        try:
            import faiss
            vector_index=faiss.IndexFlatIP(embeddings.shape[1])
            vector_index.add(embeddings)
            index.faiss_index=vector_index
            index.backend="MiniLM cosine (FAISS) + TF-IDF"
        except ImportError:
            pass
    return index


def retrieve(index, query, k=4, minimum=.08, mode="Keyword", embedder=None, diversify=True):
    query=query.strip()
    if not query:
        raise ValueError("Enter a question or search phrase.")
    if len(query)>2000:
        raise ValueError("Keep the question below 2,000 characters.")
    if k<1:
        raise ValueError("Retrieve at least one passage.")
    lexical=np.asarray((index.features.transform([query])@index.matrix.T).toarray()).ravel()
    semantic=np.zeros(len(index.chunks),dtype=float)
    if mode in ("Semantic","Hybrid"):
        if index.embeddings is None or embedder is None:
            raise ValueError("Build a semantic index before using Semantic or Hybrid retrieval.")
        vector=np.asarray(embedder.encode([query],normalize_embeddings=True,convert_to_numpy=True,
                                         show_progress_bar=False),dtype=np.float32)
        vector/=np.maximum(np.linalg.norm(vector,axis=1,keepdims=True),1e-12)
        if index.faiss_index is not None:
            values,positions=index.faiss_index.search(vector,len(index.chunks))
            semantic[positions[0]]=values[0]
        else:
            semantic=index.embeddings@vector[0]
    if mode=="Keyword":
        scores=lexical
        relevance=lexical
    elif mode=="Semantic":
        scores=semantic
        relevance=semantic
    elif mode=="Hybrid":
        scores=np.zeros(len(lexical))
        for values in (lexical,semantic):
            order=np.argsort(values)[::-1]
            ranks=np.empty(len(order));ranks[order]=np.arange(1,len(order)+1)
            scores+=np.where(values>0,1/(60+ranks),0)
        relevance=np.maximum(lexical,semantic)
    else:
        raise ValueError("Choose Keyword, Semantic or Hybrid retrieval.")
    candidates=np.flatnonzero((relevance>=minimum)&(relevance>0))
    candidates=candidates[np.argsort(scores[candidates])[::-1]][:min(50,max(k*6,k))]
    selected=[]
    if len(candidates) and diversify:
        similarities=cosine_similarity(index.matrix[candidates])
        base=scores[candidates]/max(float(scores[candidates].max()),1e-12)
        remaining=list(range(len(candidates)))
        picked=[]
        while remaining and len(picked)<k:
            best=max(remaining,key=lambda i:.75*base[i]-.25*(similarities[i,picked].max() if picked else 0))
            picked.append(best);remaining.remove(best)
        selected=candidates[picked].tolist()
    else:
        selected=candidates[:k].tolist()
    hits=[]
    for rank,position in enumerate(selected,1):
        record=index.chunks.iloc[position].to_dict()
        record.update(citation=f"S{rank}",retrieval_score=float(scores[position]),
                      keyword_cosine=float(lexical[position]),semantic_cosine=float(semantic[position]))
        hits.append(record)
    return hits


def evidence_answer(index, query, hits):
    if not hits:
        return "I could not find enough supporting information in the indexed documents. Try a more specific question or add a relevant source."
    query_vector=index.features.transform([query])
    lines=[]
    for hit in hits[:3]:
        sentences=[s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+",hit["text"]) if s.strip()]
        if not sentences:
            continue
        scores=np.asarray((index.features.transform(sentences)@query_vector.T).toarray()).ravel()
        best=np.argsort(scores)[-min(2,len(scores)):]
        text=" ".join(sentences[i] for i in sorted(best))
        # Literal excerpts remain visibly quoted and tied to actual retrieved passages.
        literal=lambda value:re.sub(r"([\\`*_{}\[\]()#+.!|>])",r"\\\1",str(value))
        lines.append(f"> {literal(text)}\n>\n> [{hit['citation']}] {literal(hit['source'])}"+(f", page {int(hit['page'])}" if pd.notna(hit["page"]) else ""))
    return "Relevant excerpts from your documents:\n\n"+"\n\n".join(lines)


def index_signature(index):
    raw="|".join(d["document_id"] for d in index.documents)+repr(index.settings)
    return hashlib.sha256(raw.encode()).hexdigest()
