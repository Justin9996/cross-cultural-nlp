import argparse, re, html, json
from pathlib import Path
import numpy as np
import pandas as pd

def read_csv_flexible(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig","utf-8","gbk","gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)

def clean_text(s: str) -> str:
    if s is None or (isinstance(s,float) and pd.isna(s)): return ""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>"," ", s)
    s = s.replace("•"," ").replace("·"," ").replace("—"," ").replace("–"," ")
    s = re.sub(r"\s+"," ", s).strip()
    return s

CANDIDATES = ["评论_raw","review_raw","评论","review","body","text","text_clean","text_for_analysis","Processed_评论","processed_text"]
def pick_text_col(df: pd.DataFrame, prefer: str|None=None) -> str:
    if prefer:
        if prefer in df.columns: return prefer
        raise ValueError(f"指定文本列不存在：{prefer}。可用列：{list(df.columns)}")
    for c in CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f"找不到文本列。可用列：{list(df.columns)}")

def has_zh(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))

def build_bertopic(min_topic_size: int, nr_topics: str, seed: int, embedding_model_name: str):
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(embedding_model_name)

    # UMAP
    try:
        from umap import UMAP
        umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
        print("[INFO] Using UMAP.")
    except Exception as e:
        print("[WARN] UMAP not available -> PCA fallback:", repr(e))
        from sklearn.decomposition import PCA
        umap_model = PCA(n_components=5, random_state=seed)

    # HDBSCAN
    try:
        from hdbscan import HDBSCAN
        hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean",
                                cluster_selection_method="eom", prediction_data=True)
        print("[INFO] Using HDBSCAN.")
    except Exception as e:
        print("[WARN] HDBSCAN not available -> KMeans fallback:", repr(e))
        from sklearn.cluster import KMeans
        k = 20 if nr_topics == "auto" else int(nr_topics)
        hdbscan_model = KMeans(n_clusters=k, random_state=seed, n_init="auto")

    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer_model = CountVectorizer(
        ngram_range=(1,2),
        min_df=2,
        max_df=0.95,
        stop_words="english"  # 只去英文停用词
    )

    model = BERTopic(
        language="multilingual",
        embedding_model=emb,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=min_topic_size,
        nr_topics=None if nr_topics=="auto" else int(nr_topics),
        calculate_probabilities=True,
        verbose=True
    )
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--platform", default="platform")
    ap.add_argument("--text_col", default="", help="可选：指定文本列名")
    ap.add_argument("--max_docs", type=int, default=5000)
    ap.add_argument("--min_topic_size", type=int, default=20)
    ap.add_argument("--nr_topics", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embedding_model", default="paraphrase-multilingual-MiniLM-L12-v2")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    df0 = read_csv_flexible(args.in_csv)
    col = pick_text_col(df0, args.text_col.strip() or None)

    # -------- INPUT CHECK --------
    texts_raw = df0[col].fillna("").astype(str)
    empty = int(texts_raw.str.strip().eq("").sum())
    sample = texts_raw.head(200).tolist()
    zh_ratio = float(np.mean([has_zh(x) for x in sample])) if sample else 0.0
    print("\n========== INPUT CHECK ==========")
    print("in_csv:", args.in_csv)
    print("rows:", len(df0), "cols:", list(df0.columns))
    print("text_col:", col, "empty_text:", empty)
    print("sample_zh_ratio(200):", round(zh_ratio, 3))
    print("sample_preview(3):")
    print(pd.Series(sample[:3]).to_string(index=False))
    print("========== END CHECK ==========\n")

    df = pd.DataFrame({
        args.platform: Path(args.in_csv).stem,
        "text": texts_raw.map(clean_text)
    })
    df = df[df["text"].str.len() >= 10].head(args.max_docs).copy()
    df["doc_id"] = [f"{Path(args.in_csv).stem}_{i:06d}" for i in range(len(df))]

    print("[INFO] Using docs:", len(df), "| embedding_model:", args.embedding_model)

    topic_model = build_bertopic(args.min_topic_size, args.nr_topics, args.seed, args.embedding_model)
    topics, probs = topic_model.fit_transform(df["text"].tolist())
    df["topic"] = topics
    df["topic_prob"] = [float(np.max(p)) if p is not None and len(p) else np.nan for p in (probs if probs is not None else [None]*len(df))]

    # assignments
    assign_path = outdir / "assignments.csv"
    df.to_csv(assign_path, index=False, encoding="utf-8-sig")
    print("Saved:", assign_path)

    # topics info
    info = topic_model.get_topic_info()
    info_path = outdir / "topics.csv"
    info.to_csv(info_path, index=False, encoding="utf-8-sig")
    print("Saved:", info_path)

    # topic embeddings (用于后续对齐)
    # BERTopic 内部有 topic_embeddings_（如果 calculate_probabilities/embedding_model 可用）
    emb_path = outdir / "topic_embeddings.npy"
    if getattr(topic_model, "topic_embeddings_", None) is not None:
        np.save(emb_path, topic_model.topic_embeddings_)
        print("Saved:", emb_path)
    else:
        print("[WARN] topic_embeddings_ not available; alignment will be harder.")

    # -------- OUTPUT CHECK --------
    print("\n========== OUTPUT CHECK ==========")
    n_topics = int(info[info["Topic"] != -1].shape[0])
    outliers = int((df["topic"] == -1).sum())
    print("n_topics(exclude -1):", n_topics)
    print("outlier_docs(-1):", outliers)
    print("Top 10 topics:")
    print(info.head(10)[["Topic","Count","Name"]].to_string(index=False))
    print("========== END OUTPUT CHECK ==========\n")

if __name__ == "__main__":
    main()
