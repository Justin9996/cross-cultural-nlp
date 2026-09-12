import argparse, re, html
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------- IO ----------------
def read_csv_flexible(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)

# ---------------- text utils ----------------
def has_zh(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))

def clean_text(s: str) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("•", " ").replace("·", " ").replace("—", " ").replace("–", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---------------- stats ----------------
def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(float); q = q.astype(float)
    p = p/(p.sum()+1e-12); q = q/(q.sum()+1e-12)
    m = 0.5*(p+q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log((a[mask]+1e-12)/(b[mask]+1e-12))))
    return 0.5*kl(p, m) + 0.5*kl(q, m)

# ---------------- column pick ----------------
# 目标：优先用“原文”列（评论），其次才用“Processed_评论”等衍生列
CANDIDATES = [
    "评论_raw", "review_raw",
    "评论", "review", "body", "text",
    "text_clean", "text_for_analysis",
    "Processed_评论", "Processed_Comment", "processed_text",
]

def pick_text_col(df: pd.DataFrame, prefer: str | None = None) -> str:
    if prefer:
        if prefer in df.columns:
            return prefer
        raise ValueError(f"你指定的文本列不存在：{prefer}。可用列：{list(df.columns)}")
    for c in CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"找不到文本列。可用列：{list(df.columns)}")

def self_check_inputs(df: pd.DataFrame, name: str, prefer_col: str | None):
    col = pick_text_col(df, prefer_col)
    empty = int(df[col].fillna("").astype(str).str.strip().eq("").sum())
    sample = df[col].fillna("").astype(str).head(200).tolist()
    zh_ratio = float(np.mean([has_zh(x) for x in sample])) if sample else 0.0
    print(f"\n========== INPUT CHECK: {name} ==========")
    print("rows:", len(df))
    print("cols:", list(df.columns))
    print("text_col:", col, "| empty_text:", empty)
    print("sample_zh_ratio(200):", round(zh_ratio, 3))
    print("sample_preview(3):")
    print(pd.Series(sample[:3]).to_string(index=False))
    print("========== END CHECK ==========\n")
    return col

# ---------------- BERTopic build ----------------
def build_bertopic(min_topic_size: int, nr_topics: str, seed: int, embedding_model_name: str):
    from bertopic import BERTopic

    # multilingual embeddings (核心：不用翻译全文)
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

    # HDBSCAN（Windows 上不一定好装，所以提供 fallback）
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

    # Vectorizer：如果你 JD 清洗后是“分词+空格”，会更好；
    # 如果还是整段中文也能跑，只是关键词可读性会差一点。
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english"  # 只去英文停用词（中文不动）
    )

    model = BERTopic(
        language="multilingual",
        embedding_model=emb,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=min_topic_size,
        nr_topics=None if nr_topics == "auto" else int(nr_topics),
        calculate_probabilities=True,
        verbose=True
    )
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jd", default="processed_jd_comments.csv")
    ap.add_argument("--amz", default="processed_amazon_comments.csv")
    ap.add_argument("--jd_text_col", default="", help="可选：指定JD文本列名")
    ap.add_argument("--amz_text_col", default="", help="可选：指定Amazon文本列名")
    ap.add_argument("--outdir", default="outputs_bertopic_multiemb")
    ap.add_argument("--max_docs_per_platform", type=int, default=5000)
    ap.add_argument("--min_topic_size", type=int, default=20)
    ap.add_argument("--nr_topics", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embedding_model", default="paraphrase-multilingual-MiniLM-L12-v2",
                    help="多语句向量模型，首次运行会自动下载")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    jd = read_csv_flexible(args.jd)
    amz = read_csv_flexible(args.amz)

    jd_col = self_check_inputs(jd, "JD", args.jd_text_col.strip() or None)
    amz_col = self_check_inputs(amz, "Amazon", args.amz_text_col.strip() or None)

    jd2 = pd.DataFrame({"platform": "jd", "text": jd[jd_col].fillna("").astype(str).map(clean_text)})
    amz2 = pd.DataFrame({"platform": "amazon", "text": amz[amz_col].fillna("").astype(str).map(clean_text)})

    # 过滤太短的 & 限制数量（避免CPU太慢）
    jd2 = jd2[jd2["text"].str.len() >= 10].head(args.max_docs_per_platform).copy()
    amz2 = amz2[amz2["text"].str.len() >= 10].head(args.max_docs_per_platform).copy()

    df = pd.concat([jd2, amz2], ignore_index=True)
    df["doc_id"] = [f"{p}_{i:06d}" for i, p in enumerate(df["platform"].tolist())]

    print("[INFO] Combined docs:", len(df),
          "| JD:", int((df["platform"]=="jd").sum()),
          "| Amazon:", int((df["platform"]=="amazon").sum()))
    print("[INFO] embedding_model:", args.embedding_model)

    topic_model = build_bertopic(args.min_topic_size, args.nr_topics, args.seed, args.embedding_model)
    topics, probs = topic_model.fit_transform(df["text"].tolist())

    df["topic"] = topics
    if probs is not None:
        df["topic_prob"] = [float(np.max(p)) if p is not None and len(p) else np.nan for p in probs]
    else:
        df["topic_prob"] = np.nan

    assign_path = outdir / "bertopic_assignments.csv"
    df.to_csv(assign_path, index=False, encoding="utf-8-sig")
    print("Saved:", assign_path)

    info = topic_model.get_topic_info()

    # 统计每个topic在两平台的数量（包含 -1，方便看离群占比）
    ctab_all = df.groupby(["topic", "platform"]).size().unstack(fill_value=0)
    ctab_all["total"] = ctab_all.sum(axis=1)
    ctab_all = ctab_all.reset_index().rename(columns={"topic": "Topic"})

    info2 = info.merge(ctab_all, on="Topic", how="left").fillna(0)
    info_path = outdir / "bertopic_topics.csv"
    info2.to_csv(info_path, index=False, encoding="utf-8-sig")
    print("Saved:", info_path)

    print("\n========== OUTPUT CHECK (BERTopic) ==========")
    n_topics = int(info[info["Topic"] != -1].shape[0])
    outliers = int((df["topic"] == -1).sum())
    print("n_topics (exclude -1):", n_topics)
    print("outlier_docs (-1):", outliers)

    cols_show = ["Topic", "Count", "Name"]
    if "jd" in info2.columns: cols_show += ["jd"]
    if "amazon" in info2.columns: cols_show += ["amazon"]
    if "total" in info2.columns: cols_show += ["total"]
    print("\nTop 10 topics:")
    print(info2.head(10)[cols_show].to_string(index=False))

    # JS divergence 用 Topic != -1，更稳定
    usable = ctab_all[ctab_all["Topic"] != -1].copy()
    if "jd" not in usable.columns: usable["jd"] = 0
    if "amazon" not in usable.columns: usable["amazon"] = 0
    p = usable["jd"].to_numpy()
    q = usable["amazon"].to_numpy()
    js = js_divergence(p, q) if (p.sum() > 0 and q.sum() > 0) else np.nan
    print("\nJS divergence (topic distribution jd vs amazon, exclude -1):", js)

    jd_share = p/(p.sum()+1e-12)
    amz_share = q/(q.sum()+1e-12)
    usable["share_gap"] = np.abs(jd_share - amz_share)
    top_gap = usable.sort_values("share_gap", ascending=False).head(10)[["Topic", "jd", "amazon", "share_gap"]]
    print("\nTop differing topics (by share gap):")
    print(top_gap.to_string(index=False))
    print("========== END OUTPUT CHECK ==========\n")

if __name__ == "__main__":
    main()
