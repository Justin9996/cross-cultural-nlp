import argparse, re, html, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------ IO & column picking ------------------
def read_csv_flexible(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig","utf-8","gbk","gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)

TEXT_CANDS = ["评论_zh","评论_raw","Processed_评论","text_for_analysis","text_clean","评论","review","body","text"]
RATING_CANDS = ["分数","评分","rating","score","stars","star"]

def pick_col(df: pd.DataFrame, cands, name="col"):
    for c in cands:
        if c in df.columns:
            return c
    raise ValueError(f"找不到{name}列，候选={cands}，可用列={list(df.columns)}")

def clean_text(s: str) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)): return ""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("•"," ").replace("·"," ").replace("—"," ").replace("–"," ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ------------------ sentiment (multilingual) ------------------
def build_sentiment_pipeline():
    # 多语情感：cardiffnlp/twitter-xlm-roberta-base-sentiment
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name)
    clf = pipeline("text-classification", model=mdl, tokenizer=tok, return_all_scores=True, device=-1)
    return clf

def sentiment_scores(texts, clf, batch_size=16, max_len=256):
    """
    输出：
    - sentiment_mean: 平均(p_pos - p_neg)
    - pos_rate/neg_rate: 以argmax label统计比例
    """
    # 该模型标签一般为: negative/neutral/positive（顺序可能不同，做映射）
    label_map = {}
    out_scores = []
    pos = neg = 0
    n = 0

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        res = clf(batch, truncation=True, max_length=max_len)
        for one in res:
            # one: list of dicts [{'label':..., 'score':...}, ...]
            # 建立 label->score
            d = {x["label"].lower(): float(x["score"]) for x in one}
            # 兼容 label 名称
            def get_score(key):
                for k in d.keys():
                    if key in k:
                        return d[k]
                return 0.0
            p_neg = get_score("neg")
            p_neu = get_score("neu")
            p_pos = get_score("pos")
            out_scores.append(p_pos - p_neg)

            # argmax label
            best = max(one, key=lambda x: x["score"])["label"].lower()
            if "pos" in best: pos += 1
            if "neg" in best: neg += 1
            n += 1

    s_mean = float(np.mean(out_scores)) if out_scores else np.nan
    pos_rate = pos / n if n else np.nan
    neg_rate = neg / n if n else np.nan
    return s_mean, pos_rate, neg_rate

# ------------------ complaint keyword rate ------------------
ZH_BAD = ["卡顿","发热","发烫","过热","掉电","续航差","信号差","问题","坏","退货","售后","失望","瑕疵","划痕"]
EN_BAD = ["overheat","hot","lag","slow","scratch","broken","issue","problem","return","refund","battery drain","defect","dent"]

def complaint_rate(texts):
    hit = 0
    n = 0
    for t in texts:
        s = (t or "").lower()
        if not s.strip(): 
            continue
        n += 1
        zh_hit = any(k in t for k in ZH_BAD)
        en_hit = any(k in s for k in EN_BAD)
        if zh_hit or en_hit:
            hit += 1
    return hit / n if n else np.nan

# ------------------ topic diversity from BERTopic assignments ------------------
def topic_stats(assign_csv: str):
    if not assign_csv:
        return np.nan, np.nan
    p = Path(assign_csv)
    if not p.exists():
        return np.nan, np.nan
    df = read_csv_flexible(str(p))
    if "topic" not in df.columns:
        return np.nan, np.nan
    topics = df["topic"].dropna().astype(int).to_numpy()
    if len(topics) == 0:
        return np.nan, np.nan
    outlier_rate = float(np.mean(topics == -1))
    valid = topics[topics != -1]
    if len(valid) == 0:
        return 0.0, outlier_rate
    vals, cnt = np.unique(valid, return_counts=True)
    probs = cnt / cnt.sum()
    H = float(-(probs * np.log(probs + 1e-12)).sum())
    H_norm = H / math.log(len(vals) + 1e-12) if len(vals) > 1 else 0.0
    return H_norm, outlier_rate

# ------------------ weighting: Entropy / AHP ------------------
def minmax_norm(x, benefit=True):
    x = np.array(x, dtype=float)
    mn, mx = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx == mn:
        return np.ones_like(x) * 0.5  # 无差异 -> 中性
    y = (x - mn) / (mx - mn)
    return y if benefit else (1 - y)

def entropy_weights(M):
    """
    M: n_alternatives x m_indicators, 已经归一化到[0,1]且均为效益型
    """
    X = np.array(M, dtype=float)
    n, m = X.shape
    # 防止全0
    X = np.clip(X, 1e-12, None)
    P = X / X.sum(axis=0, keepdims=True)
    k = 1.0 / np.log(n)
    E = -k * np.sum(P * np.log(P), axis=0)   # 熵
    d = 1 - E
    if np.allclose(d.sum(), 0):
        w = np.ones(m) / m
    else:
        w = d / d.sum()
    return w

def ahp_weights_criteria():
    """
    4个准则：Satisfaction, Risk, Structure, Info
    默认矩阵(可改)：满意度 > 风险 > 结构 > 信息量
    """
    A = np.array([
        [1,   3,   4,   5],
        [1/3, 1,   2,   3],
        [1/4, 1/2, 1,   2],
        [1/5, 1/3, 1/2, 1],
    ], dtype=float)
    eigvals, eigvecs = np.linalg.eig(A)
    idx = np.argmax(eigvals.real)
    w = eigvecs[:, idx].real
    w = w / w.sum()
    # 一致性检验
    lam_max = eigvals[idx].real
    n = A.shape[0]
    CI = (lam_max - n) / (n - 1)
    RI_table = {1:0,2:0,3:0.58,4:0.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45,10:1.49}
    RI = RI_table.get(n, 1.49)
    CR = CI / RI if RI > 0 else 0
    return w, float(CR)

# ------------------ TOPSIS & GRA ------------------
def topsis(M, w):
    """
    M: n x m (效益型，已归一化[0,1])
    """
    X = np.array(M, dtype=float)
    # 向量归一化
    denom = np.sqrt((X**2).sum(axis=0, keepdims=True)) + 1e-12
    R = X / denom
    V = R * w
    ideal_best = V.max(axis=0)
    ideal_worst = V.min(axis=0)
    d_pos = np.sqrt(((V - ideal_best)**2).sum(axis=1))
    d_neg = np.sqrt(((V - ideal_worst)**2).sum(axis=1))
    c = d_neg / (d_pos + d_neg + 1e-12)
    return c

def gra(M, w, rho=0.5):
    """
    灰色关联度：参考序列=1向量
    M: n x m (效益型，已归一化[0,1])
    """
    X = np.array(M, dtype=float)
    ref = np.ones(X.shape[1])
    diff = np.abs(X - ref)
    dmin, dmax = diff.min(), diff.max()
    gamma = (dmin + rho*dmax) / (diff + rho*dmax + 1e-12)
    grade = gamma @ w
    return grade

# ------------------ main pipeline ------------------
def compute_platform_metrics(name, csv_path, assign_path, sentiment_clf, sentiment_max=300):
    df = read_csv_flexible(csv_path)
    text_col = pick_col(df, TEXT_CANDS, "text")
    rating_col = pick_col(df, RATING_CANDS, "rating")

    texts = df[text_col].fillna("").astype(str).map(clean_text).tolist()
    ratings = pd.to_numeric(df[rating_col], errors="coerce").to_numpy()

    # 自检
    n = len(df)
    empty_text = int(pd.Series(texts).str.strip().eq("").sum())
    rating_ok = int(np.isfinite(ratings).sum())
    print(f"\n[INPUT CHECK] {name}")
    print(f"csv={csv_path}")
    print(f"rows={n} text_col={text_col} empty_text={empty_text} rating_col={rating_col} rating_nonnull={rating_ok}")

    # 只对前 sentiment_max 条做情感（默认300）；你也可调大
    texts_for_sent = [t for t in texts if len(t) >= 10][:sentiment_max]
    s_mean, pos_rate, neg_rate = sentiment_scores(texts_for_sent, sentiment_clf, batch_size=16)

    comp = complaint_rate(texts)
    H, outlier = topic_stats(assign_path)

    metrics = {
        "platform": name,
        "n_reviews": n,
        "rating_mean": float(np.nanmean(ratings)) if rating_ok else np.nan,
        "rating_std": float(np.nanstd(ratings)) if rating_ok else np.nan,
        "sentiment_mean": float(s_mean),
        "pos_rate": float(pos_rate),
        "neg_rate": float(neg_rate),
        "complaint_rate": float(comp),
        "avg_len": float(np.mean([len(t) for t in texts if t.strip()])) if (n - empty_text) else np.nan,
        "topic_diversity": float(H),
        "outlier_rate": float(outlier),
    }
    print("[METRICS]", {k: round(v,4) if isinstance(v,float) else v for k,v in metrics.items()})
    return metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jd_csv", default="processed_jd_comments.csv")
    ap.add_argument("--amz_csv", default="processed_amazon_comments.csv")
    ap.add_argument("--jd_assign", default=r"outputs_jd_bertopic\assignments.csv")
    ap.add_argument("--amz_assign", default=r"outputs_amz_bertopic\assignments.csv")
    ap.add_argument("--outdir", default="eval_outputs")
    ap.add_argument("--weight_method", choices=["entropy","ahp"], default="entropy")
    ap.add_argument("--sentiment_max", type=int, default=300)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # 情感模型自检
    print("[BOOT] loading multilingual sentiment model ...")
    clf = build_sentiment_pipeline()
    print("[BOOT] sentiment model loaded OK")

    jd = compute_platform_metrics("JD", args.jd_csv, args.jd_assign, clf, args.sentiment_max)
    amz = compute_platform_metrics("Amazon", args.amz_csv, args.amz_assign, clf, args.sentiment_max)

    metrics_df = pd.DataFrame([jd, amz])
    metrics_path = outdir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print("\n[SAVED]", metrics_path)

    # 指标方向（benefit=True 为效益型↑；False 为成本型↓）
    indicators = [
        ("rating_mean", True),
        ("sentiment_mean", True),
        ("pos_rate", True),
        ("neg_rate", False),
        ("complaint_rate", False),
        ("rating_std", False),
        ("avg_len", True),
        ("topic_diversity", True),
        ("outlier_rate", False),
    ]

    # 归一化（全部转成效益型）
    X = []
    cols = []
    for col, benefit in indicators:
        cols.append(col)
        X.append(minmax_norm(metrics_df[col].to_numpy(), benefit=benefit))
    X = np.vstack(X).T  # 2 x m

    # 权重
    if args.weight_method == "entropy":
        w = entropy_weights(X)
        note = "entropy"
        cr = np.nan
    else:
        # AHP：先给4个准则权重，再均分到指标（你以后想精细化可以再拆）
        w4, cr = ahp_weights_criteria()
        groups = {
            "Satisfaction": ["rating_mean","sentiment_mean","pos_rate","neg_rate"],
            "Risk": ["complaint_rate","rating_std","outlier_rate"],
            "Structure": ["topic_diversity"],
            "Info": ["avg_len"],
        }
        # 组权重映射
        g_order = ["Satisfaction","Risk","Structure","Info"]
        g_w = dict(zip(g_order, w4.tolist()))
        w = np.zeros(len(cols))
        for i,c in enumerate(cols):
            for g, lst in groups.items():
                if c in lst:
                    w[i] = g_w[g] / len(lst)
                    break
        w = w / w.sum()
        note = "ahp"
    weights_df = pd.DataFrame({"indicator": cols, "weight": w})
    weights_path = outdir / "weights.csv"
    weights_df.to_csv(weights_path, index=False, encoding="utf-8-sig")
    print("[SAVED]", weights_path, f"(method={note}, AHP_CR={cr})")
    print("[CHECK] weight_sum =", float(w.sum()))

    # TOPSIS + 灰色关联（两种都给你，方便论文对照）
    c_topsis = topsis(X, w)
    s_gra = gra(X, w)

    rank_df = pd.DataFrame({
        "platform": metrics_df["platform"],
        "topsis_closeness": c_topsis,
        "gra_grade": s_gra
    }).sort_values("topsis_closeness", ascending=False)

    rank_path = outdir / "ranking.csv"
    rank_df.to_csv(rank_path, index=False, encoding="utf-8-sig")
    print("[SAVED]", rank_path)
    print("\n[RESULT]")
    print(rank_df.to_string(index=False))

    # ------------------ plots ------------------
    # 1) weights bar
    plt.figure()
    plt.bar(weights_df["indicator"], weights_df["weight"])
    plt.xticks(rotation=45, ha="right")
    plt.title(f"Indicator Weights ({note})")
    plt.tight_layout()
    p1 = outdir / "weights_bar.png"
    plt.savefig(p1, dpi=200)
    plt.close()

    # 2) radar: normalized indicators
    def radar_plot(Xn, labels, names, outpath):
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
        angles = np.concatenate([angles, angles[:1]])
        plt.figure()
        ax = plt.subplot(111, polar=True)
        for i, nm in enumerate(names):
            vals = np.concatenate([Xn[i], Xn[i:i+1,0]])
            ax.plot(angles, vals, label=nm)
            ax.fill(angles, vals, alpha=0.08)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticklabels([])
        ax.set_title("Normalized Indicators (benefit-oriented)")
        ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()

    p2 = outdir / "radar_normalized.png"
    radar_plot(X, cols, metrics_df["platform"].tolist(), p2)

    # 3) TOPSIS score bar
    plt.figure()
    plt.bar(rank_df["platform"], rank_df["topsis_closeness"])
    plt.title("TOPSIS Closeness (Higher is Better)")
    plt.tight_layout()
    p3 = outdir / "topsis_scores.png"
    plt.savefig(p3, dpi=200)
    plt.close()

    # 4) GRA score bar
    plt.figure()
    plt.bar(rank_df["platform"], rank_df["gra_grade"])
    plt.title("Grey Relational Grade (Higher is Better)")
    plt.tight_layout()
    p4 = outdir / "gra_scores.png"
    plt.savefig(p4, dpi=200)
    plt.close()

    print("\n[PLOTS SAVED]")
    print(p1)
    print(p2)
    print(p3)
    print(p4)

if __name__ == "__main__":
    main()
