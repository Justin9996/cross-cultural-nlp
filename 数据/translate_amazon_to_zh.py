import argparse, re, html, time
from pathlib import Path
import pandas as pd

def read_csv_flexible(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig","utf-8","gbk","gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)

def pick_text_col(df: pd.DataFrame) -> str:
    # 你 Amazon 清洗后的列名可能是 Processed_评论 或 text_clean 等
    for c in ["Processed_评论","text_for_analysis","text_clean","评论","review","body","text"]:
        if c in df.columns:
            return c
    raise ValueError(f"找不到文本列，可用列：{list(df.columns)}")

def clean_text(s: str) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2022"," ").replace("·"," ").replace("—"," ").replace("–"," ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="例如 processed_amazon_comments.csv")
    ap.add_argument("--out_csv", default="", help="输出文件名")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_rows", type=int, default=0, help="0=全部；用于测试可设 50/200")
    args = ap.parse_args()

    df = read_csv_flexible(args.in_csv)
    col = pick_text_col(df)
    df[col] = df[col].fillna("").astype(str).map(clean_text)

    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    out_csv = args.out_csv or (Path(args.in_csv).with_name("amazon_translated_zh.csv").as_posix())

    # ---- 自检：输入 ----
    empty = int(df[col].str.strip().eq("").sum())
    print(f"[CHECK] in_rows={len(df)} text_col={col} empty_text={empty}")

    # ---- 加载翻译模型（英->中）----
    # 这个模型比较经典、稳定，但 CPU 会慢一些
    from transformers import pipeline
    translator = pipeline(
        task="translation",
        model="Helsinki-NLP/opus-mt-en-zh",
        device=-1,  # CPU
    )
    print("[CHECK] model_loaded=Helsinki-NLP/opus-mt-en-zh")

    texts = df[col].tolist()
    out = []
    bs = args.batch_size

    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        # 过滤太短的/空的
        batch2 = [t if t.strip() else "" for t in batch]
        res = translator(batch2, max_length=256)
        out.extend([r["translation_text"] if isinstance(r, dict) else "" for r in res])
        if (i // bs) % 10 == 0:
            print(f"[PROGRESS] {min(i+bs, len(texts))}/{len(texts)}")

    df["评论_raw"] = df[col]
    df["评论_zh"] = out

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # ---- 自检：输出 ----
    zh_empty = int(df["评论_zh"].fillna("").astype(str).str.strip().eq("").sum())
    print(f"[DONE] saved={out_csv}")
    print(f"[CHECK] zh_empty={zh_empty}")
    print("[SAMPLE]")
    print(df[["评论_raw","评论_zh"]].head(3).to_string(index=False))

if __name__ == "__main__":
    main()
