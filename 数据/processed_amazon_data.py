import pandas as pd
import re
import html
import jieba
import string

# ========= 配置区 =========
IN_CSV = "amazon_reviews.csv"  # 亚马逊数据文件
OUT_CSV = "processed_amazon_comments.csv"  # 输出处理后的文件
DO_TRANSLATE_EN2ZH = False  # 如果想翻译英文->中文，设置为True

TRANSLATE_SLEEP_SEC = 0.8  # 翻译时的限速，防止频繁请求导致被封

# =========================


def read_csv_flexible(path: str) -> pd.DataFrame:
    """适配常见中文CSV编码"""
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)


def clean_text(text: str) -> str:
    """文本清洗：HTML实体/标签、异常符号、空白归一"""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    s = str(text)
    s = html.unescape(s)                  # 解码 HTML 实体（如 &ldquo;）
    s = re.sub(r"<[^>]+>", " ", s)        # 去除HTML标签
    s = s.replace("•", " ").replace("·", " ").replace("—", " ").replace("–", " ")
    s = re.sub(r"[^\w\s\u4e00-\u9fff]+", " ", s)  # 保留：字母/数字/中文/基本标点
    s = re.sub(r"\s+", " ", s).strip()      # 合并空格
    return s


# 停用词（英文）
EN_STOP = {
    "a","an","the","and","or","but","if","while","of","to","in","on","for","with","as",
    "at","by","from","up","down","out","over","under","again","further","then","once",
    "here","there","when","where","why","how","all","any","both","each","few","more",
    "most","other","some","such","no","nor","not","only","own","same","so","than","too",
    "very","can","will","just","dont","doesnt","didnt","is","are","was","were","be",
    "been","being","have","has","had","do","does","did","this","that","these","those",
    "it","its","i","me","my","we","our","you","your","he","him","his","she","her",
    "they","them","their","what","which","who","whom"
}


def en_tokenize(text: str) -> list[str]:
    """英文分词，移除标点符号"""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)  # 只保留字母/数字/空格
    text = re.sub(r"\s+", " ", text).strip()
    return [w for w in text.split() if w]


def en_remove_stop(tokens: list[str]) -> list[str]:
    """去除英文停用词"""
    return [t for t in tokens if t not in EN_STOP and len(t) > 1]


def translate_en2zh_texts(texts: list[str]) -> list[str]:
    """可选：英文->中文翻译（在线服务）"""
    import time
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source="en", target="zh-CN")
    out = []
    cache = {}

    for s in texts:
        key = s.strip()
        if not key:
            out.append("")
            continue
        if key in cache:
            out.append(cache[key])
            continue

        last = key
        for _ in range(3):  # 简单重试
            try:
                last = translator.translate(key)
                break
            except Exception:
                time.sleep(1.2)

        cache[key] = last
        out.append(last)
        time.sleep(TRANSLATE_SLEEP_SEC)

    return out


def self_check(df_in: pd.DataFrame, df_out: pd.DataFrame):
    """自检：行数、空值、示例"""
    print("\n========== SELF CHECK (Amazon) ==========")
    print("Input rows:", len(df_in))
    print("Output rows:", len(df_out))
    if len(df_in) != len(df_out):
        print("[WARN] 输出行数 != 输入行数（可能有空评论被过滤或读取异常）")

    # 核心列缺失检查
    for col in ["评论", "text_clean", "tokens_nostop"]:
        if col not in df_out.columns:
            print(f"[ERROR] 缺少输出列：{col}")

    empty_clean = int((df_out["text_clean"].fillna("") == "").sum())
    print("Empty text_clean:", empty_clean)

    avg_tokens = float(df_out["token_count"].mean()) if "token_count" in df_out.columns else -1
    print("Avg token_count:", avg_tokens)

    print("\nSample rows:")
    show_cols = ["昵称", "分数", "产品", "日期", "text_clean", "tokens_nostop"]
    show_cols = [c for c in show_cols if c in df_out.columns]
    print(df_out[show_cols].head(3).to_string(index=False))
    print("========== END SELF CHECK ==========\n")


def main():
    df = read_csv_flexible(IN_CSV)

    # 统一列名（去首尾空格）
    df.columns = [c.strip() for c in df.columns]

    # 基本列存在性检查
    if "评论" not in df.columns:
        raise ValueError("amazon_review.csv 里找不到列：评论（请确认你的表头）")

    # 清洗
    df["text_clean"] = df["评论"].map(clean_text)

    # 分词 + 停用词过滤
    tokens = []
    tokens_nostop = []
    token_count = []

    for s in df["text_clean"].tolist():
        tks = en_tokenize(s)
        tks2 = en_remove_stop(tks)
        tokens.append(" ".join(tks))
        tokens_nostop.append(" ".join(tks2))
        token_count.append(len(tks2))

    df["tokens"] = tokens
    df["tokens_nostop"] = tokens_nostop
    df["token_count"] = token_count

    # 可选翻译（英文->中文）
    if DO_TRANSLATE_EN2ZH:
        en_texts = df["text_clean"].tolist()
        df["text_zh"] = translate_en2zh_texts(en_texts)
        df["text_for_analysis"] = df["text_zh"]
    else:
        df["text_for_analysis"] = df["text_clean"]

    # 输出
    df.to_csv(OUT_CSV, encoding="utf-8-sig", index=False)
    print("Done. 输出：", OUT_CSV)

    # 自检
    self_check(read_csv_flexible(IN_CSV), df)


if __name__ == "__main__":
    main()
