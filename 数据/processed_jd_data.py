import pandas as pd
import re
import html
import jieba

# ========= 配置区 =========
IN_CSV = "jd_data——test.csv"
OUT_CSV = "processed_jd_comments.csv"

# 是否把中文翻译成英文（先关掉，等你后面真需要“中英可比”再开）
DO_TRANSLATE_ZH2EN = False

# 翻译限速（避免触发风控）
TRANSLATE_SLEEP_SEC = 0.8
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
    s = html.unescape(s)                  # &ldquo; &mdash; 等实体解码
    s = re.sub(r"<[^>]+>", " ", s)        # 去HTML标签
    s = s.replace("•", " ").replace("·", " ").replace("—", " ").replace("–", " ")
    # 保留：中文/英文/数字/下划线/空格；其余变空格
    s = re.sub(r"[^\w\s\u4e00-\u9fff]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# 一个“够用”的中文停用词（你后续可以换成文件版停用词）
ZH_STOP = {
    "的","了","和","是","在","我","也","不","有","你","他","她","它","我们","他们",
    "这个","那个","这","那","就","都","很","太","还","又","而且","但是","因为","所以",
    "一个","一些","没有","不是","可以","不会","非常","觉得","感觉","比较","真的",
    "呢","啊","呀","吧","嘛","吗"
}


def zh_tokenize(text: str) -> list[str]:
    """中文分词"""
    return [w.strip() for w in jieba.cut(text) if w.strip()]


def zh_remove_stop(tokens: list[str]) -> list[str]:
    """去停用词 + 去掉太短的碎片"""
    return [t for t in tokens if t not in ZH_STOP and len(t) > 1]


def translate_zh2en_texts(texts: list[str]) -> list[str]:
    """
    可选：中文->英文翻译（在线服务）
    依赖：pip install deep-translator
    """
    import time
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source="zh-CN", target="en")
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
    print("\n========== SELF CHECK (JD) ==========")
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
        raise ValueError("jd_data.csv 里找不到列：评论（请确认你的表头）")

    # 清洗
    df["text_clean"] = df["评论"].map(clean_text)

    # 分词 + 停用词过滤
    tokens = []
    tokens_nostop = []
    token_count = []

    for s in df["text_clean"].tolist():
        tks = zh_tokenize(s)
        tks2 = zh_remove_stop(tks)
        tokens.append(" ".join(tks))
        tokens_nostop.append(" ".join(tks2))
        token_count.append(len(tks2))

    df["tokens"] = tokens
    df["tokens_nostop"] = tokens_nostop
    df["token_count"] = token_count

    # 可选翻译（中文->英文）
    if DO_TRANSLATE_ZH2EN:
        zh_texts = df["text_clean"].tolist()
        df["text_en"] = translate_zh2en_texts(zh_texts)
        df["text_for_analysis"] = df["text_en"]
    else:
        df["text_for_analysis"] = df["text_clean"]

    # 输出
    df.to_csv(OUT_CSV, encoding="utf-8-sig", index=False)
    print("Done. 输出：", OUT_CSV)

    # 自检
    self_check(read_csv_flexible(IN_CSV), df)


if __name__ == "__main__":
    main()
