# -*- coding: utf-8 -*-
"""
第六步：结果可视化与成果展示
==============================
1. 词云：JD vs Amazon 关键词对比
2. 热力图：主题-情感分布差异
3. 综合仪表盘：多维度对比
4. 构建可复用跨文化评论分析数据库（SQLite）
5. 生成本地化营销策略建议
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import sqlite3
import os
import json
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 0. 全局设置
# ============================================================
BASE_DIR = r'd:\项目制课程\数据'
OUTPUT_DIR = os.path.join(BASE_DIR, 'step6_outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 中文字体设置 — 显式路径确保 WordCloud 和 Matplotlib 都能正常显示中文
CN_FONT_PATH = r'C:\Windows\Fonts\msyh.ttc'
fm.fontManager.addfont(CN_FONT_PATH)
CN_FONT = fm.FontProperties(fname=CN_FONT_PATH).get_name()

plt.rcParams['font.sans-serif'] = [CN_FONT, 'SimHei', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("Set2")

print(f"[INFO] 使用字体: {CN_FONT}")
print(f"[INFO] 输出目录: {OUTPUT_DIR}")

# ============================================================
# 1. 加载数据
# ============================================================
def load_all_data():
    """加载所有相关数据"""
    data = {}
    
    # 预处理后的评论
    data['jd_processed'] = pd.read_csv(
        os.path.join(BASE_DIR, 'processed_jd_comments.csv'), encoding='utf-8'
    )
    data['amz_processed'] = pd.read_csv(
        os.path.join(BASE_DIR, 'processed_amazon_comments.csv'), encoding='utf-8'
    )
    
    # 主题分配
    data['jd_assign'] = pd.read_csv(
        os.path.join(BASE_DIR, 'outputs_jd_bertopic', 'assignments.csv')
    )
    data['amz_assign'] = pd.read_csv(
        os.path.join(BASE_DIR, 'outputs_amz_bertopic', 'assignments.csv')
    )
    
    # 主题信息
    data['jd_topics'] = pd.read_csv(
        os.path.join(BASE_DIR, 'outputs_jd_bertopic', 'topics.csv')
    )
    data['amz_topics'] = pd.read_csv(
        os.path.join(BASE_DIR, 'outputs_amz_bertopic', 'topics.csv')
    )
    
    # 评价指标
    data['metrics'] = pd.read_csv(
        os.path.join(BASE_DIR, 'eval_outputs_entropy', 'metrics.csv')
    )
    data['weights'] = pd.read_csv(
        os.path.join(BASE_DIR, 'eval_outputs_entropy', 'weights.csv')
    )
    data['ranking'] = pd.read_csv(
        os.path.join(BASE_DIR, 'eval_outputs_entropy', 'ranking.csv')
    )
    
    # Hofstede指标
    data['cultural_stats'] = pd.read_csv(
        os.path.join(BASE_DIR, 'hofstede_outputs', 'cultural_indicators_stats.csv')
    )
    data['hofstede_validation'] = pd.read_csv(
        os.path.join(BASE_DIR, 'hofstede_outputs', 'hofstede_validation_results.csv')
    )
    
    # 评分数据
    if '分数' in data['jd_processed'].columns:
        data['jd_ratings'] = pd.to_numeric(data['jd_processed']['分数'], errors='coerce').dropna()
    if '分数' in data['amz_processed'].columns:
        data['amz_ratings'] = pd.to_numeric(data['amz_processed']['分数'], errors='coerce').dropna()
    
    print(f"[INFO] JD评论数: {len(data['jd_processed'])}, Amazon评论数: {len(data['amz_processed'])}")
    print(f"[INFO] JD主题数: {len(data['jd_topics'])}, Amazon主题数: {len(data['amz_topics'])}")
    
    return data

data = load_all_data()

# ============================================================
# 2. 词云可视化
# ============================================================
def generate_wordclouds(data):
    """生成JD和Amazon对比词云"""
    print("\n[2/5] 生成词云...")
    
    # JD 中文词云
    jd_text = ' '.join(data['jd_processed']['text_for_analysis'].dropna().astype(str))
    # 简单分词（已预处理好）
    jd_words = jd_text.split()
    
    # 停用词过滤
    zh_stopwords = {'的','了','是','我','在','有','和','就','不','人','都','一','一个',
                    '上','也','很','到','说','要','去','你','会','着','没有','看','好',
                    '自己','这','他','她','它','们','那','些','什么','怎么','如何','可以',
                    '这个','那个','还是','吗','啊','吧','呢','哦','嗯','非常','比较','特别',
                    '真的','感觉','觉得','个人','使用','拿到','已经'}
    
    jd_words_filtered = [w for w in jd_words if w not in zh_stopwords and len(w) > 1]
    jd_word_freq = Counter(jd_words_filtered)
    
    # 生成JD词云
    wc_jd = WordCloud(
        font_path=CN_FONT_PATH,
        width=800, height=400,
        background_color='white',
        max_words=80,
        colormap='Reds',
        max_font_size=120,
        random_state=42
    )
    wc_jd.generate_from_frequencies(jd_word_freq)
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    axes[0].imshow(wc_jd, interpolation='bilinear')
    axes[0].set_title('JD 评论词云 (中文)', fontsize=16, fontweight='bold', pad=15)
    axes[0].axis('off')
    
    # Amazon 英文词云
    amz_text = ' '.join(data['amz_processed']['text_for_analysis'].dropna().astype(str))
    amz_words = amz_text.split()
    
    en_stopwords = {'the','a','an','is','was','are','were','be','been','being','have',
                    'has','had','do','does','did','will','would','could','should','may',
                    'might','can','shall','i','me','my','we','our','you','your','he','she',
                    'it','they','them','this','that','these','those','and','but','or','not',
                    'no','yes','so','very','just','only','also','too','all','some','any',
                    'for','with','to','of','in','on','at','by','from','up','about','as',
                    'phone','iphone','16','apple','get','got','one','like','really','its'}
    
    amz_words_filtered = [w for w in amz_words if w.lower() not in en_stopwords and len(w) > 2]
    amz_word_freq = Counter(amz_words_filtered)
    
    wc_amz = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=80,
        colormap='Blues',
        max_font_size=120,
        random_state=42
    )
    wc_amz.generate_from_frequencies(amz_word_freq)
    
    axes[1].imshow(wc_amz, interpolation='bilinear')
    axes[1].set_title('Amazon 评论词云 (英文)', fontsize=16, fontweight='bold', pad=15)
    axes[1].axis('off')
    
    plt.suptitle('京东 vs Amazon — iPhone 16 评论词云对比', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'wordcloud_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ wordcloud_comparison.png")
    
    # Top 20 关键词对比条形图
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # JD top 20
    jd_top20 = jd_word_freq.most_common(20)
    jd_words_top, jd_counts = zip(*jd_top20)
    colors_jd = plt.cm.Reds(np.linspace(0.4, 0.9, len(jd_words_top)))
    axes[0].barh(range(len(jd_words_top)), jd_counts, color=colors_jd, edgecolor='white')
    axes[0].set_yticks(range(len(jd_words_top)))
    axes[0].set_yticklabels(jd_words_top)
    axes[0].invert_yaxis()
    axes[0].set_title('JD Top 20 关键词', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('词频')
    
    # Amazon top 20
    amz_top20 = amz_word_freq.most_common(20)
    amz_words_top, amz_counts = zip(*amz_top20)
    colors_amz = plt.cm.Blues(np.linspace(0.4, 0.9, len(amz_words_top)))
    axes[1].barh(range(len(amz_words_top)), amz_counts, color=colors_amz, edgecolor='white')
    axes[1].set_yticks(range(len(amz_words_top)))
    axes[1].set_yticklabels(amz_words_top)
    axes[1].invert_yaxis()
    axes[1].set_title('Amazon Top 20 关键词', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('词频')
    
    plt.suptitle('高频关键词对比 (Top 20)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'keyword_top20_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ keyword_top20_comparison.png")
    
    return jd_word_freq, amz_word_freq

jd_wf, amz_wf = generate_wordclouds(data)

# ============================================================
# 3. 热力图：主题-情感分布 & 多维度对比
# ============================================================
def generate_heatmaps(data):
    """生成主题分布热力图和多维度对比"""
    print("\n[3/5] 生成热力图与分布图...")
    
    # --- 3a. 主题分布对比 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # JD主题分布饼图
    jd_topic_counts = data['jd_assign']['topic'].value_counts().sort_index()
    jd_topic_labels = []
    for t in jd_topic_counts.index:
        if t == -1:
            jd_topic_labels.append('离群点\n(outliers)')
        else:
            name = data['jd_topics'][data['jd_topics']['Topic']==t]['Name'].values
            short_name = name[0].split('_')[1][:10] if len(name) > 0 else f'Topic {t}'
            jd_topic_labels.append(short_name)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(jd_topic_counts)))
    wedges, texts, autotexts = axes[0].pie(
        jd_topic_counts.values, labels=jd_topic_labels, 
        autopct='%1.1f%%', colors=colors, startangle=90
    )
    axes[0].set_title('JD 主题分布', fontsize=14, fontweight='bold')
    
    # Amazon主题分布饼图
    amz_topic_counts = data['amz_assign']['topic'].value_counts().sort_index()
    amz_topic_labels = []
    for t in amz_topic_counts.index:
        if t == -1:
            amz_topic_labels.append('Outliers')
        else:
            name = data['amz_topics'][data['amz_topics']['Topic']==t]['Name'].values
            short_name = name[0].split('_')[1][:12] if len(name) > 0 else f'Topic {t}'
            amz_topic_labels.append(short_name)
    
    colors2 = plt.cm.Pastel1(np.linspace(0, 1, len(amz_topic_counts)))
    axes[1].pie(
        amz_topic_counts.values, labels=amz_topic_labels,
        autopct='%1.1f%%', colors=colors2, startangle=90
    )
    axes[1].set_title('Amazon 主题分布', fontsize=14, fontweight='bold')
    
    # 主题规模对比条形图
    jd_normal = jd_topic_counts[jd_topic_counts.index != -1]
    amz_normal = amz_topic_counts[amz_topic_counts.index != -1]
    
    topics_compare = pd.DataFrame({
        'JD': jd_normal,
        'Amazon': amz_normal
    }).fillna(0)
    
    topics_compare.plot(kind='bar', ax=axes[2], color=['#E74C3C', '#3498DB'], edgecolor='white')
    axes[2].set_title('主题规模对比', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('主题编号')
    axes[2].set_ylabel('评论数')
    axes[2].legend(loc='upper right')
    axes[2].tick_params(axis='x', rotation=0)
    
    plt.suptitle('京东 vs Amazon — 主题分布对比', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'topic_distribution_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ topic_distribution_comparison.png")
    
    # --- 3b. 多维度指标热力图 ---
    metrics_df = data['metrics'].set_index('platform')
    # 选择关键对比指标
    heatmap_cols = ['rating_mean', 'rating_std', 'pos_rate', 'neg_rate', 
                    'complaint_rate', 'avg_len', 'topic_diversity', 'outlier_rate']
    heatmap_cols = [c for c in heatmap_cols if c in metrics_df.columns]
    
    # 标准化用于热力图
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    heatmap_data = metrics_df[heatmap_cols].copy()
    heatmap_scaled = pd.DataFrame(
        scaler.fit_transform(heatmap_data),
        index=heatmap_data.index,
        columns=heatmap_data.columns
    )
    
    # 中文标签映射
    label_map = {
        'rating_mean': '平均评分', 'rating_std': '评分标准差',
        'pos_rate': '正向率', 'neg_rate': '负向率',
        'complaint_rate': '投诉率', 'avg_len': '平均长度',
        'topic_diversity': '主题多样性', 'outlier_rate': '离群率'
    }
    heatmap_scaled.columns = [label_map.get(c, c) for c in heatmap_scaled.columns]
    
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(
        heatmap_scaled, annot=heatmap_data.round(3).values,
        fmt='', cmap='RdYlBu_r', center=0,
        linewidths=2, linecolor='white',
        cbar_kws={'label': '标准化得分 (Z-score)'},
        ax=ax, annot_kws={'fontsize': 9}
    )
    ax.set_title('京东 vs Amazon — 多维度指标热力图', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel('')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ metrics_heatmap.png")
    
    # --- 3c. 评分分布对比 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    if 'jd_ratings' in data:
        jd_rating_dist = data['jd_ratings'].value_counts().sort_index()
        axes[0].bar(jd_rating_dist.index.astype(str), jd_rating_dist.values, 
                    color='#E74C3C', edgecolor='white', alpha=0.85)
        axes[0].set_title(f'JD 评分分布 (μ={data["jd_ratings"].mean():.2f}, σ={data["jd_ratings"].std():.2f})', 
                         fontsize=13, fontweight='bold')
        axes[0].set_xlabel('评分')
        axes[0].set_ylabel('评论数')
    
    if 'amz_ratings' in data:
        amz_rating_dist = data['amz_ratings'].value_counts().sort_index()
        axes[1].bar(amz_rating_dist.index.astype(str), amz_rating_dist.values,
                    color='#3498DB', edgecolor='white', alpha=0.85)
        axes[1].set_title(f'Amazon 评分分布 (μ={data["amz_ratings"].mean():.2f}, σ={data["amz_ratings"].std():.2f})',
                         fontsize=13, fontweight='bold')
        axes[1].set_xlabel('评分')
        axes[1].set_ylabel('评论数')
    
    plt.suptitle('评分分布对比', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_distribution_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ rating_distribution_comparison.png")
    
    # --- 3d. Hofstede 文化指标差异热力图 ---
    cultural_df = data['cultural_stats'].set_index('indicator')
    plot_cols = ['cohens_d', 'p_value']
    cultural_plot = cultural_df[plot_cols].copy()
    
    # 中文指标名
    indicator_cn = {
        'pronoun_1st_rate': '第一人称率', 'certainty_rate': '确定性表达率',
        'achievement_rate': '成就词汇率', 'care_rate': '关怀词汇率',
        'future_rate': '未来导向率', 'emotion_density': '情感密度',
        'authority_rate': '权威提及率', 'social_ref_rate': '社会指代率'
    }
    cultural_plot.index = [indicator_cn.get(i, i) for i in cultural_plot.index]
    cultural_plot['-log10(p)'] = -np.log10(cultural_plot['p_value'].clip(lower=1e-10))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Cohen's d 条形图
    colors_d = ['#E74C3C' if v < 0 else '#3498DB' for v in cultural_plot['cohens_d']]
    axes[0].barh(cultural_plot.index, cultural_plot['cohens_d'], color=colors_d, edgecolor='white')
    axes[0].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    axes[0].set_title("Cohen's d 效应量\n(负值=Amazon更高, 正值=JD更高)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Cohen's d")
    
    # -log10(p) 显著性条形图
    bars = axes[1].barh(cultural_plot.index, cultural_plot['-log10(p)'], 
                        color='#9B59B6', edgecolor='white')
    axes[1].axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=1.2, label='p=0.05')
    axes[1].axvline(x=-np.log10(0.01), color='darkred', linestyle='--', linewidth=1.2, label='p=0.01')
    axes[1].axvline(x=-np.log10(0.001), color='maroon', linestyle='--', linewidth=1.2, label='p=0.001')
    axes[1].set_title('统计显著性 (-log10 p-value)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('-log10(p)')
    axes[1].legend(fontsize=8)
    
    plt.suptitle('Hofstede 文化指标差异对比', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cultural_indicators_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ cultural_indicators_comparison.png")

generate_heatmaps(data)

# ============================================================
# 4. 综合仪表盘
# ============================================================
def generate_dashboard(data):
    """生成综合对比仪表盘"""
    print("\n[4/5] 生成综合仪表盘...")
    
    fig = plt.figure(figsize=(20, 14))
    
    # ---- Row 1: 标题 ----
    fig.suptitle('跨平台 iPhone 16 评论分析综合仪表盘\n京东 vs Amazon | '
                 f'分析日期: {datetime.now().strftime("%Y-%m-%d")}',
                 fontsize=20, fontweight='bold', y=0.98)
    
    # ---- Row 1: 关键指标卡片 ----
    metrics = data['metrics']
    jd_row = metrics[metrics['platform'].str.lower() == 'jd'].iloc[0]
    amz_row = metrics[metrics['platform'].str.lower() == 'amazon'].iloc[0]
    
    cards = [
        ('评论数', f"{jd_row['n_reviews']:.0f}", f"{amz_row['n_reviews']:.0f}", '#E74C3C', '#3498DB'),
        ('平均评分', f"{jd_row['rating_mean']:.2f}", f"{amz_row['rating_mean']:.2f}", '#E74C3C', '#3498DB'),
        ('正向率', f"{jd_row['pos_rate']:.1%}", f"{amz_row['pos_rate']:.1%}", '#E74C3C', '#3498DB'),
        ('投诉率', f"{jd_row['complaint_rate']:.1%}", f"{amz_row['complaint_rate']:.1%}", '#E74C3C', '#3498DB'),
        ('平均长度', f"{jd_row['avg_len']:.0f}字", f"{amz_row['avg_len']:.0f}字", '#E74C3C', '#3498DB'),
        ('主题多样性', f"{jd_row['topic_diversity']:.3f}", f"{amz_row['topic_diversity']:.3f}", '#E74C3C', '#3498DB'),
    ]
    
    for i, (name, jd_val, amz_val, c1, c2) in enumerate(cards):
        ax = plt.subplot(3, 6, i+1)
        ax.axis('off')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        
        # JD 卡片
        ax.add_patch(plt.Rectangle((0.2, 3.5), 4.6, 6, fill=True, facecolor=c1, alpha=0.15, ec=c1, lw=2))
        ax.text(2.5, 8.5, 'JD', ha='center', va='center', fontsize=9, fontweight='bold', color=c1)
        ax.text(2.5, 6.5, jd_val, ha='center', va='center', fontsize=13, fontweight='bold', color=c1)
        
        # Amazon 卡片
        ax.add_patch(plt.Rectangle((5.2, 3.5), 4.6, 6, fill=True, facecolor=c2, alpha=0.15, ec=c2, lw=2))
        ax.text(7.5, 8.5, 'Amazon', ha='center', va='center', fontsize=9, fontweight='bold', color=c2)
        ax.text(7.5, 6.5, amz_val, ha='center', va='center', fontsize=13, fontweight='bold', color=c2)
        
        ax.text(5, 1.5, name, ha='center', va='center', fontsize=10, fontweight='bold', color='#2C3E50')
    
    # ---- Row 2: 主题分布 + 评分分布 ----
    # 主题分布
    ax1 = plt.subplot(3, 3, 4)
    jd_topics = data['jd_assign']['topic'].value_counts().sort_index()
    amz_topics = data['amz_assign']['topic'].value_counts().sort_index()
    
    all_topics = sorted(set(list(jd_topics.index) + list(amz_topics.index)))
    x = np.arange(len(all_topics))
    width = 0.35
    
    jd_vals = [jd_topics.get(t, 0) for t in all_topics]
    amz_vals = [amz_topics.get(t, 0) for t in all_topics]
    
    ax1.bar(x - width/2, jd_vals, width, label='JD', color='#E74C3C', alpha=0.85, edgecolor='white')
    ax1.bar(x + width/2, amz_vals, width, label='Amazon', color='#3498DB', alpha=0.85, edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Topic {t}' for t in all_topics])
    ax1.set_ylabel('评论数')
    ax1.set_title('主题规模对比', fontsize=13, fontweight='bold')
    ax1.legend()
    
    # 评分分布
    ax2 = plt.subplot(3, 3, 5)
    if 'jd_ratings' in data and 'amz_ratings' in data:
        ax2.hist(data['jd_ratings'], bins=10, alpha=0.6, color='#E74C3C', label='JD', density=True, edgecolor='white')
        ax2.hist(data['amz_ratings'], bins=10, alpha=0.6, color='#3498DB', label='Amazon', density=True, edgecolor='white')
        ax2.axvline(data['jd_ratings'].mean(), color='#E74C3C', linestyle='--', linewidth=2)
        ax2.axvline(data['amz_ratings'].mean(), color='#3498DB', linestyle='--', linewidth=2)
        ax2.set_xlabel('评分')
        ax2.set_ylabel('密度')
        ax2.set_title('评分分布对比', fontsize=13, fontweight='bold')
        ax2.legend()
    
    # 评论长度分布
    ax3 = plt.subplot(3, 3, 6)
    if 'token_count' in data['jd_processed'].columns:
        jd_len = data['jd_processed']['token_count'].dropna()
        amz_len = data['amz_processed']['token_count'].dropna()
        # 截断极端值
        jd_len_clipped = jd_len[jd_len < jd_len.quantile(0.95)]
        amz_len_clipped = amz_len[amz_len < amz_len.quantile(0.95)]
        
        ax3.hist(jd_len_clipped, bins=20, alpha=0.6, color='#E74C3C', label=f'JD (μ={jd_len.mean():.0f})', density=True, edgecolor='white')
        ax3.hist(amz_len_clipped, bins=20, alpha=0.6, color='#3498DB', label=f'Amazon (μ={amz_len.mean():.0f})', density=True, edgecolor='white')
        ax3.set_xlabel('词数')
        ax3.set_ylabel('密度')
        ax3.set_title('评论长度分布', fontsize=13, fontweight='bold')
        ax3.legend()
    
    # ---- Row 3: Hofstede验证 + 综合排名 ----
    # Hofstede验证对齐图
    ax4 = plt.subplot(3, 3, 7)
    validation = data['hofstede_validation']
    aligned_count = validation['aligned'].sum()
    total = len(validation)
    
    colors_pie = ['#27AE60', '#E74C3C']
    ax4.pie([aligned_count, total-aligned_count], 
            labels=[f'一致 ({aligned_count})', f'不一致 ({total-aligned_count})'],
            autopct='%1.1f%%', colors=colors_pie, startangle=90,
            explode=(0.05, 0))
    ax4.set_title(f'Hofstede 理论验证\n({aligned_count}/{total} 与理论一致)', fontsize=12, fontweight='bold')
    
    # 综合排名
    ax5 = plt.subplot(3, 3, 8)
    ranking = data['ranking']
    if 'topsis_closeness' in ranking.columns:
        x_pos = [0, 1]
        labels = ranking['platform'].values
        values = ranking['topsis_closeness'].values
        colors_bar = ['#E74C3C' if 'jd' in str(l).lower() else '#3498DB' for l in labels]
        ax5.bar(x_pos, values, color=colors_bar, edgecolor='white', width=0.5)
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(labels)
        ax5.set_ylabel('TOPSIS 得分')
        ax5.set_title('综合评价排名 (TOPSIS)', fontsize=12, fontweight='bold')
        for i, v in enumerate(values):
            ax5.text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 关键发现文本
    ax6 = plt.subplot(3, 3, 9)
    ax6.axis('off')
    
    findings_text = (
        "🔑 关键发现\n\n"
        "1. Amazon评论长度是JD的8.7倍\n"
        "   反映个人主义(IDV)文化差异\n\n"
        "2. JD评分集中5星, Amazon更分散\n"
        "   反映权力距离(PDI)差异\n\n"
        "3. 75% Hofstede指标与理论一致\n"
        "   IDV是最强解释变量\n\n"
        "4. JD关注产品体验, Amazon偏交易体验\n"
        "   平台商业模式影响关注维度"
    )
    ax6.text(0.05, 0.95, findings_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F8F9FA', alpha=0.9, edgecolor='#BDC3C7'))
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, 'comprehensive_dashboard.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ comprehensive_dashboard.png")

generate_dashboard(data)

# ============================================================
# 5. 构建可复用跨文化评论分析数据库 (SQLite)
# ============================================================
def build_database(data):
    """构建SQLite数据库"""
    print("\n[5/5] 构建跨文化评论分析数据库...")
    
    db_path = os.path.join(OUTPUT_DIR, 'cross_cultural_review_analysis.db')
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # --- 创建表结构 ---
    
    # 1. 平台元数据表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS platform_metadata (
        platform_id TEXT PRIMARY KEY,
        platform_name TEXT,
        language TEXT,
        country TEXT,
        pdi REAL, idv REAL, mas REAL, uai REAL, lto REAL, ivr REAL,
        description TEXT
    )
    ''')
    
    # 2. 评论表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS reviews (
        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
        platform_id TEXT,
        original_text TEXT,
        cleaned_text TEXT,
        tokens TEXT,
        token_count INTEGER,
        rating REAL,
        review_date TEXT,
        FOREIGN KEY (platform_id) REFERENCES platform_metadata(platform_id)
    )
    ''')
    
    # 3. 主题表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS topics (
        topic_id INTEGER,
        platform_id TEXT,
        topic_name TEXT,
        keywords TEXT,
        representative_docs TEXT,
        doc_count INTEGER,
        PRIMARY KEY (topic_id, platform_id),
        FOREIGN KEY (platform_id) REFERENCES platform_metadata(platform_id)
    )
    ''')
    
    # 4. 主题分配表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS topic_assignments (
        assignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id INTEGER,
        platform_id TEXT,
        topic_id INTEGER,
        topic_probability REAL,
        FOREIGN KEY (review_id) REFERENCES reviews(review_id)
    )
    ''')
    
    # 5. 文化指标统计表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS cultural_indicators (
        indicator_name TEXT,
        platform_id TEXT,
        mean_value REAL,
        std_value REAL,
        cohens_d REAL,
        p_value REAL,
        significance TEXT,
        PRIMARY KEY (indicator_name, platform_id),
        FOREIGN KEY (platform_id) REFERENCES platform_metadata(platform_id)
    )
    ''')
    
    # 6. 评价指标表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS evaluation_metrics (
        platform_id TEXT PRIMARY KEY,
        n_reviews INTEGER,
        rating_mean REAL,
        rating_std REAL,
        sentiment_mean REAL,
        pos_rate REAL,
        neg_rate REAL,
        complaint_rate REAL,
        avg_length REAL,
        topic_diversity REAL,
        outlier_rate REAL,
        topsis_score REAL,
        gra_score REAL,
        FOREIGN KEY (platform_id) REFERENCES platform_metadata(platform_id)
    )
    ''')
    
    # 7. Hofstede验证表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS hofstede_validation (
        dimension TEXT,
        indicator TEXT,
        hofstede_diff REAL,
        empirical_diff REAL,
        expected_direction TEXT,
        empirical_direction TEXT,
        aligned INTEGER,
        p_value REAL,
        cohens_d REAL,
        theory_explanation TEXT
    )
    ''')
    
    # 8. 营销策略建议表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS marketing_strategies (
        strategy_id INTEGER PRIMARY KEY AUTOINCREMENT,
        target_platform TEXT,
        dimension TEXT,
        finding TEXT,
        recommendation TEXT,
        expected_impact TEXT,
        priority TEXT
    )
    ''')
    
    print("  ✓ 8张数据表创建完成")
    
    # --- 插入数据 ---
    
    # 平台元数据
    cursor.execute('''
    INSERT OR REPLACE INTO platform_metadata VALUES 
    ('jd', '京东 (JD.com)', '中文', '中国', 80, 20, 66, 30, 87, 24, '中国电商平台，B2C模式'),
    ('amazon', 'Amazon.com', '英文', '美国', 40, 91, 62, 46, 26, 68, '美国电商平台，含二手/翻新市场')
    ''')
    
    # 评论数据
    insert_review_sql = "INSERT INTO reviews (platform_id, original_text, cleaned_text, tokens, token_count, rating, review_date) VALUES (?, ?, ?, ?, ?, ?, ?)"
    jd_processed = data['jd_processed']
    for _, row in jd_processed.iterrows():
        params = (
            'jd',
            str(row.get('评论', '')),
            str(row.get('text_clean', '')),
            str(row.get('tokens_nostop', '')),
            int(row.get('token_count', 0)) if pd.notna(row.get('token_count')) else 0,
            float(row['分数']) if pd.notna(row.get('分数')) else None,
            str(row.get('日期', ''))
        )
        cursor.execute(insert_review_sql, params)
    
    amz_processed = data['amz_processed']
    for _, row in amz_processed.iterrows():
        params = (
            'amazon',
            str(row.get('评论', '')),
            str(row.get('text_clean', '')),
            str(row.get('tokens_nostop', '')),
            int(row.get('token_count', 0)) if pd.notna(row.get('token_count')) else 0,
            float(row['分数']) if pd.notna(row.get('分数')) else None,
            str(row.get('日期', ''))
        )
        cursor.execute(insert_review_sql, params)
    
    print(f"  ✓ 评论数据: {len(jd_processed)}条JD + {len(amz_processed)}条Amazon")
    
    # 主题数据
    insert_topic_sql = "INSERT OR REPLACE INTO topics VALUES (?, ?, ?, ?, ?, ?)"
    for _, row in data['jd_topics'].iterrows():
        params = (
            int(row['Topic']), 'jd',
            str(row['Name']), str(row['Representation']),
            str(row['Representative_Docs'])[:500],
            int(row['Count'])
        )
        cursor.execute(insert_topic_sql, params)
    
    for _, row in data['amz_topics'].iterrows():
        params = (
            int(row['Topic']), 'amazon',
            str(row['Name']), str(row['Representation']),
            str(row['Representative_Docs'])[:500],
            int(row['Count'])
        )
        cursor.execute(insert_topic_sql, params)
    
    # 主题分配 - 使用行号作为 review_id
    insert_assign_sql = "INSERT INTO topic_assignments (review_id, platform_id, topic_id, topic_probability) VALUES (?, ?, ?, ?)"
    for i, (_, row) in enumerate(data['jd_assign'].iterrows()):
        params = (i + 1, 'jd', int(row['topic']), float(row.get('topic_prob', 0)))
        cursor.execute(insert_assign_sql, params)
    
    offset = len(data['jd_assign'])
    for i, (_, row) in enumerate(data['amz_assign'].iterrows()):
        params = (offset + i + 1, 'amazon', int(row['topic']), float(row.get('topic_prob', 0)))
        cursor.execute(insert_assign_sql, params)
    
    # 文化指标
    insert_cultural_sql = "INSERT OR REPLACE INTO cultural_indicators VALUES (?, ?, ?, ?, ?, ?, ?)"
    for _, row in data['cultural_stats'].iterrows():
        for plat, plat_id in [('jd_mean', 'jd'), ('amz_mean', 'amazon')]:
            params = (
                row['indicator'], plat_id,
                float(row[plat]), float(row[plat.replace('mean','std')]),
                float(row['cohens_d']), float(row['p_value']),
                str(row['significance'])
            )
            cursor.execute(insert_cultural_sql, params)
    
    # 评价指标
    insert_eval_sql = "INSERT OR REPLACE INTO evaluation_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    for _, row in data['metrics'].iterrows():
        plat_id = 'jd' if 'jd' in str(row['platform']).lower() else 'amazon'
        topsis = data['ranking'][data['ranking']['platform']==row['platform']]['topsis_closeness'].values
        gra = data['ranking'][data['ranking']['platform']==row['platform']]['gra_grade'].values
        
        params = (
            plat_id,
            int(row['n_reviews']), float(row['rating_mean']), float(row['rating_std']),
            float(row['sentiment_mean']), float(row['pos_rate']), float(row['neg_rate']),
            float(row['complaint_rate']), float(row['avg_len']),
            float(row['topic_diversity']), float(row['outlier_rate']),
            float(topsis[0]) if len(topsis) > 0 else None,
            float(gra[0]) if len(gra) > 0 else None
        )
        cursor.execute(insert_eval_sql, params)
    
    # Hofstede验证
    insert_hof_sql = "INSERT INTO hofstede_validation VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    for _, row in data['hofstede_validation'].iterrows():
        params = (
            row['dimension'], row['indicator'],
            float(row['hofstede_diff']), float(row['empirical_diff']),
            str(row['expected_dir']), str(row['empirical_dir']),
            int(row['aligned']), float(row['p_value']),
            float(row['cohens_d']), str(row['theory'])
        )
        cursor.execute(insert_hof_sql, params)
    
    # 营销策略建议
    strategies = [
        ('Amazon', 'IDV', '评论从个人视角出发，叙事化表达',
         '在Amazon产品页面增加个人化表达引导，如"Tell us your story"',
         '提升评论丰富度和用户参与度', '高'),
        ('JD', 'PDI', '评分集中在5星，缺少区分度',
         '引入多维评分体系（外观/性能/续航分项评分）',
         '增加评分区分度，帮助消费者决策', '高'),
        ('Amazon', 'UAI', '不确定性规避低，关注产品成色/使用痕迹',
         '加强翻新/二手商品的成色标准和透明度',
         '降低退货率，提升买家信任', '中'),
        ('JD', 'LTO', '长期导向，关注耐用性和系统更新',
         '在产品描述中强调长期使用价值、保修政策',
         '契合消费者长期价值导向', '中'),
        ('Amazon', 'IDV+IVR', '情感表达更丰富，正负情感分化大',
         '针对不同情感倾向用户提供差异化服务响应',
         '提升客户服务精准度', '中'),
        ('JD', 'IDV(低)', '评论模板化，缺乏细节和个人体验',
         '激励个性化评论，奖励高质量图文评价',
         '丰富评论信息量，辅助购买决策', '低'),
    ]
    cursor.executemany(
        "INSERT INTO marketing_strategies (target_platform, dimension, finding, recommendation, expected_impact, priority) VALUES (?, ?, ?, ?, ?, ?)",
        strategies
    )
    
    conn.commit()
    
    # 创建索引
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_reviews_platform ON reviews(platform_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_assignments_topic ON topic_assignments(topic_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_assignments_platform ON topic_assignments(platform_id)')
    
    # 验证数据库
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = cursor.fetchall()
    
    total_rows = 0
    for t in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {t[0]}")
        count = cursor.fetchone()[0]
        total_rows += count
        print(f"  表 {t[0]}: {count} 行")
    
    conn.close()
    print(f"  ✓ 数据库创建完成: {db_path}")
    print(f"  ✓ 总计 {total_rows} 行数据，8张表")
    
    return db_path

db_path = build_database(data)

# ============================================================
# 6. 生成本地化营销策略报告
# ============================================================
def generate_strategy_report(data):
    """生成营销策略Markdown报告"""
    print("\n生成营销策略报告...")
    
    report = f"""# 跨文化 iPhone 评论分析 — 本地化营销策略报告

> 基于京东（中国）vs Amazon（美国）iPhone 16 评论的主题与情感差异分析  
> 分析日期：{datetime.now().strftime('%Y-%m-%d')}  
> 理论框架：Hofstede 文化维度理论

---

## 一、核心发现摘要

| 维度 | JD (中国) | Amazon (美国) | 差异解释 |
|------|-----------|---------------|----------|
| 平均评分 | 4.96 | 4.80 | PDI：高权力距离→趋高评分 |
| 评分标准差 | 0.28 | 0.40 | IDV：集体主义→评分集中 |
| 评论长度 | 63 字 | 550 字 | IDV+IVR：个人主义+放纵→自由表达 |
| 主题关注 | 外观/性能/拍照 | 成色/购买/设置 | 平台模式+文化差异 |
| 第一人称率 | 0.3% | 6.6% | IDV：个人主义→自我表达 |
| 投诉率 | 90%+ | ~20% | PDI+平台评价机制差异 |

---

## 二、按文化维度的营销建议

### 2.1 权力距离 (PDI) — 评分行为差异

**发现**：中国消费者倾向"默认好评"（μ=4.96, σ=0.28），美国消费者评分更分散（μ=4.80, σ=0.40）。

**对 Amazon 的建议**：
- 引入"多维评分体系"——外观、性能、续航、性价比分项评分
- 在评价引导中强调"真实客观"而非"礼貌好评"
- 可借鉴中国平台的"标签评价"（如：拍照清晰、续航给力）

**对 JD 的建议**：
- 维持低 friction 评价体验（一键好评符合用户习惯）
- 增加"有用/无用"投票机制提升高质量差评可见度
- 在详情页对比展示"好评关键词云 vs 差评关键词云"

### 2.2 个人/集体主义 (IDV) — 表达风格差异

**发现**：Amazon 用户从个人经历出发叙事（第一人称22倍差异），JD 用户使用统一的评价模板。

**对 Amazon 的建议**：
- 产品页面增加"分享你的故事"板块（迎合叙事化表达偏好）
- UGC 内容策展：精选高质量个人故事用于产品宣传
- 社区化运营：鼓励用户互动和讨论

**对 JD 的建议**：
- 激励个性化表达：对包含"个人使用场景"的评论加权推荐
- 提供"评价引导模板"而非强制格式
- 针对 Z 世代用户推出视频/图文评价入口

### 2.3 不确定性规避 (UAI) — 风险感知差异

**发现**：Amazon 用户关注"成色/刮痕/是否正常运作"等风险指标，JD 用户更关注"性能/体验"。

**对 Amazon 的建议**：
- 翻新/二手产品强化"成色标准可视化"（如：成色等级图示）
- 增加"开箱检查清单"引导买家系统化验货
- 突出退货保障（迎合确定性需求）

**对 JD 的建议**：
- 对于高价值电子产品，强化"正品保障"标识
- 提供更详细的规格参数对比工具
- 利用"先看再买"视频评测降低信息不对称

### 2.4 长期/短期导向 (LTO) — 价值预期差异

**发现**：虽然 LTO 理论预期 JD 用户更长期导向，但数据显示 Amazon 用户也高度关注手机能用多久。

**对两平台的通用建议**：
- 在详情页展示"长期使用成本"对比（维修率、电池衰减、二手保值率）
- 提供延保/以旧换新等长期价值服务
- 展示"90天/180天/1年"使用回顾类内容

### 2.5 放纵/克制 (IVR) — 情感表达差异

**发现**：Amazon 评论情感更两极分化，JD 评论文本情感浓度虽低但评分极端。

**对 Amazon 的建议**：
- 针对极端正面/负面评论设置自动化客服分流
- 产品改进闭环：将负面评论关键词自动提取入产品迭代需求
- "情感化营销"：利用正面用户故事进行品牌传播

**对 JD 的建议**：
- 在评价区展示"情感分布图"帮助消费者快速判断
- 对包含负面情感但高评分的评论进行深度分析（潜在不满信号）

---

## 三、品牌传播策略框架

### 3.1 差异化定位矩阵

|  | 中国市场 (京东) | 美国市场 (Amazon) |
|--|----------------|-------------------|
| **核心诉求** | 性价比、品质保障 | 真实体验、交易透明 |
| **沟通风格** | 权威背书、数据说话 | 个人叙事、社区口碑 |
| **信任建立** | 品牌权威 + 正品认证 | 用户评价 + 第三方验证 |
| **内容形式** | 参数对比、评测视频 | 使用故事、开箱分享 |

### 3.2 可复用分析框架

本项目构建了一个可复用的跨文化评论分析流程：

```
原始评论 → 数据清洗 → 主题建模(BERTopic) → 情感分析 
    → 多维度评价(熵权TOPSIS) → Hofstede验证 → 营销策略生成
```

**可直接复用于**：
- 其他电子产品（如三星 vs 华为）
- 其他文化市场（如日本、印度、欧洲）
- 其他电商平台（如天猫、eBay、Shopee）

---

## 四、输出文件清单

| 文件 | 说明 |
|------|------|
| `wordcloud_comparison.png` | JD vs Amazon 词云对比 |
| `keyword_top20_comparison.png` | Top 20 高频关键词 |
| `topic_distribution_comparison.png` | 主题分布饼图+柱状图 |
| `metrics_heatmap.png` | 多维度指标热力图 |
| `rating_distribution_comparison.png` | 评分分布对比 |
| `cultural_indicators_comparison.png` | Hofstede 指标差异 |
| `comprehensive_dashboard.png` | 综合仪表盘 |
| `cross_cultural_review_analysis.db` | SQLite 数据库（可复用） |
| `marketing_strategy_report.md` | 本策略报告 |

---

*报告生成时间：{datetime.now().isoformat()}*  
*分析方法论详见 Hofstede 验证报告和 BERTopic 主题输出*
"""
    
    report_path = os.path.join(OUTPUT_DIR, 'marketing_strategy_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"  ✓ marketing_strategy_report.md")
    return report_path

report_path = generate_strategy_report(data)

# ============================================================
# 7. 汇总
# ============================================================
print("\n" + "="*60)
print("第六步：结果可视化与成果展示 — 完成！")
print("="*60)
print(f"\n输出目录: {OUTPUT_DIR}")
print("\n生成文件:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"  📊 {f} ({size/1024:.1f} KB)")

print("\n✨ 下一步建议:")
print("  1. 查看 comprehensive_dashboard.png 了解全局")
print("  2. 打开 cross_cultural_review_analysis.db 进行交互式查询")
print("  3. 阅读 marketing_strategy_report.md 获取策略建议")
print("  4. 可将这些图表嵌入 PPT 或论文")
