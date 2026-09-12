from DrissionPage import ChromiumOptions, ChromiumPage
from DrissionPage.common import Actions
import time, csv, re, random, urllib.parse
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

BROWSER_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PROFILE_PATH = r"D:\Amazon_Profile"  
START_URL = "https://www.amazon.com/product-reviews/B0DHJH2GZL/ref=cm_cr_getr_d_paging_btm_prev_1?ie=UTF8&reviewerType=all_reviews&pageNumber=1"
MAX_PAGES = 10
OUT_CSV = "amazon_reviews.csv"

ABS_BODY_XPATH = r'/html/body/div[1]/div[1]/div[2]/div/div[1]/div/div[1]/div[4]/div/ul[1]/li[1]/span/div/div/div[4]/span/span'

def to_float_rating(text: str):
    m = re.search(r'([0-9.]+)\s+out of', text or '')
    return float(m.group(1)) if m else None

def safe(ele):
    return ele.text.strip() if ele else ''

def set_url_page(url, page):
    u = urlparse(url)
    q = parse_qs(u.query)
    q['pageNumber'] = [str(page)]
    new_q = urlencode({k:v[0] for k,v in q.items()})
    return urlunparse((u.scheme, u.netloc, u.path, u.params, new_q, u.fragment))

def pass_captcha_if_any(dp):
    if 'validateCaptcha' in (dp.url or '') or dp.ele('css:input#captchacharacters'):
        print("检测到验证码，请手动完成。")
        while 'validateCaptcha' in (dp.url or '') or dp.ele('css:input#captchacharacters'):
            time.sleep(1)

def site_and_asin_from_url(url):
    u = urlparse(url)
    site = u.netloc  
    parts = u.path.split('/')
    asin = ''
    if 'product-reviews' in parts:
        i = parts.index('product-reviews')
        if i + 1 < len(parts):
            asin = parts[i + 1]
    return site, asin

def scrape_one_page(dp, url, writer, site, asin, page):
    dp.get(url)
    dp.wait.doc_loaded(timeout=40)
    pass_captcha_if_any(dp)

    dp.scroll.to_top(); time.sleep(0.6)
    dp.scroll.to_bottom(); time.sleep(0.6)

    dp.wait.ele_displayed('css:#cm_cr-review_list, div[data-hook="review"], div[id^="customer_review-"]', timeout=20)

    reviews = dp.eles('css:div[data-hook="review"]')
    if not reviews:
        reviews = dp.eles('css:div[id^="customer_review-"]')

    if not reviews:
        abs_nodes = dp.eles('xpath:' + ABS_BODY_XPATH)
        if abs_nodes:
            txt = '\n'.join([n.text.strip() for n in abs_nodes if n.text])
            if txt:
                writer.writerow({'site': site, 'ASIN': asin, '昵称':'', '标题':'', '评论':txt,
                                 '分数':'', '日期':'', '变体':'', 'page':page, 'url':url})
                print(f"[{site} {asin}] 第{page}页：用绝对XPath兜底，写入 {len(abs_nodes)} 条正文片段。")
                return True
        info = dp.ele('css:span[data-hook="cr-filter-info-review-rating-count"], #filter-info-section')
        print(f"[{site} {asin}] 第{page}页没有抓到评论（info={safe(info)}）。")
        return False

    got = 0
    for rv in reviews:
        name   = safe(rv.ele('css:span.a-profile-name'))
        title  = safe(rv.ele('css:a[data-hook="review-title"] span'))
        body   = safe(rv.ele('css:span[data-hook="review-body"] span'))
        if not body:  
            body = safe(rv.ele('xpath:.//span[@data-hook="review-body"]')) or safe(rv.ele('xpath:.//*[contains(@class,"review-text") or @data-hook="review-body"]'))

        date   = safe(rv.ele('css:span[data-hook="review-date"]'))
        rating = to_float_rating(safe(rv.ele('css:i[data-hook="review-star-rating"] span')))
        variant= safe(rv.ele('css:a[data-hook="format-strip"]'))

        if not body:
            continue

        writer.writerow({
            'site': site, 'ASIN': asin, '昵称': name, '标题': title, '评论': body,
            '分数': rating, '日期': date, '变体': variant, 'page': page, 'url': url
        })
        got += 1

    print(f"[{site} {asin}] 第{page}页抓到 {got} 条。")
    return got > 0

def main():
    co = (ChromiumOptions()
          .set_browser_path(BROWSER_PATH)
          .set_user_data_path(PROFILE_PATH)
          .set_argument('--lang=en-US')
          .set_argument('--disable-blink-features=AutomationControlled'))
    dp = ChromiumPage(co); Actions(dp)

    site, asin = site_and_asin_from_url(START_URL)

    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['site','ASIN','昵称','标题','评论','分数','日期','变体','page','url'])
        writer.writeheader()

        for page in range(1, 21):
            url = set_url_page(START_URL, page)
            ok = scrape_one_page(dp, url, writer, site, asin, page)
            time.sleep(random.uniform(1.2, 2.5))
            if not ok:
                break

    print("Done. 输出：", OUT_CSV)

if __name__ == '__main__':
    main()
