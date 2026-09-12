from DrissionPage import ChromiumOptions, ChromiumPage
from DrissionPage.common import Actions
import time
import json, pandas as pd
import csv

def smooth_scroll_inside(dp, steps=6, delay=1.2):
    js_scroll = """
    var scroller = document.querySelector('div[data-virtuoso-scroller="true"]');
    if (scroller) {
        scroller.scrollBy(0, scroller.clientHeight * 0.9);
    }
    """
    for _ in range(steps):
        dp.run_js(js_scroll)
        time.sleep(delay)
    dp.run_js("""
        var scroller = document.querySelector('div[data-virtuoso-scroller="true"]');
        if (scroller) scroller.scrollTo(0, scroller.scrollHeight);
    """)


f = open('jd_data——test.csv', mode='w',encoding='utf-8', newline='')
csv_writer = csv.DictWriter(f, fieldnames=[
    '昵称',
    '评论',
    '分数',
    '产品',
    '日期',
])

csv_writer.writeheader()
co = (
    ChromiumOptions()
    .set_browser_path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")  
    .set_user_data_path(r"D:\JD_Profile") 
)

dp = ChromiumPage(co)
ac = Actions(dp)
time.sleep(2)
dp.get('https://item.jd.com/100142621650.html')
time.sleep(2)

dp.listen.start('client.action')
dp.ele('text:全部评价').click()

for page in range(1,21):
    print(f'正在采集第{page}页的数据内容')
    r = dp.listen.wait()
    json_data = r.response.body
    comments_list = json_data['result']['floors'][2]['data']
    for index in comments_list:
        if 'commentInfo' in [i for i in index.keys()]:
            dit = {
                '昵称':index['commentInfo']['userNickName'],
                '评论':index['commentInfo']['commentData'],
                '分数':index['commentInfo']['commentScore'],
                '产品':index['commentInfo']['productSpecifications'].replace('已购 ', ''),
                '日期':index['commentInfo']['commentDate'],
            }
            csv_writer.writerow(dit)
            print(dit)
        else:
            pass
    tab = dp.ele('css:div[data-virtuoso-scroller="true"]')
    tab.scroll.to_bottom()
    dp.scroll.to_bottom()



