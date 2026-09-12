from DrissionPage import ChromiumOptions, ChromiumPage

co = (
    ChromiumOptions()
    .set_browser_path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    .set_user_data_path(r"D:\JD_Profile")
)

page = ChromiumPage(co)
page.get("https://www.jd.com")

input("✅ 浏览器已打开，请在此窗口中登录京东。\n登录成功后回到此终端按 Enter 键继续...")
print("💾 登录状态已保存，可以关闭窗口了。")
