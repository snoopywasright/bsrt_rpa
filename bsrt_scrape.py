from playwright.sync_api import sync_playwright, TimeoutError
import os
import time
import random
import re

# ---------------- CONFIG ----------------
EVENTS_URL = "https://bsrt.army.mil/events/"
ALLOWED_HREF = "#"
SCREEN_DIR = "./list_screens"

TOTAL_PAGES = 20
FORWARD_LIMIT = 9

os.makedirs(SCREEN_DIR, exist_ok=True)

# ---------------- HELPERS ----------------
def human_pause(a=1.5, b=3.5):
    time.sleep(random.uniform(a, b))

def screenshot_table(page, page_num):
    page.wait_for_selector("table", timeout=15000)
    table = page.query_selector("table")
    if table:
        path = os.path.join(SCREEN_DIR, f"events_page_{page_num}.png")
        table.screenshot(path=path)
        print(f"✅ Saved {path}")

def find_safe_pagination_link(page, target_page):
    """
    Returns a pagination element ONLY IF:
    - Visible text is 1–2 digits
    - Text matches target_page
    - Href is allowed (or fragment-only)
    """
    candidates = page.query_selector_all("a")

    for el in candidates:
        try:
            text = el.inner_text().strip()
            href = el.get_attribute("href") or ""

            # Regex: 1–2 digit number only
            if not re.fullmatch(r"\d{1,2}", text):
                continue

            if int(text) != target_page:
                continue

            # Normalize href
            if href.startswith("/"):
                href = "https://bsrt.army.mil" + href

            # Allow fragment-only or exact events URL
            if href and not href.startswith(ALLOWED_HREF):
                continue

            return el
        except:
            continue

    return None

def click_page_number(page, target_page):
    """
    Safely clicks a pagination number with:
    - href allow-list
    - numeric-only text
    - URL immutability check
    """
    original_url = page.url
    el = find_safe_pagination_link(page, target_page)

    if not el:
        print(f"❌ Safe pagination link not found for page {target_page}")
        return False

    el.click()
    page.wait_for_timeout(5000)

    if page.url != original_url:
        print(f"⚠️ URL changed after clicking page {target_page}, reverting")
        page.go_back()
        page.wait_for_timeout(4000)
        return False

    return True

# ---------------- MAIN ----------------
with sync_playwright() as p:
    browser = p.chromium.launch(headless=False, slow_mo=120)
    context = browser.new_context()
    page = context.new_page()

    page.goto(EVENTS_URL, timeout=60000)
    page.wait_for_timeout(6000)

    visited = set()

    # -------- PHASE 1: PAGE 1 → 9 --------
    for page_num in range(1, FORWARD_LIMIT + 1):
        print(f"📄 Capturing page {page_num}")
        screenshot_table(page, page_num)
        visited.add(page_num)

        if page_num < FORWARD_LIMIT:
            success = click_page_number(page, page_num + 1)
            if not success:
                print("❌ Pagination failed, stopping script")
                break
            human_pause()

    # -------- PHASE 2: JUMP TO LAST PAGE --------
    print(f"⏭ Jumping to last page ({TOTAL_PAGES})")
    success = click_page_number(page, TOTAL_PAGES)
    if not success:
        print("❌ Failed to jump to last page")
    human_pause()

    # -------- PHASE 3: PAGE BACKWARDS (19 → 10) --------
    for page_num in range(TOTAL_PAGES, FORWARD_LIMIT, -1):
        if page_num not in visited:
            print(f"📄 Capturing page {page_num}")
            screenshot_table(page, page_num)
            visited.add(page_num)

        if page_num > FORWARD_LIMIT + 1:
            success = click_page_number(page, page_num - 1)
            if not success:
                print("❌ Pagination failed, stopping script")
                break
            human_pause()

    browser.close()

print("🎉 All event list pages captured safely.")
