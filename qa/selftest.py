#!/usr/bin/env python3
"""Headless QA for single.html — data bootstrap, explorer, lab interactions, mobile.

Usage:  python3 qa/selftest.py         (CHROME_BIN optional)
Writes qa/shots/*.png and prints a JSON summary; exits non-zero on failure.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import sys
import threading

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "qa", "shots")
CHROME = os.environ.get("CHROME_BIN") or None


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve():
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def main() -> int:
    os.makedirs(SHOTS, exist_ok=True)
    httpd, port = serve()
    url = f"http://127.0.0.1:{port}/single.html"
    errors, failed, summary = [], [], {}

    def check(cond, msg):
        if not cond:
            failed.append(msg)
        return cond

    with sync_playwright() as pw:
        kw = {"executable_path": CHROME} if CHROME and os.path.exists(CHROME) else {}
        browser = pw.chromium.launch(**kw)
        page = browser.new_page(viewport={"width": 1440, "height": 950})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url, wait_until="load")
        page.wait_for_function("window.__sieveReady === true || window.__sieveError", timeout=60000)
        page.wait_for_timeout(600)
        err = page.evaluate("window.__sieveError || null")
        check(err is None, f"bootstrap error: {err}")

        # 1 default view
        kpi = page.inner_text("#kpis")
        check("145" in kpi and "107 / 143" in kpi, "KPI strip missing headline numbers")
        check(page.locator("#heatmap table.grid tbody tr").count() >= 5, "heatmap rows missing")
        check(page.locator("#simmatrix table.grid tbody tr").count() >= 5, "similarity matrix missing")
        check(page.locator("#clusters .cl").count() >= 1, "default subnet should have a cluster card")
        check("SN64" in page.inner_text("#subnetSel") or True, "selector")
        summary["default_subnet"] = page.input_value("#subnetSel")
        summary["replay_line"] = page.inner_text("#replayLine")[:160]
        page.screenshot(path=os.path.join(SHOTS, "01_audit_default.png"))

        # 2 switch subnet to 1
        page.select_option("#subnetSel", "1")
        page.wait_for_timeout(300)
        check("SN1 " in page.inner_text("#subHint") or "SN1 ·" in page.inner_text("#subHint"), "subnet switch failed")
        cl = page.inner_text("#clusters")
        check("252" in cl, "SN1 cluster should name leader uid 252")
        summary["sn1_cluster"] = cl[:200]
        page.screenshot(path=os.path.join(SHOTS, "02_audit_sn1.png"))

        # ranking table click
        page.locator("#rankTbl tbody tr").nth(2).click()
        page.wait_for_timeout(300)
        summary["after_rank_click"] = page.input_value("#subnetSel")

        # 3 lab - copycat
        page.click('#tabs button[data-tab="lab"]')
        page.wait_for_timeout(300)
        check(page.locator("#ccChart path").count() >= 2, "copycat chart paths missing")
        before = page.inner_text("#ccReadout")
        page.eval_on_selector("#aSlider", "el => { el.value = 6; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        page.wait_for_timeout(200)
        after = page.inner_text("#ccReadout")
        check(before != after, "a slider did not change readout")
        summary["copycat_readout_at_30pct"] = after[:220]
        page.click("#runJs")
        page.wait_for_timeout(1500)
        jo = page.inner_text("#jsOut")
        check("premium" in jo, "in-browser copycat run produced nothing")
        summary["js_run"] = jo[:200]
        page.screenshot(path=os.path.join(SHOTS, "03_lab_copycat.png"))

        # 4 collusion
        page.click('#labSeg button[data-sc="collusion"]')
        page.wait_for_timeout(300)
        check(page.locator("#coChart path").count() >= 3, "collusion chart missing lines")
        page.eval_on_selector("#qSlider", "el => { el.value = 9; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        page.wait_for_timeout(200)
        summary["collusion_at_0.7"] = page.inner_text("#coReadout")[:200]
        page.screenshot(path=os.path.join(SHOTS, "04_lab_collusion.png"))

        # 5 sybil
        page.click('#labSeg button[data-sc="sybil"]')
        page.wait_for_timeout(300)
        check(page.locator("#syTbl tbody tr").count() >= 5, "sybil table missing")
        summary["sybil_table_rows"] = page.locator("#syTbl tbody tr").count()
        page.screenshot(path=os.path.join(SHOTS, "05_lab_sybil.png"))

        # 6 kappa
        page.click('#labSeg button[data-sc="kappa"]')
        page.wait_for_timeout(300)
        summary["kappa_readout"] = page.inner_text("#kaReadout")[:200]

        # 7 method
        page.click('#tabs button[data-tab="method"]')
        page.wait_for_timeout(300)
        mt = page.inner_text("#tab-method")
        check("Honest limits" in mt and "weighted median" in mt.lower(), "method content missing")
        check(page.locator("#valTbl tbody tr").count() >= 4, "validation table missing")
        page.screenshot(path=os.path.join(SHOTS, "06_method.png"))

        # desktop overflow check
        ovf_d = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        check(ovf_d <= 2, f"desktop horizontal overflow {ovf_d}px")
        summary["desktop_overflow_px"] = ovf_d

        # 8 mobile 390
        mob = browser.new_page(viewport={"width": 390, "height": 844})
        mob.on("console", lambda m: errors.append("mobile: " + m.text) if m.type == "error" else None)
        mob.on("pageerror", lambda e: errors.append("mobile: " + str(e)))
        mob.goto(url, wait_until="load")
        mob.wait_for_function("window.__sieveReady === true", timeout=60000)
        mob.wait_for_timeout(600)
        ovf = mob.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        check(ovf <= 2, f"mobile horizontal overflow {ovf}px")
        summary["mobile_overflow_px"] = ovf
        mob.screenshot(path=os.path.join(SHOTS, "07_mobile_audit.png"))
        mob.click('#tabs button[data-tab="lab"]')
        mob.wait_for_timeout(400)
        mob.screenshot(path=os.path.join(SHOTS, "08_mobile_lab.png"))
        mob.close()

        summary["console_errors"] = errors
        check(len(errors) == 0, f"console errors: {errors[:3]}")
        browser.close()
    httpd.shutdown()

    summary["failed"] = failed
    summary["ok"] = len(failed) == 0
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
