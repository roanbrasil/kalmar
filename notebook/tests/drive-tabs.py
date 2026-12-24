"""Browser integration with mock Drive, OAuth and revision server. Run with Python Playwright."""
import json
from pathlib import Path
from shutil import which
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

web = Path(__file__).resolve().parents[1] / "web"
state = {"revision": 1, "title": "Local", "cells": [{"kind":"rust","source":"42"}]}
uploads = []
errors = []


def route(r):
    req = r.request
    url = urlsplit(req.url)
    if url.hostname == "accounts.google.com":
        return r.fulfill(content_type="text/javascript", body="""
        window.google={accounts:{oauth2:{initTokenClient(o){
          if (!o.scope.endsWith('/drive.file')) throw Error('scope');
          return {requestAccessToken(){o.callback({access_token:'test-only',expires_in:3600})}}
        }}}};""")
    if url.hostname == "www.googleapis.com":
        assert req.headers["authorization"] == "Bearer test-only"
        assert "x-kalmar-key" not in req.headers
        if req.method == "POST":
            uploads.append(req.post_data)
            return r.fulfill(json={"id":"saved"})
        if url.path.endswith("/item"):
            return r.fulfill(json=json.loads(uploads[0].split("\r\n\r\n")[-1].split("\r\n--")[0]))
        return r.fulfill(json={"files":[{"id":"item","name":"Drive.irstnb"}]})
    if url.path.startswith("/api/"):
        if url.path == "/api/load":
            return r.fulfill(json={"doc":state,"gpu":False})
        if url.path == "/api/save":
            data = json.loads(req.post_data)
            if data["revision"] != state["revision"]:
                return r.fulfill(status=409,body="Conflict")
            state.update(data)
            state["revision"] += 1
            return r.fulfill(json=state["revision"])
        return r.fulfill(body="null",content_type="application/json")
    path = web / (url.path.strip("/") or "index.html")
    return r.fulfill(path=path) if path.is_file() else r.fulfill(status=404)


with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=which("google-chrome") or which("chromium"))
    context = browser.new_context()
    context.add_init_script("localStorage.setItem('kalmar-language','pt')")
    context.route("**/*",route)
    a,b = context.new_page(),context.new_page()
    for page in (a,b):
        page.set_default_timeout(12000)
        page.on("dialog",lambda dialog: dialog.accept())
        page.on("pageerror",lambda error: errors.append(str(error)))
        page.goto("http://localhost/#test")
        page.wait_for_selector("article textarea")
        page.evaluate("toggleTabSync()")
    a.evaluate("doc.title='Updated';save()")
    b.locator('#titlebox').wait_for()
    expect(b.locator('#titlebox')).to_have_value('Updated')
    b.evaluate("doc.title='Pending';change();clearTimeout(timer)")
    a.evaluate("doc.title='Other';save()")
    b.wait_for_selector('#tabSync button:text("Recarregar")')
    assert b.evaluate("doc.title") == "Pending"
    b.locator("#tabSync button:text('Recarregar')").dispatch_event("click")
    expect(b.locator('#titlebox')).to_have_value('Other')
    a.evaluate("openDrive()")
    a.fill("#driveDialog input","123-demo.apps.googleusercontent.com")
    a.locator("#driveDialog button:text('Conectar')").dispatch_event("click")
    a.locator("#driveDialog button:text('Autorizar')").dispatch_event("click")
    a.wait_for_selector(".driveList button")
    a.locator("#driveDialog button:text('Salvar uma cópia')").dispatch_event("click")
    a.wait_for_selector("#driveDialog p:text('Cópia salva')")
    assert 'Other.irstnb' in uploads[0] and '42' in uploads[0]
    a.locator(".driveList button").dispatch_event("click")
    expect(a.locator('#titlebox')).to_have_value('Drive')
    assert a.evaluate("doc.cells[0].source") == '42'
    assert "test-only" not in a.evaluate("JSON.stringify(localStorage)")
    assert not errors,errors
    print("OK: sync, conflict, reload, OAuth, Drive export and import")
    browser.close()
