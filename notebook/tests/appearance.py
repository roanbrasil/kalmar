"""Run with Python Playwright and Chrome/Chromium."""
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright, expect

web = Path(__file__).resolve().parents[1] / "web"
errors = []


def serve(route):
    path = route.request.url.split("localhost/")[-1].split("#")[0]
    if path == "api/load":
        return route.fulfill(json={"gpu":False,"doc":{
            "title":"Arquivo", "revision":2,
            "cells":[{"kind":"rust","source":"Salvar","out":"Fechar","ok":True}]}})
    if path.startswith("api/"):
        return route.fulfill(body="null",content_type="application/json")
    file = web / (path or "index.html")
    return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)


with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=which("google-chrome") or which("chromium"))
    p = b.new_page()
    p.on("pageerror",lambda e: errors.append(str(e)))
    p.route("**/*",serve)
    p.set_default_timeout(15000)
    p.goto("http://localhost/#test")
    expect(p.locator("#language")).to_have_value("en")
    expect(p.locator("body")).to_have_css("background-color","rgb(255, 255, 255)")
    for locale,menu,save in [("en","File","Save"),("fr","Fichier","Enregistrer"),
                             ("pt","Arquivo","Salvar"),("es","Archivo","Guardar")]:
        p.select_option("#language",locale)
        item = p.locator("#menubar button").first
        expect(item).to_have_text(menu)
        item.dispatch_event("click")
        expect(p.locator("#actions")).to_contain_text(save)
        p.keyboard.press("Escape")
        expect(p.locator("#titlebox")).to_have_value("Arquivo")
        expect(p.locator("article textarea")).to_have_value("Salvar")
        expect(p.locator("article output")).to_contain_text("Fechar")
    p.locator("#appearance").dispatch_event("click")
    p.reload()
    expect(p.locator("#language")).to_have_value("es")
    expect(p.locator("body")).to_have_css("background-color","rgb(0, 0, 0)")
    p.set_viewport_size({"width":390,"height":844})
    expect(p.locator("#language")).to_be_in_viewport()
    expect(p.locator("#appearance")).to_be_in_viewport()
    assert not errors,errors
    print("OK: locales, menus, data preservation, themes, persistence, mobile")
    b.close()
