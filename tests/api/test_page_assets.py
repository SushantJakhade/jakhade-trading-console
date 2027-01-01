"""Inline CSS and JavaScript is served as cacheable files; request data never is."""

import gzip
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import DictLoader, Environment
from pagecode import page_code, page_data

import page_assets

pytestmark = [pytest.mark.api, pytest.mark.integration]

LONG = "let total = 0; " * 40


def render(source, **context):
    env = Environment(loader=DictLoader({"page.html": source}), extensions=[page_assets.InlineAssets], autoescape=True)
    return env.get_template("page.html").render(**context)


def test_static_blocks_move_to_files_and_blocks_with_data_stay():
    html = render(f"<style>{'.a{color:red} ' * 40}</style><script>{LONG}</script>"
                  f"<script>const user = {{{{ name|tojson }}}}; {LONG}</script><script>tiny()</script>", name="Asha")
    links = re.findall(r"/assets/[0-9a-f]{20}\.(css|js)", html)
    assert links == ["css", "js"]
    assert 'const user = "Asha";' in html and "<script>tiny()</script>" in html


def test_a_changed_block_gets_a_new_address():
    first, second = (render(f"<script>{LONG}{tail}</script>") for tail in ("", "// edited"))
    assert first != second and render(f"<script>{LONG}</script>") == first


def test_pages_share_one_layout_file_and_it_may_be_kept_forever(admin_client):
    pages = [set(re.findall(r"/assets/[0-9a-f]{20}\.\w+", admin_client.get(p).get_data(as_text=True)))
             for p in ("/", "/journal", "/risk")]
    shared = set.intersection(*pages)
    assert {name.rsplit(".")[-1] for name in shared} == {"css", "js"}
    for name in shared:
        packed = admin_client.get(name, headers={"Accept-Encoding": "gzip"})
        plain = admin_client.get(name)
        assert packed.headers["Content-Encoding"] == "gzip" and gzip.decompress(packed.get_data()) == plain.get_data()
        assert "immutable" in plain.headers["Cache-Control"] and plain.headers["Vary"].startswith("Accept-Encoding")
        assert plain.mimetype == ("text/css" if name.endswith("css") else "text/javascript")


def test_a_worker_that_has_not_rendered_the_page_can_serve_its_files(admin_client):
    name = re.search(r"/assets/[0-9a-f]{20}\.js", admin_client.get("/heatmap").get_data(as_text=True)).group(0)
    body = admin_client.get(name).get_data()
    page_assets._files.clear()
    import dashboard
    dashboard.app.jinja_env.cache.clear()
    assert admin_client.get(name).get_data() == body
    assert admin_client.get("/assets/00000000000000000000.js").status_code == 404
    assert admin_client.get("/assets/..%2fconfig.py").status_code == 404


def test_no_file_carries_request_data(admin_client, user_client):
    """The files are public and cached forever, so tokens and roles must stay in the page."""
    admin, user = page_data(admin_client, "/"), page_data(user_client, "/")
    assert admin["admin"] is True and user["admin"] is False
    for client, data in ((admin_client, admin), (user_client, user)):
        html = client.get("/settings").get_data(as_text=True)
        for name in set(re.findall(r"/assets/[0-9a-f]{20}\.\w+", html)):
            assert data["csrf"] not in client.get(name).get_data(as_text=True)
    assert "loadTeamUsers" in page_code(user_client, "/settings") and 'id="teamForm"' not in page_code(user_client, "/settings")


def test_most_of_a_page_is_cached_after_the_first_visit(admin_client):
    for path in ("/", "/sj", "/risk", "/calendar"):
        html = admin_client.get(path, headers={"Accept-Encoding": "gzip"}).get_data()
        assert len(html) < 14_000, f"{path} sends {len(html)} bytes on every view"


NODE = shutil.which("node")


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_the_status_bar_knows_holidays_and_early_closes(admin_client):
    page = page_code(admin_client, "/journal")
    code = page[page.index("function sessionState("):page.index("function updateMarketSessions()")]
    cases = {
        "open": (("2026-12-24", 600), 555, 930, "NSE", "OPEN", "closes in 5h 30m"),
        "christmas": (("2026-12-25", 615), 555, 930, "NSE", "CLOSED", "Christmas · opens Mon 09:15"),
        "before a long weekend": (("2026-12-24", 1080), 555, 930, "NSE", "CLOSED", "opens Mon 09:15"),
        "early close": (("2026-12-24", 750), 570, 960, "US", "OPEN", "closes in 0h 30m"),
        "after an early close": (("2026-12-24", 840), 570, 960, "US", "CLOSED", "opens Mon 09:30"),
    }
    import market_calendar
    from datetime import date
    closures = market_calendar.upcoming_closures(date(2026, 12, 20))
    script = code + "const C = " + json.dumps(closures) + ";\n" + "".join(
        f"{{ const s = sessionState({json.dumps({'date': day, 'min': minute, 'hhmm': ''})}, {opens}, {closes}, C.{market}, "
        f"'{market}' === 'US' ? C.US_EARLY : []); console.log((s.isOpen ? 'OPEN' : 'CLOSED') + '|' + s.note); }}\n"
        for (day, minute), opens, closes, market, _, _ in cases.values())
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30, check=True).stdout.splitlines()
    for (label, case), line in zip(cases.items(), out):
        assert line == f"{case[4]}|{case[5]}", label


def page_scripts(client, path):
    """A page's scripts and event-handler attributes, as the undefined-names check reads them."""
    page = client.get(path).get_data(as_text=True)
    scripts = []
    for tag, body in re.findall(r"<script([^>]*)>(.*?)</script>", page, re.S):
        own = re.search(r'src="(/(?:assets|static)/[^"]+)"', tag)
        if own:
            body = client.get(own.group(1)).get_data(as_text=True)
        elif "src=" in tag or "json" in tag:
            continue
        scripts.append(body)
    handlers = [html.unescape(re.sub(r"\$\{[^}]*\}", "0", body))
                for body in re.findall(r"""\son[a-z]+="([^"]*)\"""", "\n".join([page, *scripts]))]
    return {"scripts": scripts, "handlers": handlers}


def undefined_names(pages):
    script = Path(__file__).parents[1] / "undefined_names.js"
    run = subprocess.run([NODE, "--expose-internals", str(script)], input=json.dumps(pages), capture_output=True,
                         text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout)


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_every_page_defines_the_functions_it_calls(admin_client, user_client):
    """The Evolution page called a helper that only Settings had, so its buttons failed without a word."""
    import dashboard
    pages = {}
    for role, client in (("admin", admin_client), ("user", user_client)):
        for rule in dashboard.app.url_map.iter_rules():
            if "GET" not in rule.methods or rule.arguments or rule.rule.startswith(("/api", "/assets", "/logout")):
                continue
            reply = client.get(rule.rule)
            if reply.status_code == 200 and reply.mimetype == "text/html":
                pages[f"{role} {rule.rule}"] = page_scripts(client, rule.rule)
    assert len(pages) > 35 and sum(len(p["handlers"]) for p in pages.values()) > 200
    assert undefined_names(pages) == {}


@pytest.mark.skipif(not NODE, reason="node is not installed")
def test_the_undefined_name_check_sees_what_it_should():
    def names(script, *handlers):
        return undefined_names({"/": {"scripts": ["function shared() {}", script], "handlers": list(handlers)}}).get("/", [])
    assert names("shared(); missing();") == ["missing"]
    assert names("function f({a, b: [c] = [oops], ...rest}, d = a) { return a + c + d + rest.x; }") == ["oops"]
    assert names("{ let inner = 1; } inner;") == ["inner"]
    assert names("for (const x of [1]) x; try { y = 1 } catch (e) { e }") == ["y"]
    assert names("window.later = () => document.title; later(); typeof Chart === 'function'") == []
    assert names("const o = {key: 1, [shared()]: 2, late() { return o.anything; }}; out: for (;;) break out;") == []
    assert names("", "shared(event)", "gone(this)") == ["gone"]


def test_repeating_requests_pause_in_hidden_tabs():
    """`poll` asks nothing while the tab is hidden. A bare setInterval would, all day long, in every open tab."""
    root = Path(__file__).parents[2]
    timers = {}
    for path in [*root.glob("templates/*.html"), *root.glob("static/*.js")]:
        for job in re.findall(r"setInterval\(\s*([\w.]*)", path.read_text()):
            timers.setdefault(job, set()).add(path.name)
    # The clocks ask the server nothing; alerts must reach a hidden tab; `run` is the timer inside poll itself.
    assert timers == {"updateClock": {"base.html"}, "updateMarketSessions": {"base.html"},
                      "updateAlertBadge": {"base.html"}, "run": {"base.html"}}


def test_the_console_can_be_installed_as_an_app(client):
    import dashboard
    login = client.get("/login").get_data(as_text=True)
    manifest = client.get(html.unescape(re.search(r'rel="manifest" href="([^"]+)"', login).group(1)))      # no session: browsers send none
    assert manifest.status_code == 200 and manifest.mimetype == "application/manifest+json"
    app = manifest.get_json(force=True)
    assert app["start_url"] == "/" and app["display"] == "standalone"
    icons = {client.get(url).get_data() for url in (*(i["src"] for i in app["icons"]), "/favicon.ico",
                                                    html.unescape(re.search(r'rel="icon" href="([^"]+)"', login).group(1)))}
    assert len(icons) == 1 and icons.pop().startswith(b"<svg")
    routes = {rule.rule for rule in dashboard.app.url_map.iter_rules()}
    assert {s["url"] for s in app["shortcuts"]} <= routes
