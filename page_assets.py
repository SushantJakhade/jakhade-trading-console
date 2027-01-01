"""Serve the CSS and JavaScript written inside templates as cacheable files.

Each page keeps its markup, styles and script in one template, which is easy
to work on but meant every click downloaded the same ~65 KB of shared layout
again, inline. While Jinja compiles a template, this extension lifts out every
<style> and <script> block that holds no template tags and leaves a link to
/assets/<hash of the content>. A browser may then keep the file for good: a
changed block gets a new address, so nothing stale is ever used.

Blocks with {{ ... }} or {% ... %} in them stay inline, because their content
belongs to one request. Keep those small and hand the data to the static code.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import threading

from flask import Response, abort, request
from jinja2.ext import Extension

_BLOCK = re.compile(r"<(style|script)>(.*?)</\1>", re.S)
_TEMPLATE_TAG = re.compile(r"\{[{%#]")
_KINDS = {"style": ("css", "text/css"), "script": ("js", "text/javascript")}
_FOREVER = "public, max-age=31536000, immutable"
_MIN_SIZE = 200      # a request costs more than a few inline lines

_files: dict[str, tuple[bytes, bytes, str]] = {}   # name -> (body, gzipped body, content type)
_lock = threading.Lock()


def _hoist(match: re.Match) -> str:
    tag, code = match.group(1), match.group(2)
    if len(code) < _MIN_SIZE or _TEMPLATE_TAG.search(code):
        return match.group(0)
    extension, mimetype = _KINDS[tag]
    body = code.strip("\n").encode()
    name = f"{hashlib.sha256(body).hexdigest()[:20]}.{extension}"
    if name not in _files:
        with _lock:
            _files[name] = (body, gzip.compress(body, 9, mtime=0), mimetype)
    if tag == "style":
        return f'<link rel="stylesheet" href="/assets/{name}">'
    return f'<script src="/assets/{name}"></script>'


class InlineAssets(Extension):
    """Jinja extension that rewrites a template's source before it is parsed."""

    def preprocess(self, source, name, filename=None):
        return _BLOCK.sub(_hoist, source)


def install(app) -> None:
    """Hoist inline blocks out of `app`'s templates and serve them under /assets/."""
    app.jinja_env.add_extension(InlineAssets)

    @app.route("/assets/<name>")
    def page_asset(name):
        if name not in _files:
            # This process may not have rendered the page that links here yet.
            for template in app.jinja_env.list_templates(extensions=["html"]):
                app.jinja_env.get_template(template)
        if name not in _files:
            abort(404)
        body, packed, mimetype = _files[name]
        zipped = "gzip" in request.headers.get("Accept-Encoding", "").lower()
        response = Response(packed if zipped else body, mimetype=mimetype)
        response.headers["Cache-Control"] = _FOREVER
        response.headers["Vary"] = "Accept-Encoding"
        if zipped:
            response.headers["Content-Encoding"] = "gzip"
        return response
