"""Read a page the way a browser assembles it: its HTML plus the files its code was moved to."""

import re


def page_code(client, path):
    """The page's HTML with every /assets/ link replaced by that file's content."""
    html = client.get(path).get_data(as_text=True)

    def inline(match):
        return client.get(match.group(1)).get_data(as_text=True)
    html = re.sub(r'<script src="(/assets/[^"]+)"></script>', inline, html)
    return re.sub(r'<link rel="stylesheet" href="(/assets/[^"]+)">', inline, html)


def page_data(client, path):
    """The per-request data the layout hands to its scripts (window.JTC)."""
    import json
    return json.loads(re.search(r"window\.JTC = (.*?);</script>", client.get(path).get_data(as_text=True)).group(1))
