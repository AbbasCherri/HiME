"""Serve ~/HiME/runs/zenodo on 127.0.0.1:8765 (read-only, with CORS) so a browser page on the same machine can fetch the archives.
Used once for the Zenodo upload (scripts/zenodo_upload_grid.js); stop it afterwards. Usage: python3 -B scripts/serve_zenodo.py"""
import functools
import http.server
import os


class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()


root = os.path.expanduser("~/HiME/runs/zenodo")
http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(H, directory=root)).serve_forever()
