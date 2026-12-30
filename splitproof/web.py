"""Tiny stdlib API + polished self-contained results viewer."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/results":
            path=ROOT/"artifacts/results.json"
            if not path.exists(): self.send_error(404,"Run python -m splitproof.cli first"); return
            data=path.read_bytes(); self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Access-Control-Allow-Origin","*"); self.end_headers(); self.wfile.write(data); return
        page=(ROOT/"index.html").read_bytes(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers(); self.wfile.write(page)
def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765); a=p.parse_args()
    print(f"SplitProof at http://{a.host}:{a.port} (API /api/results)"); HTTPServer((a.host,a.port),Handler).serve_forever()
if __name__ == "__main__": main()
