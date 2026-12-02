"""Serve the controls while keeping the active MuJoCo recorder on its own thread.

Browsers can open idle speculative sockets. Read each request in its own thread
and send only complete requests to the single-threaded simulation process.
"""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock


class Controls(BaseHTTPRequestHandler):
    def reply(self, status, content, media):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/":
            page = Path(__file__).with_name("manual_record.html").read_bytes()
            self.reply(200, page, "text/html; charset=utf-8")
        elif self.path == "/state":
            self.forward(None)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/" or self.headers.get("Origin") != self.server.browser_origin:
            self.send_error(403)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 1024:
            self.send_error(400)
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self.send_error(400)
            return
        self.forward(body)

    def forward(self, body):
        port = self.server.recorder_port
        headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"}
        # Do not retry a motion request: it may already have moved the arm.
        with self.server.recorder_lock:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request(self.command, self.path, body=body, headers=headers)
                response = conn.getresponse()
                status, media = response.status, response.getheader("Content-Type")
                data = response.read()
            except (OSError, http.client.HTTPException):
                status, media = 503, "application/json"
                data = b'{"error":"Recorder connection interrupted. Refresh to check the last step."}'
            finally:
                conn.close()
        self.reply(status, data, media)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--recorder-port", type=int, default=8779)
    parser.add_argument("--browser-port", type=int, default=8779)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Controls) as server:
        server.recorder_port = args.recorder_port
        server.recorder_lock = Lock()
        server.browser_origin = f"http://127.0.0.1:{args.browser_port}"
        server.serve_forever()
