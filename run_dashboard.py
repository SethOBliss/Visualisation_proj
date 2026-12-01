import http.server
import os
import socketserver
import sys
import webbrowser

PORT = 8000
DIRECTORY = os.path.join(os.path.dirname(__file__), "app")

class DualHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)
    
    # Ensure proper headers for OpenStreetMap tiles and modern web assets
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

def run_server():
    global PORT
    for attempt_port in [8000, 8080, 8088, 8888]:
        try:
            with socketserver.TCPServer(("", attempt_port), DualHandler) as httpd:
                PORT = attempt_port
                url = f"http://localhost:{PORT}"
                print("=" * 70)
                print("  🌟 CHENNAI SWIGGY FOOD DELIVERY INTELLIGENCE DASHBOARD")
                print("=" * 70)
                print(f"  • Local Server URL : {url}")
                print(f"  • Serving Path     : {DIRECTORY}")
                print(f"  • Map Tile Layer   : OpenStreetMap Standard (OSM Foundation)")
                print(f"  • Metric Engine    : Bayesian Quality + Menu Focus (Spoon Score)")
                print("=" * 70)
                print("  Opening dashboard in your web browser...")
                print("  Press Ctrl+C to terminate the server anytime.")
                print("=" * 70)
                webbrowser.open(url)
                httpd.serve_forever()
                break
        except OSError:
            continue
        except KeyboardInterrupt:
            print("\nServer gracefully stopped. Goodbye!")
            sys.exit(0)

if __name__ == "__main__":
    run_server()
