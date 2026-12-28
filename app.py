"""Local web page for the image search.

Run:   python app.py
Open:  http://127.0.0.1:5000
"""
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from clip_search import ClipEncoder, ImageIndex, build_index

HOST, PORT = "127.0.0.1", 5000  # 127.0.0.1 means only this computer can open the page

app = Flask(__name__)
print("Loading CLIP, please wait...")
encoder = ClipEncoder()
index = ImageIndex.load()
status = {"running": False, "done": 0, "total": 0, "message": "", "error": ""}
lock = threading.Lock()


@app.before_request
def only_this_page():
    """Refuse requests that other websites try to send to this app."""
    allowed = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
    origin = request.headers.get("Origin")
    if request.host not in allowed or (origin and origin.split("//")[-1] not in allowed):
        abort(403)


@app.get("/")
def home():
    return render_template("index.html", folder=index.folder, count=len(index.paths))


def index_in_background(folder):
    global index

    def progress(done, total):
        status.update(done=done, total=total)

    try:
        start = time.perf_counter()
        new_index, summary = build_index(encoder, folder, old=index, progress=progress)
        new_index.save()
        index = new_index
        seconds = time.perf_counter() - start
        message = (f"{summary['total']} images ready in {seconds:.1f} s "
                   f"({summary['new']} new, {summary['reused']} unchanged)")
        if summary["skipped"]:
            message += f". {len(summary['skipped'])} files could not be read"
        status.update(message=message)
    except Exception as error:
        status.update(error=str(error))
    finally:
        status.update(running=False)


@app.post("/index")
def start_index():
    folder = request.get_json().get("folder", "").strip().strip('"')
    if not folder or not Path(folder).is_dir():
        return jsonify(error="That folder was not found. Check the path and try again."), 400
    with lock:
        if status["running"]:
            return jsonify(error="Indexing is already running."), 409
        status.update(running=True, done=0, total=0, message="", error="")
    threading.Thread(target=index_in_background, args=(folder,), daemon=True).start()
    return jsonify(ok=True)


@app.get("/status")
def get_status():
    return jsonify({**status, "count": len(index.paths)})


@app.get("/search")
def search():
    text = request.args.get("q", "").strip()
    if not text:
        return jsonify(error="Type a description first."), 400
    current = index
    if not current.paths:
        return jsonify(error="Index a folder first."), 400
    start = time.perf_counter()
    results = current.search(encoder, text)
    milliseconds = (time.perf_counter() - start) * 1000
    return jsonify(
        ms=round(milliseconds),
        results=[{"id": i, "name": Path(p).name, "path": p, "score": round(s, 3)} for i, p, s in results],
    )


@app.get("/image/<int:number>")
def image(number):
    # Only images in the index can be opened, never any other file
    if number >= len(index.paths) or not Path(index.paths[number]).is_file():
        abort(404)
    return send_file(index.paths[number])


if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
