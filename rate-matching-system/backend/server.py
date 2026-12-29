"""Serves the API from main.py and the web page at one address: uvicorn server:app --port 8000"""
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from main import app

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]  # main.py's JSON home page
app.mount("/js", StaticFiles(directory=frontend_dir / "js"), name="js")


@app.get("/")
async def serve_index():
    return FileResponse(frontend_dir / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
