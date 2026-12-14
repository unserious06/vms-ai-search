
# FAST API server with all the endpoints

from fastapi import FastAPI, Query, BackgroundTasks
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from xprotect_client import XProtectClient
from detector import detect_objects
from vector_store import VectorStore
from embedder import get_text_embedding
from indexer import index_video_with_tracking
from datetime import datetime
from collections import defaultdict
import faiss

app = FastAPI()
client = XProtectClient()
store = VectorStore()
store.load()


# --- Pydantic model for /index request body ---
class IndexRequest(BaseModel):
    video_path: str
    camera_id: str
    frame_interval_seconds: int = 5


# --- background task wrapper ---
def run_indexing(video_path: str, camera_id: str, frame_interval_seconds: int):
    index_video_with_tracking(video_path, camera_id, frame_interval_seconds)
    store.load()  # reload index so new entries are immediately searchable


# --- grouping helper ---
def group_by_track(results):
    groups = defaultdict(list)

    for r in results:
        key = (r.get("camera_id"), r.get("track_id"))
        groups[key].append(r)

    grouped = []
    for (camera_id, track_id), entries in groups.items():
        best = max(entries, key=lambda x: x["similarity"])
        timestamps = sorted([e["timestamp"] for e in entries])

        grouped.append({
            "camera_id": camera_id,
            "track_id": track_id,
            "label": best["label"],
            "similarity": best["similarity"],
            "appearance_description": best["appearance_description"],
            "dominant_colors": best["dominant_colors"],
            "crop_b64": best["crop_b64"],
            "bbox": best["bbox"],
            "first_seen": timestamps[0],
            "last_seen": timestamps[-1],
            "appearance_count": len(entries),
            "all_timestamps": timestamps
        })

    grouped.sort(key=lambda x: x["similarity"], reverse=True)
    return grouped


# ---------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------

@app.get("/")
def root():
    return {"message": "API is alive"}


@app.get("/cameras")
def list_cameras():
    return {"cameras": client.get_cameras()}


@app.post("/index")
def index_video(request: IndexRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(
        run_indexing,
        request.video_path,
        request.camera_id,
        request.frame_interval_seconds
    )
    return {
        "status": "indexing started",
        "video_path": request.video_path,
        "camera_id": request.camera_id,
        "frame_interval_seconds": request.frame_interval_seconds,
        "message": "Indexing running in background. Search results will update as it completes."
    }


@app.get("/search")
def search(
    query: str = Query(..., description="Text description e.g. 'white jacket'"),
    top_k: int = Query(10, description="Number of results to return"),
    min_similarity: float = Query(0.22, description="Minimum similarity threshold"),
    label_filter: str = Query(None, description="Filter by object type e.g. 'person'"),
    start_time: str = Query(None, description="Optional start time YYYY-MM-DD HH:MM:SS"),
    end_time: str = Query(None, description="Optional end time YYYY-MM-DD HH:MM:SS")
):
    start_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S") if start_time else None
    end_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S") if end_time else None

    text_embedding = get_text_embedding(query)

    results = store.search(
        text_embedding,
        top_k=top_k,
        start_time=start_dt,
        end_time=end_dt,
        label_filter=label_filter if label_filter != "all" else None
    )

    filtered = [r for r in results if r["similarity"] >= min_similarity]
    grouped = group_by_track(filtered)

    return {
        "query": query,
        "min_similarity": min_similarity,
        "label_filter": label_filter or "all",
        "total_matches": len(grouped),
        "results": grouped
    }


@app.get("/search-visual", response_class=HTMLResponse)
def search_visual(
    query: str = Query(..., description="Text description e.g. 'person in dark clothing'"),
    top_k: int = Query(10),
    min_similarity: float = Query(0.20),
    label_filter: str = Query("all"),
    start_time: str = Query(None),
    end_time: str = Query(None)
):
    start_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S") if start_time else None
    end_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S") if end_time else None

    text_embedding = get_text_embedding(query)

    results = store.search(
        text_embedding,
        top_k=top_k,
        start_time=start_dt,
        end_time=end_dt,
        label_filter=label_filter if label_filter != "all" else None
    )

    filtered = [r for r in results if r["similarity"] >= min_similarity]
    grouped = group_by_track(filtered)

    # --- dynamic dropdown ---
    available_labels = sorted(set(
        m["label"] for m in store.metadata if m.get("label")
    ))
    label_options = (
        '<option value="all" '
        + ("selected" if label_filter == "all" else "")
        + ">All objects</option>"
    )
    for val in available_labels:
        selected = "selected" if label_filter == val else ""
        label_options += f'<option value="{val}" {selected}>{val.capitalize()}</option>'

    # --- build result cards ---
    cards = ""
    for r in grouped:
        if r.get("crop_b64"):
            img_tag = (
                f'<img src="data:image/jpeg;base64,{r["crop_b64"]}" '
                f'style="width:120px;height:160px;object-fit:cover;border-radius:6px;"/>'
            )
        else:
            img_tag = (
                '<div style="width:120px;height:160px;background:#333;border-radius:6px;'
                'display:flex;align-items:center;justify-content:center;color:#888;">No image</div>'
            )

        colors_html = "".join(
            f'<span style="background:{c};border:1px solid #555;padding:2px 8px;'
            f'border-radius:10px;font-size:11px;'
            f'color:{"#000" if c in ["white", "yellow"] else "#fff"}">{c}</span>'
            for c in (r.get("dominant_colors") or [])
        )

        first_seen = r.get("first_seen", "?")
        last_seen = r.get("last_seen", "?")
        count = r.get("appearance_count", 1)

        all_ts = r.get("all_timestamps", [])
        ts_items = "".join(f"<li>{ts}</li>" for ts in all_ts)
        ts_detail = ""
        if len(all_ts) > 1:
            ts_detail = f"""
            <details style="margin-top:6px;cursor:pointer;">
                <summary style="color:#4fc3f7;font-size:11px;list-style:none;">
                    &#9660; All {len(all_ts)} timestamps
                </summary>
                <ul style="margin-top:4px;padding-left:16px;font-size:11px;
                            color:#888;line-height:1.6;">
                    {ts_items}
                </ul>
            </details>
            """

        cards += f"""
        <div style="background:#1e1e1e;border:1px solid #333;border-radius:10px;padding:14px;
                    display:flex;gap:14px;align-items:flex-start;">
            {img_tag}
            <div style="flex:1;font-size:13px;line-height:1.8;">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
                    <span style="font-size:15px;font-weight:600;color:#e0e0e0;">
                        {r.get("label", "?").upper()} &mdash; Track #{r.get("track_id", "?")}
                    </span>
                    <span style="background:#2a2a2a;border:1px solid #444;color:#aaa;
                                 padding:2px 10px;border-radius:10px;font-size:11px;">
                        seen {count}x
                    </span>
                </div>
                <div>&#128247; <b>Camera:</b> {r.get("camera_id", "?")}</div>
                <div>&#9654; <b>First seen:</b> {first_seen}</div>
                <div>&#9646; <b>Last seen:</b> {last_seen}</div>
                <div>&#127919; <b>Best similarity:</b>
                    <span style="color:#4fc3f7">{r.get("similarity", "?")}</span>
                </div>
                <div>&#128065; <b>Appearance:</b>
                    {r.get("appearance_description") or "&mdash;"}
                </div>
                <div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;">
                    {colors_html}
                </div>
                {ts_detail}
                <div style="margin-top:6px;color:#888;font-size:11px;">
                    bbox: {r.get("bbox", "?")}
                </div>
            </div>
        </div>
        """

    no_results = (
        "<p style='color:#888;text-align:center;margin-top:40px;'>"
        "No results above similarity threshold.</p>"
        if not grouped else ""
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>VMS AI Search</title>
    <meta charset="utf-8"/>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: #121212; color: #ccc; font-family: sans-serif; padding: 30px; }}
        h1 {{ color: #fff; margin-bottom: 4px; }}
        .subtitle {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
        form {{
            background: #1e1e1e;
            border: 1px solid #333;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 28px;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
        }}
        input, select {{
            background: #2a2a2a;
            border: 1px solid #444;
            color: #eee;
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 13px;
        }}
        input[name="query"] {{ flex: 1; min-width: 220px; }}
        button {{
            background: #4fc3f7;
            color: #000;
            border: none;
            padding: 8px 20px;
            border-radius: 6px;
            font-weight: 600;
            cursor: pointer;
            font-size: 13px;
        }}
        button:hover {{ background: #81d4fa; }}
        .results {{ display: flex; flex-direction: column; gap: 14px; }}
        .meta {{ color: #888; font-size: 12px; margin-bottom: 16px; }}
        .label-tag {{
            display: inline-block;
            background: #2a2a2a;
            border: 1px solid #444;
            color: #aaa;
            padding: 2px 10px;
            border-radius: 10px;
            font-size: 11px;
            margin-right: 4px;
        }}
        details summary::-webkit-details-marker {{ display: none; }}
    </style>
</head>
<body>
    <h1>&#127909; VMS AI Search</h1>
    <p class="subtitle">Search persons and objects across camera footage by description</p>

    <form method="get" action="/search-visual">
        <input type="text" name="query" value="{query}"
               placeholder="e.g. person in dark clothing"/>

        <select name="label_filter">
            {label_options}
        </select>

        <input type="number" name="top_k" value="{top_k}"
               min="1" max="100" style="width:70px" title="Max results before grouping"/>

        <input type="number" name="min_similarity" value="{min_similarity}"
               min="0" max="1" step="0.01" style="width:90px" title="Min similarity"/>

        <input type="text" name="start_time" value="{start_time or ''}"
               placeholder="start YYYY-MM-DD HH:MM:SS" style="width:210px"/>

        <input type="text" name="end_time" value="{end_time or ''}"
               placeholder="end YYYY-MM-DD HH:MM:SS" style="width:210px"/>

        <button type="submit">Search</button>
    </form>

    <div class="meta">
        Query: <b style="color:#eee">"{query}"</b> &nbsp;|&nbsp;
        Filter: <b style="color:#eee">{label_filter}</b> &nbsp;|&nbsp;
        Objects in index:
        {"".join(f'<span class="label-tag">{l}</span>' for l in available_labels)}
        &nbsp;|&nbsp;
        {len(grouped)} unique track(s) found
    </div>

    <div class="results">
        {cards}
        {no_results}
    </div>
</body>
</html>"""

    return HTMLResponse(content=html)

@app.post("/clear-index")
def clear_index():
    store.index = faiss.IndexFlatIP(512)
    store.metadata = []
    store.save()
    return {"status": "index cleared", "total_entries": 0}