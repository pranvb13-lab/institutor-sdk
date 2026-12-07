import os
import re
import requests
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, HTMLResponse
from pydantic import BaseModel, Field
from graph_engine import tutor_graph, MEDIA_DIR

app = FastAPI(title="Institutor Plug-and-Play SDK", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PARTNERS = {
    "pk_live_demo_001": {"name": "Partner LMS Demo"},
    "pk_live_creator_002": {"name": "Creator Academy"},
}

class ExplainRequest(BaseModel):
    question: str = Field(default="Explain the uploaded problem", max_length=300)
    image_b64: str = Field(default="")
    context: str = Field(default="", max_length=500)
    theme: str = Field(default="#2563eb", max_length=20)
    webhook_url: str = Field(default="", max_length=300)

class ClarifyRequest(BaseModel):
    original_question: str = Field(..., min_length=2, max_length=300)
    follow_up: str = Field(..., min_length=2, max_length=250)
    theme: str = Field(default="#2563eb", max_length=20)

def check_key(x_api_key: str):
    if x_api_key not in PARTNERS:
        raise HTTPException(status_code=401, detail="Invalid Partner API Key.")

@app.post("/v1/explain")
def explain(payload: ExplainRequest, request: Request, x_api_key: str = Header(default="pk_live_demo_001")):
    check_key(x_api_key)
    result = tutor_graph.invoke({
        "mode": "lesson",
        "question": re.sub(r"<[^>]*>", "", payload.question),
        "image_b64": payload.image_b64,
        "follow_up": "",
        "context": payload.context,
        "theme": payload.theme,
        "is_safe": True,
        "error": "",
        "scenes": [],
        "video_filename": ""
    })
    if not result["is_safe"]:
        raise HTTPException(status_code=400, detail=result["error"])

    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    video_url = f"{base}/v1/media/{result['video_filename']}"

    if payload.webhook_url.startswith("http"):
        try:
            requests.post(payload.webhook_url, json={"event": "lesson.generated", "question": payload.question, "video_url": video_url}, timeout=3)
        except Exception:
            pass

    return {"video_url": video_url, "scenes": result["scenes"]}

@app.post("/v1/clarify")
def clarify(payload: ClarifyRequest, request: Request, x_api_key: str = Header(default="pk_live_demo_001")):
    check_key(x_api_key)
    result = tutor_graph.invoke({
        "mode": "clarify",
        "question": re.sub(r"<[^>]*>", "", payload.original_question),
        "image_b64": "",
        "follow_up": re.sub(r"<[^>]*>", "", payload.follow_up),
        "context": "",
        "theme": payload.theme,
        "is_safe": True,
        "error": "",
        "scenes": [],
        "video_filename": ""
    })
    if not result["is_safe"]:
        raise HTTPException(status_code=400, detail=result["error"])

    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    return {"video_url": f"{base}/v1/media/{result['video_filename']}"}

@app.get("/v1/media/{filename}")
def get_media(filename: str):
    if not re.match(r"^(lesson|clarify)_[a-f0-9]{10}\.mp4$", filename):
        raise HTTPException(status_code=403, detail="Invalid media ID.")
    path = os.path.join(MEDIA_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Media not found.")
    return FileResponse(path, media_type="video/mp4")

@app.get("/embed.js")
def serve_sdk():
    js = """
(function () {
  const scriptTag = document.currentScript;
  const apiBase = new URL(scriptTag.src).origin;
  const host = document.getElementById("institutor-widget");
  if (!host) return;

  const apiKey = host.getAttribute("data-api-key") || "pk_live_demo_001";
  const theme = host.getAttribute("data-theme") || "#2563eb";
  const context = host.getAttribute("data-context") || "";
  const webhook = host.getAttribute("data-webhook") || "";

  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `
    <style>
      :host { display: block; font-family: system-ui, sans-serif; }
      .card { background: #0f172a; color: #f8fafc; border-radius: 14px; padding: 20px; border: 1px solid #334155; max-width: 640px; }
      .top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
      .badge { background: ${theme}22; color: ${theme}; border: 1px solid ${theme}; padding: 3px 10px; border-radius: 99px; font-size: 12px; font-weight: 700; }
      .row { display: flex; gap: 8px; flex-wrap: wrap; }
      input[type="text"] { flex: 1; min-width: 200px; padding: 11px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #fff; font-size: 14px; }
      .file-label { background: #1e293b; border: 1px dashed #475569; color: #cbd5e1; padding: 10px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; display: inline-flex; align-items: center; }
      button { background: ${theme}; color: #fff; border: none; padding: 11px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; }
      button:disabled { opacity: 0.6; }
      .msg { font-size: 13px; color: #38bdf8; margin-top: 10px; }
      .err { font-size: 13px; color: #f87171; margin-top: 10px; }
      video { width: 100%; border-radius: 10px; margin-top: 14px; background: #000; display: none; }
      .clarify { display: none; margin-top: 12px; padding: 14px; background: #1e293b; border-left: 4px solid ${theme}; border-radius: 8px; }
    </style>
    <div class="card">
      <div class="top"><strong>Institutor AI Video Tutor</strong><span class="badge">Multimodal SDK</span></div>
      <div class="row">
        <input type="text" id="q" placeholder="Type a question or upload a problem photo..." />
        <label class="file-label">Photo<input type="file" id="img" accept="image/*" style="display:none;" /></label>
        <button id="go">Explain</button>
      </div>
      <div id="msg" class="msg"></div>
      <video id="vid" controls></video>
      <div id="cbox" class="clarify">
        <div style="font-size:13px;font-weight:700;margin-bottom:8px;">Video Paused — Stuck on this step? Ask a follow-up:</div>
        <div class="row">
          <input type="text" id="cq" placeholder="Ask a quick clarification..." />
          <button id="cgo">Clarify</button>
        </div>
        <video id="cvid" controls></video>
      </div>
    </div>
  `;

  const q = shadow.getElementById("q"), imgInput = shadow.getElementById("img"), go = shadow.getElementById("go");
  const msg = shadow.getElementById("msg"), vid = shadow.getElementById("vid"), cbox = shadow.getElementById("cbox");
  const cq = shadow.getElementById("cq"), cgo = shadow.getElementById("cgo"), cvid = shadow.getElementById("cvid");
  let lastQ = "", imageB64 = "";

  imgInput.onchange = () => {
    const file = imgInput.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => { imageB64 = reader.result; msg.innerText = `Attached photo: ${file.name}`; };
    reader.readAsDataURL(file);
  };

  go.onclick = async () => {
    const questionText = q.value.trim() || (imageB64 ? "Solve the problem in this image step-by-step" : "");
    if (!questionText) return;
    lastQ = questionText;
    go.disabled = true; msg.className = "msg"; msg.innerText = "Running LangGraph + Gemini + Neural Voice...";
    vid.style.display = "none"; cbox.style.display = "none";
    try {
      const r = await fetch(`${apiBase}/v1/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-api-key": apiKey },
        body: JSON.stringify({ question: lastQ, image_b64: imageB64, context, theme, webhook_url: webhook })
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Failed");
      vid.src = d.video_url; vid.style.display = "block";
      msg.innerText = "Ready! Pause anytime during playback to ask a follow-up.";
      vid.play();
    } catch (e) { msg.className = "err"; msg.innerText = e.message; }
    finally { go.disabled = false; }
  };

  vid.addEventListener("pause", () => {
    if (!vid.ended && vid.currentTime > 0.5) cbox.style.display = "block";
  });

  cgo.onclick = async () => {
    if (!cq.value.trim()) return;
    cgo.disabled = true; msg.className = "msg"; msg.innerText = "Generating step clarification...";
    try {
      const r = await fetch(`${apiBase}/v1/clarify`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-api-key": apiKey },
        body: JSON.stringify({ original_question: lastQ, follow_up: cq.value.trim(), theme })
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Failed");
      cvid.src = d.video_url; cvid.style.display = "block";
      msg.innerText = "Clarification ready!"; cvid.play();
    } catch (e) { msg.className = "err"; msg.innerText = e.message; }
    finally { cgo.disabled = false; }
  };
})();
    """
    return Response(content=js, media_type="application/javascript")

@app.get("/", response_class=HTMLResponse)
def live_partner_demo(request: Request):
    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    return f"""<!DOCTYPE html>
<html>
<head><title>Institutor SDK — Live Partner LMS Integration Demo</title></head>
<body style="font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:20px;background:#f8fafc;color:#0f172a;">
  <div style="background:#1e293b;color:#fff;padding:14px 20px;border-radius:10px;margin-bottom:20px;">
    <strong>Partner LMS Demo</strong> &nbsp;|&nbsp; Live Render Deployment (LangGraph + Gemini + Edge-TTS)
  </div>
  <h2>Lesson: Interactive Partner Integration Demo — Ask Any Subject</h2>
  <p>Any LMS, Notion site, or creator page can embed this tutor using the 2-line snippet below:</p>
  <pre style="background:#0f172a;color:#38bdf8;padding:14px;border-radius:8px;overflow-x:auto;">&lt;div id="institutor-widget" data-api-key="pk_live_demo_001" data-theme="#2563eb"&gt;&lt;/div&gt;
&lt;script src="{base}/embed.js" async&gt;&lt;/script&gt;</pre>
  <div id="institutor-widget" data-api-key="pk_live_demo_001" data-theme="#2563eb" data-context="Algebra &amp; Calculus 101"></div>
  <script src="{base}/embed.js" async></script>
</body>
</html>"""


