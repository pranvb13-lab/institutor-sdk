import os
import io
import json
import time
import uuid
import base64
import textwrap
import numpy as np
from typing import TypedDict, List
from PIL import Image, ImageDraw, ImageFont
from gtts import gTTS
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, END

try:
    import cairosvg
    HAS_CAIRO = True
except Exception:
    HAS_CAIRO = False

MEDIA_DIR = os.path.join(os.getcwd(), "generated_media")
os.makedirs(MEDIA_DIR, exist_ok=True)

PROHIBITED = ["nsfw", "violence", "exploit", "hack", "gore", "kill", "suicide", "weapon"]

class TutorState(TypedDict):
    mode: str
    question: str
    image_b64: str
    follow_up: str
    context: str
    theme: str
    is_safe: bool
    error: str
    scenes: List[dict]
    video_filename: str

def _safe_rgb(color_str: str) -> tuple:
    if not color_str:
        return (37, 99, 235)
    c = str(color_str).strip()
    if c.startswith("#") and len(c) >= 7:
        try:
            return tuple(int(c[i:i+2], 16) for i in (1, 3, 5))
        except ValueError:
            return (37, 99, 235)
    return (37, 99, 235)

def _extract_scenes(parsed) -> List[dict]:
    """Safely extracts scenes including custom SVG diagram code from Gemini."""
    raw_list = []
    if isinstance(parsed, list):
        raw_list = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("scenes"), list):
            raw_list = parsed["scenes"]
        else:
            for val in parsed.values():
                if isinstance(val, list) and len(val) > 0:
                    raw_list = val
                    break

    clean_scenes = []
    for idx, item in enumerate(raw_list):
        if isinstance(item, dict):
            spoken = str(item.get("spoken_audio") or item.get("audio") or item.get("narration") or "").strip()
            visual = str(item.get("visual_text") or item.get("visual") or spoken).strip()
            title = str(item.get("title") or f"Step {idx + 1}").strip()
            svg_code = str(item.get("svg_diagram") or item.get("svg") or "").strip()
            if spoken:
                clean_scenes.append({
                    "title": title,
                    "visual_text": visual,
                    "spoken_audio": spoken,
                    "svg_diagram": svg_code
                })
    return clean_scenes

def _draw_tutor_avatar(draw: ImageDraw.ImageDraw, x: int, y: int, accent_rgb: tuple, step_idx: int):
    """Draws an illustrated AI Tutor Avatar with subtle expression shifts per step."""
    draw.rounded_rectangle([x, y, x + 150, y + 190], radius=18, fill=(30, 41, 59), outline=accent_rgb, width=2)
    cx, cy = x + 75, y + 72
    draw.pieslice([cx - 52, cy + 32, cx + 52, cy + 125], start=180, end=360, fill=accent_rgb)
    draw.rectangle([cx - 10, cy + 20, cx + 10, cy + 42], fill=(241, 194, 155))
    draw.ellipse([cx - 32, cy - 34, cx + 32, cy + 30], fill=(253, 214, 181))
    draw.pieslice([cx - 34, cy - 38, cx + 34, cy + 8], start=180, end=360, fill=(30, 27, 75))
    draw.rectangle([cx - 22, cy - 10, cx - 4, cy + 4], outline=(15, 23, 42), width=2)
    draw.rectangle([cx + 4, cy - 10, cx + 22, cy + 4], outline=(15, 23, 42), width=2)
    draw.line([cx - 4, cy - 4, cx + 4, cy - 4], fill=(15, 23, 42), width=2)
    draw.ellipse([cx - 15, cy - 5, cx - 10, cy], fill=(15, 23, 42))
    draw.ellipse([cx + 10, cy - 5, cx + 15, cy], fill=(15, 23, 42))
    if step_idx % 2 == 0:
        draw.ellipse([cx - 8, cy + 10, cx + 8, cy + 20], fill=(190, 24, 93))
    else:
        draw.arc([cx - 10, cy + 6, cx + 10, cy + 18], start=0, end=180, fill=(15, 23, 42), width=2)

def _render_svg_panel(svg_code: str, width: int, height: int, accent_hex: str) -> Image.Image:
    """Converts Gemini's custom SVG diagram into a PIL Image, or draws a clean fallback graphic."""
    panel = Image.new("RGB", (width, height), color=(23, 33, 52))
    if HAS_CAIRO and "<svg" in svg_code:
        try:
            start = svg_code.find("<svg")
            end = svg_code.rfind("</svg>") + 6
            clean_svg = svg_code[start:end]
            png_bytes = cairosvg.svg2png(bytestring=clean_svg.encode("utf-8"), output_width=width, output_height=height)
            svg_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            panel.paste(svg_img, (0, 0), svg_img)
            return panel
        except Exception:
            pass

    d = ImageDraw.Draw(panel)
    rgb = _safe_rgb(accent_hex)
    d.rounded_rectangle([20, 70, 120, 170], radius=12, fill=rgb)
    d.line([125, 120, 165, 120], fill=(148, 163, 184), width=4)
    d.polygon([(165, 112), (180, 120), (165, 128)], fill=(148, 163, 184))
    d.rounded_rectangle([185, 70, 285, 170], radius=12, fill=(59, 130, 246))
    d.line([290, 120, 330, 120], fill=(148, 163, 184), width=4)
    d.polygon([(330, 112), (345, 120), (330, 128)], fill=(148, 163, 184))
    d.rounded_rectangle([350, 70, 420, 170], radius=12, fill=(16, 185, 129))
    return panel

def safety_guard_node(state: TutorState) -> TutorState:
    text = f"{state.get('question', '')} {state.get('follow_up', '')}".lower()
    if any(w in text for w in PROHIBITED):
        return {**state, "is_safe": False, "error": "Blocked by Institutor Educational Safety Guardrails."}
    return {**state, "is_safe": True, "error": ""}

def script_planner_node(state: TutorState) -> TutorState:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {**state, "is_safe": False, "error": "GEMINI_API_KEY is missing in Render Environment Variables."}

    svg_instructions = (
        "For EACH scene, generate a clean, colorful 440x240 SVG illustration (`svg_diagram`) with viewBox='0 0 440 240' "
        "using dark background '#172134' and bright vector shapes, arrows, labels, and icons illustrating that exact step."
    )

    if state["mode"] == "clarify":
        prompt = (
            f"You are a visual AI tutor. A student paused a video on '{state['question']}' and asked: '{state['follow_up']}'. "
            f"{svg_instructions} "
            'Return ONLY valid JSON: {"scenes":[{"title":"Quick Clarification","visual_text":"Direct takeaway (max 14 words)","spoken_audio":"Clear 2-sentence explanation.","svg_diagram":"<svg viewBox=\'0 0 440 240\' xmlns=\'http://w3.org\'>...</svg>"}]}'
        )
    else:
        prompt = (
            f"You are a visual AI tutor. Teach step-by-step: '{state['question']}'. Context: '{state['context']}'. "
            f"{svg_instructions} "
            "Return ONLY valid JSON with 3 visual teaching steps: "
            '{"scenes":['
            '{"title":"Step 1: Design & Materials","visual_text":"Concise takeaway (max 14 words)","spoken_audio":"Clear 2-sentence narration.","svg_diagram":"<svg viewBox=\'0 0 440 240\' xmlns=\'http://w3.org\'>...</svg>"},'
            '{"title":"Step 2: Core Process","visual_text":"Concise takeaway (max 14 words)","spoken_audio":"Clear 2-sentence narration.","svg_diagram":"<svg viewBox=\'0 0 440 240\' xmlns=\'http://w3.org\'>...</svg>"},'
            '{"title":"Step 3: Final Assembly","visual_text":"Concise takeaway (max 14 words)","spoken_audio":"Clear 2-sentence narration.","svg_diagram":"<svg viewBox=\'0 0 440 240\' xmlns=\'http://w3.org\'>...</svg>"}]}'
        )

    client = genai.Client(api_key=api_key)
    contents = [prompt]
    if state.get("image_b64") and "," in state["image_b64"]:
        header, b64_data = state["image_b64"].split(",", 1)
        mime = header.split(":")[1].split(";")[0]
        contents.append(types.Part.from_bytes(data=base64.b64decode(b64_data), mime_type=mime))

    candidate_models = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if "flash" in name and "image" not in name and "audio" not in name and "tts" not in name:
                candidate_models.append(name)
    except Exception:
        pass

    for fallback in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash"]:
        if fallback not in candidate_models:
            candidate_models.append(fallback)

    last_error = ""
    for model_name in candidate_models:
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.35)
            )
            parsed = json.loads(res.text)
            scenes = _extract_scenes(parsed)
            if scenes:
                return {**state, "scenes": scenes}
        except Exception as e:
            last_error = f"{model_name}: {str(e)}"
            time.sleep(1)

    return {**state, "is_safe": False, "error": f"All models busy. Last error: {last_error}"}

def video_renderer_node(state: TutorState) -> TutorState:
    scenes = state.get("scenes", [])
    if not scenes:
        return {**state, "is_safe": False, "error": "No scenes generated to render."}

    prefix = "clarify" if state["mode"] == "clarify" else "lesson"
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.mp4"
    output_path = os.path.join(MEDIA_DIR, filename)
    theme_hex = state.get("theme", "#2563eb")
    accent_rgb = _safe_rgb(theme_hex)

    clips, temp_audio = [], []
    try:
        for idx, scene in enumerate(scenes):
            audio_path = f"{output_path}_{idx}.mp3"
            temp_audio.append(audio_path)

            tts = gTTS(text=scene["spoken_audio"], lang="en")
            tts.save(audio_path)
            audio_clip = AudioFileClip(audio_path)

            # 854x480 Visual Canvas: Left = AI Tutor Avatar + Key Notes | Right = Custom SVG Diagram
            img = Image.new("RGB", (854, 480), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, 854, 8], fill=accent_rgb)

            try:
                badge_font = ImageFont.load_default(size=14)
                title_font = ImageFont.load_default(size=24)
                body_font = ImageFont.load_default(size=18)
            except TypeError:
                badge_font = title_font = body_font = ImageFont.load_default()

            # Top header bar
            draw.text((30, 24), f"INSTITUTOR VISUAL TUTOR  •  STEP {idx + 1}/{len(scenes)}", fill=accent_rgb, font=badge_font)
            draw.text((30, 48), scene["title"][:52], fill=(248, 250, 252), font=title_font)

            # Left column: Illustrated AI Tutor Avatar + Summary Card
            _draw_tutor_avatar(draw, 30, 95, accent_rgb, idx)
            draw.rounded_rectangle([30, 300, 355, 450], radius=14, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
            y = 315
            for line in textwrap.wrap(scene["visual_text"], width=30)[:5]:
                draw.text((46, y), line, fill=(226, 232, 240), font=body_font)
                y += 24

            # Right column: Custom AI-Generated SVG Diagram
            svg_panel = _render_svg_panel(scene.get("svg_diagram", ""), 440, 240, theme_hex)
            draw.rounded_rectangle([380, 95, 828, 343], radius=14, fill=(23, 33, 52), outline=accent_rgb, width=2)
            img.paste(svg_panel, (384, 99))

            # Progress bar at bottom
            progress_w = int(854 * ((idx + 1) / len(scenes)))
            draw.rectangle([0, 472, progress_w, 480], fill=accent_rgb)

            clip = ImageClip(np.array(img)).set_duration(audio_clip.duration).set_audio(audio_clip)
            clips.append(clip)

        final = concatenate_videoclips(clips, method="compose")
        final.write_videofile(output_path, fps=15, codec="libx264", audio_codec="aac", preset="ultrafast", logger=None)
    except Exception as e:
        return {**state, "is_safe": False, "error": f"Video Render Error: {str(e)}"}
    finally:
        for c in clips:
            try:
                c.close()
            except Exception:
                pass
        for f in temp_audio:
            if os.path.exists(f):
                os.remove(f)

    return {**state, "video_filename": filename}

workflow = StateGraph(TutorState)
workflow.add_node("safety_guard", safety_guard_node)
workflow.add_node("script_planner", script_planner_node)
workflow.add_node("video_renderer", video_renderer_node)

workflow.set_entry_point("safety_guard")
workflow.add_conditional_edges("safety_guard", lambda s: "script_planner" if s["is_safe"] else END)
workflow.add_conditional_edges("script_planner", lambda s: "video_renderer" if s["is_safe"] else END)
workflow.add_edge("video_renderer", END)

tutor_graph = workflow.compile()
