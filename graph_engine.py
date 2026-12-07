import os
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
    """Safely extracts a list of valid scenes regardless of how Gemini nests the JSON."""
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
            spoken = str(item.get("spoken_audio") or item.get("audio") or item.get("narration") or item.get("text") or "").strip()
            visual = str(item.get("visual_text") or item.get("visual") or item.get("summary") or spoken).strip()
            title = str(item.get("title") or f"Step {idx + 1}").strip()
            if spoken:
                clean_scenes.append({"title": title, "visual_text": visual, "spoken_audio": spoken})
    return clean_scenes

def safety_guard_node(state: TutorState) -> TutorState:
    text = f"{state.get('question', '')} {state.get('follow_up', '')}".lower()
    if any(w in text for w in PROHIBITED):
        return {**state, "is_safe": False, "error": "Blocked by Institutor Educational Safety Guardrails."}
    return {**state, "is_safe": True, "error": ""}

def script_planner_node(state: TutorState) -> TutorState:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {**state, "is_safe": False, "error": "GEMINI_API_KEY is missing in Render Environment Variables."}

    if state["mode"] == "clarify":
        prompt = (
            f"You are an expert tutor. A student paused a video explaining '{state['question']}' and asked: '{state['follow_up']}'. "
            "Give a direct, concrete answer with specific examples. "
            'Return ONLY valid JSON: {"scenes":[{"title":"Clarification","visual_text":"Direct takeaway (max 15 words)","spoken_audio":"Clear 2-sentence explanation answering the follow-up."}]}'
        )
    else:
        prompt = (
            f"You are an expert tutor. Teach the exact answer to: '{state['question']}'. "
            f"Context: '{state['context']}'. Be specific, concrete, and educational. "
            "Return ONLY valid JSON with 3 concrete teaching steps: "
            '{"scenes":['
            '{"title":"Step 1: Core Concept","visual_text":"Exact definition or rule (max 14 words)","spoken_audio":"Clear 2-sentence explanation of the core concept."},'
            '{"title":"Step 2: Worked Example","visual_text":"Concrete example or numbers (max 14 words)","spoken_audio":"Walk through a specific example step by step."},'
            '{"title":"Step 3: Key Takeaway","visual_text":"Exact conclusion (max 14 words)","spoken_audio":"State the final answer clearly."}]}'
        )

    client = genai.Client(api_key=api_key)
    contents = [prompt]
    if state.get("image_b64") and "," in state["image_b64"]:
        header, b64_data = state["image_b64"].split(",", 1)
        mime = header.split(":")[1].split(";")[0]
        contents.append(types.Part.from_bytes(data=base64.b64decode(b64_data), mime_type=mime))

    # Dynamically fetch available Flash models supported on your API key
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
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3)
            )
            parsed = json.loads(res.text)
            scenes = _extract_scenes(parsed)
            if scenes:
                return {**state, "scenes": scenes}
        except Exception as e:
            last_error = f"{model_name}: {str(e)}"
            time.sleep(1)

    return {**state, "is_safe": False, "error": f"Models tried ({', '.join(candidate_models[:4])}). Last error: {last_error}"}

def video_renderer_node(state: TutorState) -> TutorState:
    scenes = state.get("scenes", [])
    if not scenes:
        return {**state, "is_safe": False, "error": "No scenes generated to render."}

    prefix = "clarify" if state["mode"] == "clarify" else "lesson"
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.mp4"
    output_path = os.path.join(MEDIA_DIR, filename)
    accent_rgb = _safe_rgb(state.get("theme", "#2563eb"))

    clips, temp_audio = [], []
    try:
        for idx, scene in enumerate(scenes):
            audio_path = f"{output_path}_{idx}.mp3"
            temp_audio.append(audio_path)

            tts = gTTS(text=scene["spoken_audio"], lang="en")
            tts.save(audio_path)
            audio_clip = AudioFileClip(audio_path)

            img = Image.new("RGB", (854, 480), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, 854, 10], fill=accent_rgb)
            draw.rounded_rectangle([40, 40, 814, 440], radius=18, fill=(30, 41, 59), outline=(51, 65, 85), width=2)

            try:
                badge_font = ImageFont.load_default(size=16)
                title_font = ImageFont.load_default(size=28)
                body_font = ImageFont.load_default(size=22)
            except TypeError:
                badge_font = title_font = body_font = ImageFont.load_default()

            draw.text((75, 68), "INSTITUTOR AI TUTOR", fill=accent_rgb, font=badge_font)
            draw.text((75, 105), scene["title"][:45], fill=(248, 250, 252), font=title_font)

            y = 165
            for line in textwrap.wrap(scene["visual_text"], width=48)[:5]:
                draw.text((75, y), line, fill=(203, 213, 225), font=body_font)
                y += 34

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
