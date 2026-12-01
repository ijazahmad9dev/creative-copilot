"""Video ingestion: Gemini reads the video natively (File API) and returns structured, timestamped
moments. Each moment becomes a chunk whose citation locator is a timestamp range, so the rest of
the pipeline (embedding, hybrid retrieval, citations) is identical to documents.

Why not transcription + frame sampling? One model call sees audio and visuals together, which is
what ad analysis needs (on-screen text, product shots, the opening hook), and it avoids ffmpeg and
a second model in the stack. Trade-off: timestamps come from the model, so they are approximate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from ..config import cfg
from ..tracing import Tracer
from .chunking import Chunk
from .extract import ExtractionError


class Moment(BaseModel):
    start_s: int = Field(description="Start time in whole seconds from the beginning of the video")
    end_s: int = Field(description="End time in whole seconds")
    description: str = Field(description="What is shown and happening in this moment")
    spoken_text: str = Field(description="Verbatim speech in this moment, or empty string if none")
    on_screen_text: str = Field(description="Text overlays/captions visible, or empty string if none")


class VideoAnalysis(BaseModel):
    duration_s: int = Field(description="Total video duration in seconds")
    summary: str = Field(description="3-5 sentence summary of the whole video")
    opening_hook: str = Field(description="What is shown AND said in the first ~3 seconds (the hook)")
    moments: list[Moment] = Field(description="5-12 key moments in chronological order covering the whole video")


PROMPT = (
    "You are analysing a video advertisement for a marketing team. Watch the whole video (audio and visuals) "
    "and return the requested JSON. Use whole-second timestamps measured from the start of the video. "
    "Transcribe speech verbatim. Be factual: only describe what is actually in the video."
)


def fmt_ts(seconds: int) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def analysis_to_chunks(a: VideoAnalysis, filename: str) -> list[Chunk]:
    first_end = a.moments[0].end_s if a.moments else 3
    chunks = [
        Chunk(f"Video overview of {filename} (duration {a.duration_s}s). Summary: {a.summary}", "whole video"),
        Chunk(f"Opening hook of {filename} (first seconds): {a.opening_hook}", f"{fmt_ts(0)}-{fmt_ts(min(first_end, 5))}"),
    ]
    for m in a.moments:
        parts = [f"Video moment {fmt_ts(m.start_s)}-{fmt_ts(m.end_s)}: {m.description}"]
        if m.spoken_text.strip():
            parts.append(f'Spoken: "{m.spoken_text.strip()}"')
        if m.on_screen_text.strip():
            parts.append(f"On-screen text: {m.on_screen_text.strip()}")
        chunks.append(Chunk(" ".join(parts), f"{fmt_ts(m.start_s)}-{fmt_ts(m.end_s)}"))
    return chunks


def analyze_video(path: Path, filename: str, tracer: Tracer, parent_id: str,
                  progress=lambda stage, pct: None) -> list[Chunk]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg().google_api_key)
    progress("uploading video to Gemini", 10)
    with tracer.span("step", "gemini_file_upload", parent_id=parent_id, input={"filename": filename}) as sp:
        f = client.files.upload(file=str(path))
        deadline = time.time() + 300
        while getattr(f.state, "name", str(f.state)) == "PROCESSING":
            if time.time() > deadline:
                raise ExtractionError("Timed out waiting for Gemini to process the video.")
            time.sleep(2)
            f = client.files.get(name=f.name)
        if getattr(f.state, "name", str(f.state)) != "ACTIVE":
            raise ExtractionError("Gemini could not process this video file.")
        sp.set_output({"file": f.name})
    try:
        progress("analysing video", 35)
        with tracer.span("llm", "video_analysis", parent_id=parent_id, model=cfg().video_model,
                         input={"prompt": PROMPT, "file": filename}) as sp:
            resp = client.models.generate_content(
                model=cfg().video_model, contents=[f, PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   response_schema=VideoAnalysis, temperature=0))
            um = resp.usage_metadata
            if um:
                sp.set_usage(um.prompt_token_count or 0,
                             (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0))
            analysis = resp.parsed if isinstance(resp.parsed, VideoAnalysis) else VideoAnalysis(**json.loads(resp.text))
            sp.set_output(analysis.model_dump())
    finally:
        try:
            client.files.delete(name=f.name)
        except Exception:  # best effort cleanup; Gemini expires files after 48h anyway
            pass
    if not analysis.moments:
        raise ExtractionError("The model returned no moments for this video.")
    return analysis_to_chunks(analysis, filename)
