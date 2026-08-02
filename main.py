from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from google import genai
import yt_dlp
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from groq import Groq
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field, model_validator


# -----------------------------------------------------------------------------
# Simple configuration
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = BASE_DIR / "uploads"
TEMP_DOWNLOAD_DIR = BASE_DIR / "temp_downloads"

OUTPUTS_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
TEMP_DOWNLOAD_DIR.mkdir(exist_ok=True)

# In-memory job tracker for now. Later this can be replaced with Redis or a DB.
JOB_STATUS: dict[str, dict] = {}
UPLOADED_SOURCES: dict[str, str] = {}
WHISPER_MODEL: WhisperModel | None = None
GEMINI_API_KEY: str | None = None
GEMINI_CLIENT: genai.Client | None = None
GROQ_API_KEY: str | None = None
GROQ_MODEL: str = "llama-3.3-70b-versatile"
GROQ_CLIENT: Groq | None = None

# A small thread pool so /process returns immediately and work continues in the background.
THREAD_POOL = ThreadPoolExecutor(max_workers=4)


class GeminiRetryableError(RuntimeError):
    """Raised when Gemini exhausted retryable failures and provider fallback is allowed."""

# -----------------------------------------------------------------------------
# API models
# -----------------------------------------------------------------------------
class ClipRequest(BaseModel):
    start_seconds: float = Field(..., ge=0)
    end_seconds: float = Field(..., gt=0)
    quality: Literal["480p", "720p", "1080p", "best"] | None = None
    add_subtitles: bool = False

    @model_validator(mode="after")
    def validate_clip_order(self):
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class ProcessRequest(BaseModel):
    source_url: str | None = None
    source_type: Literal["youtube", "upload"]
    source_id: str | None = None
    quality: Literal["480p", "720p", "1080p", "best"] = "720p"
    add_subtitles: bool = False
    clips: list[ClipRequest]


class VideoInfoRequest(BaseModel):
    source_url: str


class SuggestClipsRequest(BaseModel):
    source_url: str | None = None
    source_id: str | None = None

    @model_validator(mode="after")
    def validate_source_selector(self):
        if bool(self.source_url) == bool(self.source_id):
            raise ValueError("Provide exactly one of source_url or source_id")
        return self


# -----------------------------------------------------------------------------
# FastAPI application
# -----------------------------------------------------------------------------
app = FastAPI(title="ClipForge Worker Service")

# Allow local frontend development ports to hit this API.
origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:3002",
    "http://localhost:3003",
    "http://localhost:3004",
    "http://localhost:3005",
    "http://localhost:3006",
    "http://localhost:3007",
    "http://localhost:3008",
    "http://localhost:3009",
    "http://localhost:3010",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Expose generated clip files to the frontend as static downloads.
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


@app.on_event("startup")
def startup_event() -> None:
    """Load environment configuration and the Whisper transcription model once at startup."""
    global WHISPER_MODEL, GEMINI_API_KEY, GEMINI_CLIENT, GROQ_API_KEY, GROQ_MODEL, GROQ_CLIENT

    load_dotenv()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    masked_key = "NONE"
    if GEMINI_API_KEY:
        masked_key = f"{GEMINI_API_KEY[:4]}...{GEMINI_API_KEY[-4:]}"
        GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    print(f"GEMINI_API_KEY loaded: {GEMINI_API_KEY is not None}, masked={masked_key}")

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", GROQ_MODEL)
    masked_groq_key = "NONE"
    if GROQ_API_KEY:
        masked_groq_key = f"{GROQ_API_KEY[:4]}...{GROQ_API_KEY[-4:]}"
        GROQ_CLIENT = Groq(api_key=GROQ_API_KEY)
    print(f"GROQ_API_KEY loaded: {GROQ_API_KEY is not None}, masked={masked_groq_key}")

    if WHISPER_MODEL is None:
        WHISPER_MODEL = WhisperModel("small", device="cpu", compute_type="int8")


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def _build_download_url(file_name: str) -> str:
    """Return a URL that the frontend can fetch directly."""
    return f"http://localhost:8000/outputs/{file_name}"


def _cleanup_directory(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(exist_ok=True)


def _update_status(
    job_id: str,
    status_value: str,
    download_urls: list[str] | None = None,
    suggestions: list[dict[str, Any]] | None = None,
) -> None:
    current = JOB_STATUS[job_id]
    current["status"] = status_value
    if download_urls is not None:
        current["download_urls"] = download_urls
    if suggestions is not None:
        current["suggestions"] = suggestions


def _get_youtube_format_selector(quality: Literal["480p", "720p", "1080p", "best"]) -> str:
    """Return a yt-dlp format selector that prefers the requested quality."""
    if quality == "best":
        return "best"

    height_map = {
        "480p": 480,
        "720p": 720,
        "1080p": 1080,
    }
    max_height = height_map[quality]
    return f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]"


def _run_ffmpeg_clip(source_path: str, start_seconds: float, end_seconds: float, output_path: str) -> None:
    """
    Trim exactly the requested section from a video file using hybrid two-stage seeking
    to maintain audio/video sync and avoid silence gaps at the start.

    Hybrid seeking strategy:
    1. Coarse seek BEFORE -i: seek to ~2 seconds earlier than requested start (clamped to 0)
       - Fast, keyframe-aligned, avoids reading entire file
    2. Fine trim with filters from the coarse-seeked input
       - Precise, audio-stream-aware, resets timestamps to zero
    3. Duration: use the requested duration from the actual start point
    4. Codec: re-encode the trimmed streams so ffmpeg does not preserve padded packets
    """
    duration = end_seconds - start_seconds
    
    # Coarse seek: go back up to 2 seconds before requested start (clamped to 0)
    coarse_start = max(0.0, start_seconds - 2.0)
    # Fine offset: the remaining seek needed after coarse seek
    fine_offset = start_seconds - coarse_start

    trim_filter = (
        f"[0:v]trim=start={fine_offset}:duration={duration},setpts=PTS-STARTPTS[v];"
        f"[0:a]atrim=start={fine_offset}:duration={duration},asetpts=PTS-STARTPTS[a]"
    )

    command = [
        "ffmpeg",
        "-y",
        "-ss",
        str(coarse_start),  # Coarse seek before input
        "-i",
        source_path,
        "-filter_complex",
        trim_filter,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        output_path,
    ]

    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed for clip range {start_seconds} -> {end_seconds}") from exc


def _format_srt_timestamp(seconds: float) -> str:
    total_milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _write_srt_from_segments(segments, captions_path: Path) -> None:
    """Convert Whisper segments into a simple SRT file."""
    with captions_path.open("w", encoding="utf-8") as caption_file:
        for index, segment in enumerate(segments, start=1):
            text = segment.text.strip()
            if not text:
                continue

            start = _format_srt_timestamp(segment.start)
            end = _format_srt_timestamp(segment.end)
            caption_file.write(f"{index}\n{start} --> {end}\n{text}\n\n")


def _transcribe_full_video(source_path: str) -> list[dict[str, Any]]:
    """Return the full video transcript as timestamped segments for Gemini analysis."""
    if WHISPER_MODEL is None:
        raise RuntimeError("Whisper model is not initialized")

    segments, _ = WHISPER_MODEL.transcribe(source_path, beam_size=1)
    segment_list = list(segments)
    if not segment_list:
        raise RuntimeError("Whisper returned no transcript segments")

    return [
        {
            "start_seconds": round(segment.start, 2),
            "end_seconds": round(segment.end, 2),
            "text": segment.text.strip(),
        }
        for segment in segment_list
        if segment.text.strip()
    ]


def _build_gemini_clip_prompt(transcript_segments: list[dict[str, Any]]) -> str:
    transcript_text = "\n".join(
        f"[{segment['start_seconds']:.2f}s -> {segment['end_seconds']:.2f}s] {segment['text']}"
        for segment in transcript_segments
    )

    return (
        "You are a short-form video clipping strategist. "
        "Analyze the full transcript below and identify the 5-8 most engaging, quotable, or newsworthy moments "
        "that would make strong standalone short-form clips. Each suggested clip should be 20-90 seconds long, "
        "should be a clear, self-contained highlight, and should capture a compelling emotional or informational beat. "
        "Return ONLY valid JSON in this exact format: "
        "[{\"start_seconds\": number, \"end_seconds\": number, \"reason\": \"brief explanation\"}] "
        "Do not include markdown, comments, or extra keys.\n\nTranscript:\n"
        f"{transcript_text}"
    )


def _parse_gemini_suggestions(response_text: str) -> list[dict[str, Any]]:
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("Gemini returned a response that is not valid JSON") from exc

    if not isinstance(parsed, list):
        raise ValueError("Gemini response must be a JSON array")

    normalized_suggestions: list[dict[str, Any]] = []
    for index, item in enumerate(parsed, start=1):
        if item is None:
            print(f"Warning: skipping null Gemini suggestion item at index {index}")
            continue
        if not isinstance(item, dict):
            print(f"Warning: skipping non-object Gemini suggestion item at index {index}: {item!r}")
            continue

        start_seconds = item.get("start_seconds")
        end_seconds = item.get("end_seconds")
        reason = item.get("reason")

        if not isinstance(start_seconds, (int, float)) or not isinstance(end_seconds, (int, float)):
            print(f"Warning: skipping invalid Gemini suggestion item at index {index} because start/end times are invalid: {item!r}")
            continue
        if end_seconds <= start_seconds:
            print(f"Warning: skipping invalid Gemini suggestion item at index {index} because end_seconds <= start_seconds: {item!r}")
            continue
        if not isinstance(reason, str) or not reason.strip():
            print(f"Warning: skipping invalid Gemini suggestion item at index {index} because reason is missing or empty: {item!r}")
            continue

        normalized_suggestions.append(
            {
                "start_seconds": float(start_seconds),
                "end_seconds": float(end_seconds),
                "reason": reason.strip(),
            }
        )

    if not normalized_suggestions:
        raise ValueError("Gemini returned no valid suggestion items")

    return normalized_suggestions


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value

    match = re.search(r"\b([1-5][0-9]{2})\b", str(exc))
    if match:
        return int(match.group(1))

    return None


def _is_gemini_retryable_error(exc: Exception) -> bool:
    status_code = _extract_status_code(exc)
    if status_code in {429, 503}:
        return True
    if status_code in {400, 401, 403}:
        return False

    error_text = str(exc).lower()
    transient_markers = (
        "timeout",
        "timed out",
        "temporarily unavailable",
        "connection reset",
        "connection aborted",
        "connection error",
        "network",
    )
    return any(marker in error_text for marker in transient_markers)


def _request_gemini_suggestions(transcript_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not GEMINI_CLIENT:
        raise RuntimeError("Gemini client is not configured")

    prompt = _build_gemini_clip_prompt(transcript_segments)

    models_to_try = ["gemini-2.5-flash", "gemini-flash-latest"]
    max_attempts = 3
    last_exc: Exception | None = None

    for model_index, model_name in enumerate(models_to_try):
        for attempt in range(1, max_attempts + 1):
            try:
                print(f"[Gemini] Attempting model: {model_name} (attempt {attempt}/{max_attempts})")
                print(f"[Gemini] Sending suggestion prompt. Transcript segments: {len(transcript_segments)}")
                response = GEMINI_CLIENT.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                print(f"[Gemini] Successfully used model: {model_name}")
                print(f"[suggestions] Provider handled request: Gemini ({model_name})")
                print("Gemini response object:", type(response), response)

                response_text = getattr(response, "text", None)
                if not response_text and getattr(response, "candidates", None):
                    first_candidate = response.candidates[0]
                    if getattr(first_candidate, "content", None) and getattr(first_candidate.content, "parts", None):
                        response_text = getattr(first_candidate.content.parts[0], "text", None)

                print("Gemini response.text:", repr(response_text))
                if response is None:
                    raise RuntimeError("Gemini returned no response object")
                if response_text is None:
                    raise RuntimeError("Gemini returned a response object with no text")
                if not response_text.strip():
                    raise RuntimeError("Gemini returned an empty response text")
                print("Raw Gemini response text before parsing:", response_text)
                return _parse_gemini_suggestions(response_text)
            except Exception as exc:
                last_exc = exc
                status_code = _extract_status_code(exc)
                has_next_model = model_index < len(models_to_try) - 1
                is_retryable = _is_gemini_retryable_error(exc)

                if status_code == 404 and has_next_model:
                    print(f"[Gemini] Model {model_name} not found (404). Retrying with next model...")
                    break

                if not is_retryable or attempt == max_attempts:
                    print(f"[Gemini] Gemini suggestion request failed with model {model_name}: {exc}")
                    traceback.print_exc()
                    error_message = f"Gemini suggestion request failed with {model_name}: {exc}"
                    if is_retryable:
                        if has_next_model:
                            print(f"[Gemini] Exhausted transient retries for {model_name}. Retrying with next model...")
                            break
                        raise GeminiRetryableError(error_message) from exc
                    raise RuntimeError(error_message) from exc

                delay_seconds = 2 ** (attempt - 1)
                print(f"[Gemini] Transient error from {model_name}; retrying in {delay_seconds}s: {exc}")
                time.sleep(delay_seconds)

    raise GeminiRetryableError(f"Gemini fallback exhausted after trying {', '.join(models_to_try)}: {last_exc}")


def _request_groq_suggestions(transcript_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Request clip suggestions from Groq using the same prompt and parser contract as Gemini."""
    if not GROQ_CLIENT:
        raise RuntimeError("Groq client is not configured")

    prompt = _build_gemini_clip_prompt(transcript_segments)

    response = GROQ_CLIENT.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    response_text = response.choices[0].message.content
    if response_text is None or not response_text.strip():
        raise RuntimeError("Groq returned an empty response text")

    print(f"[suggestions] Provider handled request: Groq ({GROQ_MODEL})")
    return _parse_gemini_suggestions(response_text)


def _request_clip_suggestions(transcript_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        return _request_gemini_suggestions(transcript_segments)
    except GeminiRetryableError as exc:
        if not GROQ_CLIENT:
            raise RuntimeError("Gemini fallback exhausted and Groq is unavailable: GROQ_API_KEY is not configured") from exc
        print(f"[suggestions] Gemini retries exhausted; falling back to Groq: {exc}")
        return _request_groq_suggestions(transcript_segments)


def _generate_subtitles_for_clip(clip_path: str, captions_path: Path) -> None:
    """Transcribe the trimmed clip and write out an SRT subtitles file."""
    if WHISPER_MODEL is None:
        raise RuntimeError("Whisper model is not initialized")

    segments, _ = WHISPER_MODEL.transcribe(clip_path, beam_size=1)
    segment_list = list(segments)
    if not segment_list:
        raise RuntimeError("Whisper returned no subtitle segments")

    _write_srt_from_segments(segment_list, captions_path)


def _burn_subtitles_into_clip(source_path: str, captions_path: Path, output_path: str) -> None:
    """Re-encode the short clip only, burning the generated subtitles into it."""
    force_style = (
        "Fontsize=28,PrimaryColour=&Hffffff,BackColour=&H000000,"
        "BorderStyle=3,Outline=2,Shadow=0,MarginV=24,Alignment=2"
    )

    # Normalize the subtitles path for ffmpeg filter syntax. On Windows, ffmpeg
    # treats the drive-letter colon as a filter separator, so we convert to a
    # forward-slash path and escape the colon as `\:`.
    escaped_captions_path = str(captions_path.as_posix()).replace(":", "\\:")
    filter_string = (
        f"subtitles='{escaped_captions_path}':force_style='{force_style}'"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        source_path,
        "-vf",
        filter_string,
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        output_path,
    ]

    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        error_output = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(
            f"subtitle burn-in failed for clip {source_path}. ffmpeg stderr: {error_output}"
        ) from exc


# -----------------------------------------------------------------------------
# Background processing worker
# -----------------------------------------------------------------------------
def process_job(job_id: str, payload: ProcessRequest) -> None:
    """
    This function runs in the background once /process is called.
    It downloads the source (for YouTube) or reuses an uploaded local file,
    then trims each requested clip into a separate output file.
    """
    try:
        _update_status(job_id, "processing")

        source_path = None

        if payload.source_type == "youtube":
            if not payload.source_url:
                raise ValueError("source_url is required for YouTube sources")

            download_dir = TEMP_DOWNLOAD_DIR / f"job_{job_id}"
            download_dir.mkdir(parents=True, exist_ok=True)

            format_selector = _get_youtube_format_selector(payload.quality)
            ydl_opts = {
                "format": format_selector,
                "outtmpl": str(download_dir / "source_video.%(ext)s"),
                "quiet": True,
                "noplaylist": True,
                "js_runtimes": {"node": {}},
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([payload.source_url])

            downloaded_files = list(download_dir.iterdir())
            if not downloaded_files:
                raise RuntimeError("YouTube download did not produce a file")

            # Pick the first non-directory file. This keeps the example simple.
            source_path = str(next(file for file in downloaded_files if file.is_file()))

        else:
            if not payload.source_id:
                raise ValueError("source_id is required for upload sources")
            if payload.source_id not in UPLOADED_SOURCES:
                raise ValueError(f"Unknown source_id: {payload.source_id}")

            source_path = UPLOADED_SOURCES[payload.source_id]

        if not source_path:
            raise RuntimeError("No valid source file was found")

        output_urls: list[str] = []

        for index, clip in enumerate(payload.clips, start=1):
            output_file = OUTPUTS_DIR / f"{job_id}_clip_{index}.mp4"
            _run_ffmpeg_clip(
                source_path=source_path,
                start_seconds=clip.start_seconds,
                end_seconds=clip.end_seconds,
                output_path=str(output_file),
            )

            if payload.add_subtitles or clip.add_subtitles:
                captions_file = OUTPUTS_DIR / f"{job_id}_clip_{index}.srt"
                subtitled_output_file = OUTPUTS_DIR / f"{job_id}_clip_{index}_subtitled.mp4"

                _generate_subtitles_for_clip(str(output_file), captions_file)
                _burn_subtitles_into_clip(
                    source_path=str(output_file),
                    captions_path=captions_file,
                    output_path=str(subtitled_output_file),
                )
                output_urls.append(_build_download_url(subtitled_output_file.name))
            else:
                output_urls.append(_build_download_url(output_file.name))

        _update_status(job_id, "completed", output_urls)

    except Exception as exc:
        _update_status(job_id, "failed")
        JOB_STATUS[job_id]["error"] = str(exc)


def suggest_clips_job(job_id: str, payload: SuggestClipsRequest) -> None:
    """Background worker that transcribes a full video and asks Gemini for clip suggestions."""
    try:
        _update_status(job_id, "processing")

        if payload.source_url:
            download_dir = TEMP_DOWNLOAD_DIR / f"job_{job_id}"
            download_dir.mkdir(parents=True, exist_ok=True)

            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": str(download_dir / "source_video.%(ext)s"),
                "quiet": True,
                "noplaylist": True,
                "js_runtimes": {"node": {}},
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([payload.source_url])

            downloaded_files = list(download_dir.iterdir())
            if not downloaded_files:
                raise RuntimeError("YouTube download did not produce a file")

            source_path = str(next(file for file in downloaded_files if file.is_file()))
        else:
            if not payload.source_id:
                raise ValueError("source_id is required")
            if payload.source_id not in UPLOADED_SOURCES:
                raise ValueError(f"Unknown source_id: {payload.source_id}")
            source_path = UPLOADED_SOURCES[payload.source_id]

        print(f"[suggest_clips_job] Resolved source_path: {source_path}")
        print(f"[suggest_clips_job] Source file exists: {os.path.exists(source_path)}")

        print("[suggest_clips_job] Starting transcription...")
        transcript_segments = _transcribe_full_video(source_path)
        print(f"[suggest_clips_job] Transcription complete. Segments returned: {len(transcript_segments) if transcript_segments else 0}")
        print(f"[suggest_clips_job] Type of transcript_segments: {type(transcript_segments)}")

        print("[suggest_clips_job] Requesting clip suggestions...")
        suggestions = _request_clip_suggestions(transcript_segments)
        _update_status(job_id, "completed", suggestions=suggestions)

    except Exception as exc:
        _update_status(job_id, "failed")
        JOB_STATUS[job_id]["error"] = str(exc)
        print(f"[suggest_clips_job] Exception occurred: {type(exc).__name__}: {exc}")
        traceback.print_exc()


# -----------------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------------
@app.post("/process")
def process_video(payload: ProcessRequest):
    """
    Accept processing instructions and return a job_id immediately.
    The actual work happens in the background.
    """
    if payload.source_type == "youtube" and not payload.source_url:
        raise HTTPException(status_code=400, detail="source_url is required when source_type is 'youtube'")

    if payload.source_type == "upload" and not payload.source_id:
        raise HTTPException(status_code=400, detail="source_id is required when source_type is 'upload'")

    if not payload.clips:
        raise HTTPException(status_code=400, detail="clips cannot be empty")

    job_id = str(uuid.uuid4())
    JOB_STATUS[job_id] = {
        "status": "pending",
        "download_urls": [],
    }

    THREAD_POOL.submit(process_job, job_id, payload)

    return {"job_id": job_id, "status": "pending"}


@app.post("/suggest-clips")
def suggest_clips(payload: SuggestClipsRequest):
    """Analyze a full video transcript and ask Gemini for clip suggestions in the background."""
    if payload.source_url:
        job_id = str(uuid.uuid4())
        JOB_STATUS[job_id] = {
            "status": "pending",
            "download_urls": [],
            "suggestions": [],
        }
        THREAD_POOL.submit(suggest_clips_job, job_id, payload)
        return {"job_id": job_id, "status": "pending"}

    if payload.source_id:
        job_id = str(uuid.uuid4())
        JOB_STATUS[job_id] = {
            "status": "pending",
            "download_urls": [],
            "suggestions": [],
        }
        THREAD_POOL.submit(suggest_clips_job, job_id, payload)
        return {"job_id": job_id, "status": "pending"}

    raise HTTPException(status_code=400, detail="Provide exactly one of source_url or source_id")


@app.get("/status/{job_id}")
def get_status(job_id: str):
    """Return a simple status snapshot for one job."""
    if job_id not in JOB_STATUS:
        raise HTTPException(status_code=404, detail="job_id not found")

    return JOB_STATUS[job_id]


@app.post("/upload")
def upload_video(file: UploadFile = File(...)):
    """Persist a single uploaded file and return its generated source metadata."""
    if file.filename is None:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename")

    source_id = str(uuid.uuid4())
    upload_path = UPLOAD_DIR / f"{source_id}_{file.filename}"

    with upload_path.open("wb") as destination:
        shutil.copyfileobj(file.file, destination)

    UPLOADED_SOURCES[source_id] = str(upload_path)

    return {
        "success": True,
        "source_id": source_id,
        "filename": file.filename,
        "path": str(upload_path),
    }


@app.get("/")
def root():
    return {"message": "ClipForge Worker API is running"}

@app.post("/video-info")
def video_info(payload: VideoInfoRequest):
    """
    Return basic metadata for a video URL without downloading the video.
    Uses yt-dlp's extract_info with download=False to fetch metadata quickly.
    """
    url = payload.source_url
    if not url:
        raise HTTPException(status_code=400, detail="source_url is required")

    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "noplaylist": True,
        "js_runtimes": {"node": {}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        duration = info.get("duration")
        title = info.get("title")
        thumbnail = info.get("thumbnail")

        return {
            "duration_seconds": duration,
            "title": title,
            "thumbnail_url": thumbnail,
        }

    except yt_dlp.utils.DownloadError as exc:
        raise HTTPException(status_code=400, detail=f"yt-dlp failed to extract info: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to extract video info: {exc}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
