#!/usr/bin/env python3
"""
YouTube Channel RAG - Flask Web App
- Local: Full processing (scan, transcribe, embed)
- Render.com: Query-only mode (fetches data from GitHub)
"""

import os
import sys
import json
import sqlite3
import hashlib
import subprocess
import time
import re
import threading
import tarfile
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from queue import Queue
import logging

from flask import Flask, render_template_string, request, jsonify
import httpx
import chromadb
from chromadb.config import Settings

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

# ============================================================================
# CONFIGURATION
# ============================================================================

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment detection
IS_RENDER = os.environ.get('RENDER', '') != ''

# GitHub data URL for render.com (set this in render.com environment variables)
# Example: https://github.com/username/repo/raw/main/rag_data.tar.gz
GITHUB_DATA_URL = os.environ.get('GITHUB_DATA_URL', '')

# Query-only mode on render.com when GitHub data is configured
QUERY_ONLY_MODE = IS_RENDER and GITHUB_DATA_URL

# Directories
if IS_RENDER:
    BASE_DIR = Path("/tmp/rag_data")
else:
    BASE_DIR = Path(__file__).parent.resolve() / "data"

DATA_DIR = BASE_DIR
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
DB_PATH = DATA_DIR / "state.db"
EXPORT_PATH = Path(__file__).parent.resolve() / "rag_data.tar.gz"

# API settings
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "google/gemini-embedding-001"
LLM_MODEL = "x-ai/grok-4.1-fast"

# Processing settings
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 100
EMBEDDING_BATCH_SIZE = 20
TOP_K_CHUNKS = 8
CONTEXT_MAX_CHARS = 12000
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "tiny")

# Global state for background processing
processing_state = {
    "is_running": False,
    "current_task": None,
    "progress": "",
    "logs": [],
    "channel_url": ""
}
processing_lock = threading.Lock()

# ============================================================================
# GITHUB DATA SYNC
# ============================================================================

def download_data_from_github() -> bool:
    """Download pre-embedded data from GitHub on render.com startup"""
    if not GITHUB_DATA_URL:
        logger.info("No GITHUB_DATA_URL configured")
        return False
    
    # Check if data already exists
    if DB_PATH.exists() and VECTORSTORE_DIR.exists():
        try:
            # Verify vectorstore has content
            if any(VECTORSTORE_DIR.iterdir()):
                logger.info("Data already exists, skipping download")
                return True
        except:
            pass
    
    logger.info(f"Downloading data from GitHub: {GITHUB_DATA_URL}")
    
    try:
        # Ensure directories exist
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        # Download with redirects (important for GitHub raw URLs)
        with httpx.Client(timeout=300, follow_redirects=True) as client:
            response = client.get(GITHUB_DATA_URL)
            
            if response.status_code != 200:
                logger.error(f"Download failed: HTTP {response.status_code}")
                return False
            
            tar_path = DATA_DIR / "download.tar.gz"
            with open(tar_path, 'wb') as f:
                f.write(response.content)
            
            logger.info(f"Downloaded {len(response.content) / 1024:.1f} KB")
            
            # Extract - files should be at root of archive
            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(DATA_DIR)
            
            tar_path.unlink()
            
            # Verify extraction
            if DB_PATH.exists():
                logger.info("Data extraction successful")
                return True
            else:
                logger.error("Extraction completed but state.db not found")
                return False
            
    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        return False


def export_data_for_github() -> str:
    """Export embedded data as tar.gz for uploading to GitHub (run locally)"""
    if IS_RENDER:
        return "Export should only be run locally, not on render.com"
    
    try:
        if not DB_PATH.exists():
            return "No data to export - run processing first"
        
        if not VECTORSTORE_DIR.exists() or not any(VECTORSTORE_DIR.iterdir()):
            return "No vectorstore data - run processing first"
        
        # Create tar.gz with state.db and vectorstore/
        with tarfile.open(EXPORT_PATH, 'w:gz') as tar:
            # Add database
            tar.add(DB_PATH, arcname='state.db')
            
            # Add vectorstore directory
            for file in VECTORSTORE_DIR.rglob('*'):
                if file.is_file():
                    arcname = f"vectorstore/{file.relative_to(VECTORSTORE_DIR)}"
                    tar.add(file, arcname=arcname)
        
        size_kb = EXPORT_PATH.stat().st_size / 1024
        return f"Exported to {EXPORT_PATH} ({size_kb:.1f} KB)\n\nUpload this file to GitHub and set GITHUB_DATA_URL on render.com"
        
    except Exception as e:
        return f"Export error: {e}"


# ============================================================================
# DATABASE
# ============================================================================

def init_directories():
    for d in [DATA_DIR, TRANSCRIPTS_DIR, AUDIO_CACHE_DIR, VECTORSTORE_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database():
    # On render.com, try to download data first
    if IS_RENDER and GITHUB_DATA_URL:
        download_data_from_github()
    
    init_directories()
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS config (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            title TEXT,
            url TEXT,
            video_type TEXT,
            duration_sec INTEGER,
            published_at TEXT,
            discovered_at TEXT
        );
        
        CREATE TABLE IF NOT EXISTS processing_status (
            video_id TEXT PRIMARY KEY REFERENCES videos(video_id),
            transcript_status TEXT DEFAULT 'pending',
            transcript_source TEXT,
            transcript_path TEXT,
            transcript_error TEXT,
            chunks_created INTEGER DEFAULT 0,
            chunks_embedded INTEGER DEFAULT 0,
            fully_processed INTEGER DEFAULT 0,
            updated_at TEXT
        );
        
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            video_id TEXT REFERENCES videos(video_id),
            chunk_index INTEGER,
            text TEXT,
            start_time_sec REAL,
            end_time_sec REAL,
            char_count INTEGER,
            embedded INTEGER DEFAULT 0
        );
        
        CREATE INDEX IF NOT EXISTS idx_chunks_video ON chunks(video_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_embedded ON chunks(embedded);
        CREATE INDEX IF NOT EXISTS idx_processing_status ON processing_status(fully_processed);
    """)
    conn.commit()
    conn.close()


def get_config(key: str, default: str = "") -> str:
    conn = get_db()
    row = conn.execute("SELECT value FROM config WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_config(key: str, value: str):
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO config (key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    conn.close()


# ============================================================================
# LOGGING HELPER
# ============================================================================

def add_log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    with processing_lock:
        processing_state["logs"].append(log_entry)
        if len(processing_state["logs"]) > 100:
            processing_state["logs"] = processing_state["logs"][-100:]
        processing_state["progress"] = message
    logger.info(message)


# ============================================================================
# CHANNEL SCANNER
# ============================================================================

def extract_channel_identifier(url: str) -> str:
    patterns = [
        r"youtube\.com/channel/([^/\?]+)",
        r"youtube\.com/c/([^/\?]+)",
        r"youtube\.com/@([^/\?]+)",
        r"youtube\.com/user/([^/\?]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return url


def scan_channel(channel_url: str) -> int:
    add_log(f"Scanning channel: {channel_url}")
    
    identifier = extract_channel_identifier(channel_url)
    
    if identifier.startswith("@"):
        base_url = f"https://www.youtube.com/{identifier}"
    elif identifier.startswith("UC"):
        base_url = f"https://www.youtube.com/channel/{identifier}"
    else:
        base_url = f"https://www.youtube.com/@{identifier}"
    
    tabs = [
        ("videos", f"{base_url}/videos"),
        ("shorts", f"{base_url}/shorts"),
        ("streams", f"{base_url}/streams"),
    ]
    
    conn = get_db()
    new_count = 0
    
    for tab_name, tab_url in tabs:
        add_log(f"Scanning {tab_name}...")
        
        try:
            result = subprocess.run(
                [
                    "yt-dlp",
                    "--flat-playlist",
                    "--no-warnings",
                    "--print", "%(id)s|%(title)s|%(duration)s|%(upload_date)s",
                    tab_url
                ],
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if result.returncode != 0:
                add_log(f"Warning: Could not scan {tab_name}")
                continue
            
            lines = result.stdout.strip().split("\n")
            for line in lines:
                if not line or "|" not in line:
                    continue
                
                parts = line.split("|", 3)
                if len(parts) < 4:
                    continue
                
                video_id = parts[0].strip()
                title = parts[1].strip()
                duration_str = parts[2].strip()
                date_str = parts[3].strip()
                
                existing = conn.execute(
                    "SELECT 1 FROM videos WHERE video_id = ?", (video_id,)
                ).fetchone()
                if existing:
                    continue
                
                try:
                    duration = int(float(duration_str)) if duration_str and duration_str != "NA" else 0
                except:
                    duration = 0
                
                if tab_name == "shorts" or (duration > 0 and duration <= 60):
                    video_type = "short"
                elif tab_name == "streams":
                    video_type = "stream"
                else:
                    video_type = "video"
                
                published_at = None
                if date_str and date_str != "NA":
                    try:
                        published_at = datetime.strptime(date_str, "%Y%m%d").isoformat()
                    except:
                        pass
                
                conn.execute("""
                    INSERT INTO videos (video_id, title, url, video_type, duration_sec, published_at, discovered_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    video_id,
                    title,
                    f"https://www.youtube.com/watch?v={video_id}",
                    video_type,
                    duration,
                    published_at,
                    datetime.now().isoformat()
                ))
                
                conn.execute("""
                    INSERT INTO processing_status (video_id, updated_at)
                    VALUES (?, ?)
                """, (video_id, datetime.now().isoformat()))
                
                new_count += 1
            
            conn.commit()
            
        except subprocess.TimeoutExpired:
            add_log(f"Timeout scanning {tab_name}")
        except Exception as e:
            add_log(f"Error scanning {tab_name}: {e}")
    
    conn.close()
    add_log(f"Found {new_count} new videos")
    return new_count


# ============================================================================
# TRANSCRIPT FETCHER
# ============================================================================

def check_youtube_subs_available(video_id: str) -> Dict[str, bool]:
    try:
        result = subprocess.run(
            [
                "yt-dlp",
                "--list-subs",
                "--no-warnings",
                "--no-playlist",
                f"https://www.youtube.com/watch?v={video_id}"
            ],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        output = result.stdout + result.stderr
        lines = output.lower().split('\n')
        
        has_auto_en = False
        has_manual_en = False
        in_auto_section = False
        in_manual_section = False
        
        for line in lines:
            if 'auto-generated' in line or 'automatic captions' in line:
                in_auto_section = True
                in_manual_section = False
                continue
            elif 'subtitles' in line and 'auto' not in line:
                in_manual_section = True
                in_auto_section = False
                continue
            
            if in_auto_section and ('en' in line.split() or 'english' in line):
                has_auto_en = True
            elif in_manual_section and ('en' in line.split() or 'english' in line):
                has_manual_en = True
        
        return {"auto_en": has_auto_en, "manual_en": has_manual_en}
        
    except:
        return {"auto_en": False, "manual_en": False}


def fetch_youtube_subs(video_id: str) -> Optional[Dict[str, Any]]:
    add_log(f"Checking YouTube for subtitles...")
    
    available = check_youtube_subs_available(video_id)
    
    if not available["auto_en"] and not available["manual_en"]:
        add_log(f"No English subtitles on YouTube")
        return None
    
    for f in TRANSCRIPTS_DIR.glob(f"{video_id}*"):
        if f.suffix in ['.vtt', '.srt', '.json3', '.ttml']:
            try:
                f.unlink()
            except:
                pass
    
    output_template = str(TRANSCRIPTS_DIR / video_id)
    
    try:
        result = subprocess.run(
            [
                "yt-dlp",
                "--skip-download",
                "--write-auto-subs",
                "--sub-langs", "en.-orig,en,en-US,en-GB,en.*",
                "--sub-format", "vtt/srt/best",
                "--convert-subs", "vtt",
                "--no-warnings",
                "--no-playlist",
                "-o", output_template,
                f"https://www.youtube.com/watch?v={video_id}"
            ],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        sub_files = list(TRANSCRIPTS_DIR.glob(f"{video_id}*.vtt"))
        
        if not sub_files and available["manual_en"]:
            add_log("Trying manual subs...")
            result = subprocess.run(
                [
                    "yt-dlp",
                    "--skip-download",
                    "--write-subs",
                    "--sub-langs", "en,en-US,en-GB,en.*",
                    "--sub-format", "vtt/srt/best",
                    "--convert-subs", "vtt",
                    "--no-warnings",
                    "--no-playlist",
                    "-o", output_template,
                    f"https://www.youtube.com/watch?v={video_id}"
                ],
                capture_output=True,
                text=True,
                timeout=120
            )
            sub_files = list(TRANSCRIPTS_DIR.glob(f"{video_id}*.vtt"))
        
        if not sub_files:
            return None
        
        sub_path = sub_files[0]
        text, segments = parse_vtt(sub_path)
        
        if not text or len(text.strip()) < 20:
            return None
        
        filename_lower = sub_path.name.lower()
        source = "youtube_auto" if 'orig' in filename_lower or available["auto_en"] else "youtube_manual"
        
        add_log(f"Got {source} subtitles ({len(segments)} segments)")
        
        return {
            "text": text,
            "segments": segments,
            "source": source,
            "path": str(sub_path)
        }
        
    except subprocess.TimeoutExpired:
        return None
    except Exception as e:
        add_log(f"Subtitle error: {e}")
        return None


def parse_vtt(vtt_path: Path) -> Tuple[str, List[Dict]]:
    segments = []
    
    with open(vtt_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    lines = content.split("\n")
    current_start = None
    current_end = None
    current_text = []
    
    timestamp_pattern = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})\.(\d{3})"
    )
    
    for line in lines:
        line = line.strip()
        
        if line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:") or line.startswith("NOTE"):
            continue
        
        ts_match = timestamp_pattern.match(line)
        if ts_match:
            if current_text and current_start is not None:
                text = " ".join(current_text)
                text = re.sub(r"<[^>]+>", "", text)
                text = re.sub(r"\[.*?\]", "", text)
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    segments.append({"start": current_start, "end": current_end, "text": text})
            
            h1, m1, s1, ms1, h2, m2, s2, ms2 = ts_match.groups()
            current_start = int(h1) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000
            current_end = int(h2) * 3600 + int(m2) * 60 + int(s2) + int(ms2) / 1000
            current_text = []
            continue
        
        if not line or line.isdigit() or re.match(r'^[a-f0-9-]+$', line):
            continue
        
        if current_start is not None:
            current_text.append(line)
    
    if current_text and current_start is not None:
        text = " ".join(current_text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\[.*?\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            segments.append({"start": current_start, "end": current_end, "text": text})
    
    deduped_segments = []
    prev_text = ""
    for seg in segments:
        if seg["text"] != prev_text and seg["text"]:
            deduped_segments.append(seg)
            prev_text = seg["text"]
    
    full_text = " ".join([s["text"] for s in deduped_segments])
    return full_text, deduped_segments


def transcribe_with_whisper(video_id: str) -> Optional[Dict[str, Any]]:
    if not WHISPER_AVAILABLE:
        add_log("Whisper not available")
        return None
    
    audio_path = AUDIO_CACHE_DIR / f"{video_id}.mp3"
    
    try:
        add_log("Downloading audio for Whisper...")
        result = subprocess.run(
            [
                "yt-dlp", "-x",
                "--audio-format", "mp3",
                "--audio-quality", "5",
                "--no-playlist",
                "-o", str(audio_path),
                f"https://www.youtube.com/watch?v={video_id}"
            ],
            capture_output=True,
            text=True,
            timeout=600
        )
        
        if not audio_path.exists():
            return None
        
        add_log("Running Whisper transcription...")
        model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        
        segments_iter, info = model.transcribe(str(audio_path), language="en", beam_size=5)
        
        segments = []
        for segment in segments_iter:
            seg_text = segment.text.strip()
            if seg_text:
                segments.append({"start": segment.start, "end": segment.end, "text": seg_text})
        
        if not segments:
            return None
        
        transcript_path = TRANSCRIPTS_DIR / f"{video_id}.whisper.json"
        with open(transcript_path, "w") as f:
            json.dump({"segments": segments}, f)
        
        audio_path.unlink()
        
        add_log(f"Whisper transcribed {len(segments)} segments")
        
        return {
            "text": " ".join([s["text"] for s in segments]),
            "segments": segments,
            "source": "whisper",
            "path": str(transcript_path)
        }
        
    except Exception as e:
        add_log(f"Whisper error: {e}")
        return None
    finally:
        if audio_path.exists():
            try:
                audio_path.unlink()
            except:
                pass


def fetch_transcript(video_id: str) -> Optional[Dict[str, Any]]:
    result = fetch_youtube_subs(video_id)
    if result:
        return result
    
    add_log("YouTube subs unavailable, trying Whisper...")
    return transcribe_with_whisper(video_id)


# ============================================================================
# CHUNKER
# ============================================================================

def create_chunks(transcript: Dict[str, Any], video_title: str) -> List[Dict]:
    chunks = []
    segments = transcript.get("segments", [])
    
    if not segments:
        text = transcript.get("text", "")
        if not text:
            return []
        return chunk_plain_text(text, video_title)
    
    current_text = ""
    current_start = segments[0]["start"] if segments else 0
    chunk_segments = []
    
    for segment in segments:
        test_text = current_text + " " + segment["text"] if current_text else segment["text"]
        
        if len(test_text) > CHUNK_SIZE and len(current_text) >= MIN_CHUNK_SIZE:
            header = f"[Video: {video_title}]\n\n"
            chunks.append({
                "text": header + current_text.strip(),
                "start_time": current_start,
                "end_time": chunk_segments[-1]["end"] if chunk_segments else current_start,
            })
            
            overlap_text = ""
            overlap_start = segment["start"]
            for j in range(max(0, len(chunk_segments) - 3), len(chunk_segments)):
                overlap_text += " " + chunk_segments[j]["text"]
            
            current_text = overlap_text.strip() + " " + segment["text"]
            current_start = overlap_start
            chunk_segments = chunk_segments[-3:] + [segment]
        else:
            current_text = test_text
            chunk_segments.append(segment)
    
    if current_text and len(current_text.strip()) >= MIN_CHUNK_SIZE:
        header = f"[Video: {video_title}]\n\n"
        chunks.append({
            "text": header + current_text.strip(),
            "start_time": current_start,
            "end_time": chunk_segments[-1]["end"] if chunk_segments else current_start,
        })
    
    return chunks


def chunk_plain_text(text: str, video_title: str) -> List[Dict]:
    chunks = []
    header = f"[Video: {video_title}]\n\n"
    
    words = text.split()
    current_chunk = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 > CHUNK_SIZE and current_length >= MIN_CHUNK_SIZE:
            chunks.append({
                "text": header + " ".join(current_chunk),
                "start_time": None,
                "end_time": None,
            })
            
            overlap_words = []
            overlap_len = 0
            for w in reversed(current_chunk):
                if overlap_len + len(w) + 1 > CHUNK_OVERLAP:
                    break
                overlap_words.insert(0, w)
                overlap_len += len(w) + 1
            
            current_chunk = overlap_words
            current_length = overlap_len
        
        current_chunk.append(word)
        current_length += len(word) + 1
    
    if current_chunk and current_length >= MIN_CHUNK_SIZE:
        chunks.append({
            "text": header + " ".join(current_chunk),
            "start_time": None,
            "end_time": None,
        })
    
    return chunks


# ============================================================================
# EMBEDDER
# ============================================================================

def get_vectorstore():
    client = chromadb.Client(Settings(
        persist_directory=str(VECTORSTORE_DIR),
        anonymized_telemetry=False,
        is_persistent=True
    ))
    return client.get_or_create_collection(name="transcripts", metadata={"hnsw:space": "cosine"})


def call_embedding_api(texts: List[str]) -> List[List[float]]:
    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{OPENROUTER_BASE}/embeddings",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            json={"model": EMBEDDING_MODEL, "input": texts}
        )
        
        if response.status_code != 200:
            raise Exception(f"Embedding API error: {response.status_code} - {response.text}")
        
        return [item["embedding"] for item in response.json()["data"]]


def embed_chunks(chunks: List[Dict], video_id: str) -> int:
    if not chunks:
        return 0
    
    collection = get_vectorstore()
    conn = get_db()
    embedded_count = 0
    
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[i:i + EMBEDDING_BATCH_SIZE]
        texts = [c["text"] for c in batch]
        
        try:
            embeddings = call_embedding_api(texts)
            
            ids = []
            metadatas = []
            
            for j, chunk in enumerate(batch):
                chunk_index = i + j
                chunk_id = hashlib.sha256(f"{video_id}_{chunk_index}".encode()).hexdigest()[:16]
                
                ids.append(chunk_id)
                metadatas.append({
                    "video_id": video_id,
                    "chunk_index": chunk_index,
                    "start_time": chunk.get("start_time"),
                    "end_time": chunk.get("end_time")
                })
                
                conn.execute("""
                    INSERT OR REPLACE INTO chunks 
                    (chunk_id, video_id, chunk_index, text, start_time_sec, end_time_sec, char_count, embedded)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """, (chunk_id, video_id, chunk_index, chunk["text"], chunk.get("start_time"), chunk.get("end_time"), len(chunk["text"])))
            
            collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
            conn.commit()
            embedded_count += len(batch)
            time.sleep(1.0)
            #time.sleep(0.5)
            
        except Exception as e:
            add_log(f"Embedding error: {e}")
            raise
    
    conn.close()
    return embedded_count


# ============================================================================
# VIDEO PROCESSOR
# ============================================================================

def process_single_video(video_id: str, title: str) -> bool:
    conn = get_db()
    
    try:
        add_log(f"Processing: {title[:50]}...")
        
        transcript = fetch_transcript(video_id)
        
        if not transcript:
            conn.execute("""
                UPDATE processing_status 
                SET transcript_status = 'failed', transcript_error = 'No transcript available', updated_at = ?
                WHERE video_id = ?
            """, (datetime.now().isoformat(), video_id))
            conn.commit()
            conn.close()
            return False
        
        conn.execute("""
            UPDATE processing_status 
            SET transcript_status = 'complete', transcript_source = ?, transcript_path = ?, updated_at = ?
            WHERE video_id = ?
        """, (transcript["source"], transcript["path"], datetime.now().isoformat(), video_id))
        conn.commit()
        
        add_log("Creating chunks...")
        chunks = create_chunks(transcript, title)
        add_log(f"Created {len(chunks)} chunks")
        
        if not chunks:
            conn.execute("""
                UPDATE processing_status 
                SET transcript_error = 'No chunks created', fully_processed = 1, updated_at = ?
                WHERE video_id = ?
            """, (datetime.now().isoformat(), video_id))
            conn.commit()
            conn.close()
            return True
        
        add_log("Embedding chunks...")
        embedded = embed_chunks(chunks, video_id)
        add_log(f"Embedded {embedded} chunks")
        
        conn.execute("""
            UPDATE processing_status 
            SET chunks_created = ?, chunks_embedded = ?, fully_processed = 1, updated_at = ?
            WHERE video_id = ?
        """, (len(chunks), embedded, datetime.now().isoformat(), video_id))
        conn.commit()
        conn.close()
        
        return True
        
    except Exception as e:
        add_log(f"Error: {e}")
        conn.execute("""
            UPDATE processing_status SET transcript_error = ?, updated_at = ? WHERE video_id = ?
        """, (str(e)[:500], datetime.now().isoformat(), video_id))
        conn.commit()
        conn.close()
        return False


def process_all_pending():
    conn = get_db()
    
    pending = conn.execute("""
        SELECT v.video_id, v.title
        FROM videos v
        JOIN processing_status ps ON v.video_id = ps.video_id
        WHERE ps.fully_processed = 0
        ORDER BY v.published_at DESC
    """).fetchall()
    
    conn.close()
    
    if not pending:
        add_log("No pending videos to process")
        return
    
    add_log(f"Processing {len(pending)} pending videos...")
    
    for i, row in enumerate(pending):
        if not processing_state["is_running"]:
            add_log("Processing stopped by user")
            break
        
        add_log(f"[{i+1}/{len(pending)}] Starting...")
        process_single_video(row["video_id"], row["title"])
    
    add_log("Processing complete")


def background_process(channel_url: str):
    with processing_lock:
        processing_state["is_running"] = True
        processing_state["logs"] = []
        processing_state["channel_url"] = channel_url
    
    try:
        if channel_url:
            set_config("channel_url", channel_url)
            scan_channel(channel_url)
        
        process_all_pending()
        
    except Exception as e:
        add_log(f"Fatal error: {e}")
    finally:
        with processing_lock:
            processing_state["is_running"] = False
            processing_state["current_task"] = None


# ============================================================================
# QUERY ENGINE
# ============================================================================

def query_rag(question: str) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        return {"answer": "API key not configured", "sources": []}
    
    try:
        question_embedding = call_embedding_api([question])[0]
    except Exception as e:
        return {"answer": f"Embedding error: {e}", "sources": []}
    
    collection = get_vectorstore()
    
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K_CHUNKS,
        include=["documents", "metadatas", "distances"]
    )
    
    if not results["documents"] or not results["documents"][0]:
        return {"answer": "No relevant content found. Make sure data has been processed.", "sources": []}
    
    conn = get_db()
    context_parts = []
    sources = []
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        video = conn.execute(
            "SELECT title, url FROM videos WHERE video_id = ?",
            (metadata["video_id"],)
        ).fetchone()
        
        if video:
            timestamp_link = ""
            if metadata.get("start_time"):
                seconds = int(metadata["start_time"])
                timestamp_link = f"&t={seconds}s"
            
            sources.append({
                "title": video['title'][:60],
                "url": video['url'] + timestamp_link,
                "relevance": round((1 - distance) * 100, 1)
            })
        
        context_parts.append(f"--- Source [{i+1}] ---\n{doc}\n")
    
    conn.close()
    
    context = "\n".join(context_parts)
    if len(context) > CONTEXT_MAX_CHARS:
        context = context[:CONTEXT_MAX_CHARS] + "\n[...truncated...]"
    
    system_prompt = """You are a helpful assistant answering questions based on YouTube video transcripts.
Rules:
- Use ONLY the provided context
- If context is insufficient, say so
- Cite sources with [N] numbers
- Be concise but thorough"""
    
    user_prompt = f"""Context:

{context}

---
Question: {question}

Answer with citations [N]:"""

    try:
        with httpx.Client(timeout=120) as client:
            response = client.post(
                f"{OPENROUTER_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1500
                }
            )
            
            if response.status_code != 200:
                return {"answer": f"LLM error: {response.status_code}", "sources": sources}
            
            answer = response.json()["choices"][0]["message"]["content"]
            return {"answer": answer, "sources": sources}
            
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": sources}


# ============================================================================
# STATUS
# ============================================================================

def get_status() -> Dict[str, Any]:
    try:
        conn = get_db()
        
        total_videos = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        
        by_type = {row[0]: row[1] for row in conn.execute(
            "SELECT video_type, COUNT(*) FROM videos GROUP BY video_type"
        ).fetchall()}
        
        stats = conn.execute("""
            SELECT 
                SUM(CASE WHEN transcript_status = 'complete' THEN 1 ELSE 0 END),
                SUM(CASE WHEN transcript_status = 'pending' THEN 1 ELSE 0 END),
                SUM(CASE WHEN transcript_status = 'failed' THEN 1 ELSE 0 END),
                SUM(CASE WHEN fully_processed = 1 THEN 1 ELSE 0 END)
            FROM processing_status
        """).fetchone()
        
        source_stats = {row[0]: row[1] for row in conn.execute("""
            SELECT transcript_source, COUNT(*)
            FROM processing_status
            WHERE transcript_status = 'complete'
            GROUP BY transcript_source
        """).fetchall()}
        
        chunk_stats = conn.execute("SELECT COUNT(*), COALESCE(SUM(embedded), 0) FROM chunks").fetchone()
        
        channel_url = get_config("channel_url", "")
        
        conn.close()
        
        return {
            "channel_url": channel_url,
            "total_videos": total_videos,
            "by_type": by_type,
            "transcripts_complete": stats[0] or 0,
            "transcripts_pending": stats[1] or 0,
            "transcripts_failed": stats[2] or 0,
            "fully_processed": stats[3] or 0,
            "source_stats": source_stats,
            "total_chunks": chunk_stats[0] or 0,
            "embedded_chunks": chunk_stats[1] or 0,
            "is_processing": processing_state["is_running"],
            "progress": processing_state["progress"],
            "logs": processing_state["logs"][-20:],
            "query_only_mode": QUERY_ONLY_MODE,
            "is_render": IS_RENDER
        }
    except:
        return {
            "channel_url": "",
            "total_videos": 0,
            "by_type": {},
            "transcripts_complete": 0,
            "transcripts_pending": 0,
            "transcripts_failed": 0,
            "fully_processed": 0,
            "source_stats": {},
            "total_chunks": 0,
            "embedded_chunks": 0,
            "is_processing": processing_state["is_running"],
            "progress": processing_state["progress"],
            "logs": processing_state["logs"][-20:],
            "query_only_mode": QUERY_ONLY_MODE,
            "is_render": IS_RENDER
        }


# ============================================================================
# HTML TEMPLATE
# ============================================================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>YouTube RAG</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f0f0f;
            color: #e0e0e0;
            min-height: 100vh;
            padding: 1rem;
        }
        
        .container { max-width: 900px; margin: 0 auto; }
        
        h1 {
            text-align: center;
            color: #ff4444;
            margin-bottom: 1.5rem;
            font-size: 1.5rem;
        }
        
        .mode-badge {
            text-align: center;
            margin-bottom: 1rem;
        }
        
        .mode-badge span {
            display: inline-block;
            padding: 0.4rem 1rem;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 500;
        }
        
        .mode-query { background: #1e3a5f; color: #64b5f6; }
        .mode-full { background: #2d4a2d; color: #81c784; }
        
        .card {
            background: #1a1a1a;
            border-radius: 12px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            border: 1px solid #333;
        }
        
        .card h2 {
            color: #fff;
            font-size: 1.1rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .card h2::before {
            content: '';
            width: 4px;
            height: 1.1rem;
            background: #ff4444;
            border-radius: 2px;
        }
        
        input[type="text"], textarea {
            width: 100%;
            padding: 0.75rem 1rem;
            border: 1px solid #444;
            border-radius: 8px;
            background: #252525;
            color: #fff;
            font-size: 1rem;
            margin-bottom: 0.75rem;
        }
        
        input[type="text"]:focus, textarea:focus {
            outline: none;
            border-color: #ff4444;
        }
        
        textarea { min-height: 100px; resize: vertical; }
        
        button {
            padding: 0.75rem 1.5rem;
            border: none;
            border-radius: 8px;
            font-size: 1rem;
            cursor: pointer;
            font-weight: 500;
            transition: all 0.2s;
        }
        
        .btn-primary { background: #ff4444; color: #fff; }
        .btn-primary:hover { background: #ff6666; }
        .btn-primary:disabled { background: #666; cursor: not-allowed; }
        
        .btn-secondary { background: #333; color: #fff; }
        .btn-secondary:hover { background: #444; }
        
        .btn-group { display: flex; gap: 0.5rem; flex-wrap: wrap; }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 0.75rem;
        }
        
        .stat-box {
            background: #252525;
            padding: 1rem;
            border-radius: 8px;
            text-align: center;
        }
        
        .stat-value { font-size: 1.5rem; font-weight: bold; color: #ff4444; }
        .stat-label { font-size: 0.8rem; color: #888; margin-top: 0.25rem; }
        
        .progress-bar {
            height: 8px;
            background: #333;
            border-radius: 4px;
            overflow: hidden;
            margin: 1rem 0;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #ff4444, #ff6666);
            transition: width 0.3s;
        }
        
        .log-box {
            background: #0a0a0a;
            border-radius: 8px;
            padding: 1rem;
            max-height: 200px;
            overflow-y: auto;
            font-family: monospace;
            font-size: 0.85rem;
            line-height: 1.6;
        }
        
        .log-box:empty::before { content: 'No logs yet...'; color: #666; }
        .log-entry { color: #888; }
        
        .answer-box {
            background: #252525;
            border-radius: 8px;
            padding: 1rem;
            margin-top: 1rem;
            line-height: 1.6;
            white-space: pre-wrap;
        }
        
        .sources-list { margin-top: 1rem; }
        
        .source-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.5rem 0;
            border-bottom: 1px solid #333;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        
        .source-item:last-child { border-bottom: none; }
        .source-item a { color: #ff6666; text-decoration: none; word-break: break-word; }
        .source-item a:hover { text-decoration: underline; }
        
        .relevance-badge {
            background: #333;
            padding: 0.2rem 0.5rem;
            border-radius: 4px;
            font-size: 0.75rem;
            color: #888;
        }
        
        .status-badge {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 500;
        }
        
        .status-running { background: #2d4a2d; color: #6fbf6f; }
        .status-idle { background: #333; color: #888; }
        
        .channel-url { color: #888; font-size: 0.9rem; word-break: break-all; }
        
        .hidden { display: none; }
        
        .loading {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid #444;
            border-top-color: #ff4444;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-left: 0.5rem;
        }
        
        @keyframes spin { to { transform: rotate(360deg); } }
        
        .info-box {
            background: #1e3a5f;
            border: 1px solid #2d5a8f;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: #90caf9;
        }
        
        @media (max-width: 600px) {
            body { padding: 0.5rem; }
            .card { padding: 1rem; }
            .stats-grid { grid-template-columns: repeat(2, 1fr); }
            button { width: 100%; }
            .btn-group { flex-direction: column; }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📺 YouTube Channel RAG</h1>
        
        <div class="mode-badge">
            <span id="mode-indicator" class="mode-full">Full Mode (Local)</span>
        </div>
        
        <!-- Status Card -->
        <div class="card">
            <h2>Status</h2>
            <div id="status-badge-container">
                <span id="status-badge" class="status-badge status-idle">Idle</span>
            </div>
            <p class="channel-url" id="channel-url-display">No channel configured</p>
            
            <div class="stats-grid" style="margin-top: 1rem;">
                <div class="stat-box">
                    <div class="stat-value" id="stat-videos">0</div>
                    <div class="stat-label">Videos</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="stat-processed">0</div>
                    <div class="stat-label">Processed</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="stat-pending">0</div>
                    <div class="stat-label">Pending</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="stat-chunks">0</div>
                    <div class="stat-label">Chunks</div>
                </div>
            </div>
            
            <div class="progress-bar">
                <div class="progress-fill" id="progress-fill" style="width: 0%"></div>
            </div>
            
            <div id="source-stats" style="margin-top: 0.5rem; font-size: 0.85rem; color: #888;"></div>
        </div>
        
        <!-- Process Card (hidden on render.com query-only mode) -->
        <div class="card" id="process-card">
            <h2>Process Channel</h2>
            <input type="text" id="channel-input" placeholder="YouTube channel URL (e.g., https://youtube.com/@channelname)">
            <div class="btn-group">
                <button class="btn-primary" id="process-btn" onclick="startProcessing()">
                    Scan & Process
                </button>
                <button class="btn-secondary" id="stop-btn" onclick="stopProcessing()" disabled>
                    Stop
                </button>
                <button class="btn-secondary" id="export-btn" onclick="exportData()">
                    Export for GitHub
                </button>
            </div>
            
            <div id="log-container" style="margin-top: 1rem;">
                <div class="log-box" id="log-box"></div>
            </div>
        </div>
        
        <!-- Query-only info box -->
        <div class="info-box hidden" id="query-only-info">
            <strong>Query-Only Mode</strong><br>
            This instance is running on render.com with pre-loaded data from GitHub.
            Processing features are disabled. To update the data, run processing locally
            and push new data to GitHub.
        </div>
        
        <!-- Query Card -->
        <div class="card">
            <h2>Ask Questions</h2>
            <textarea id="question-input" placeholder="Ask a question about the channel's content..."></textarea>
            <button class="btn-primary" id="ask-btn" onclick="askQuestion()">
                Ask
            </button>
            
            <div id="answer-container" class="hidden">
                <div class="answer-box" id="answer-text"></div>
                <div class="sources-list" id="sources-list"></div>
            </div>
        </div>
    </div>
    
    <script>
        let statusInterval;
        let isQueryOnlyMode = false;
        
        async function fetchStatus() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();
                updateUI(data);
            } catch (e) {
                console.error('Status fetch error:', e);
            }
        }
        
        function updateUI(data) {
            // Mode indicator
            const modeIndicator = document.getElementById('mode-indicator');
            const processCard = document.getElementById('process-card');
            const queryOnlyInfo = document.getElementById('query-only-info');
            
            isQueryOnlyMode = data.query_only_mode;
            
            if (data.query_only_mode) {
                modeIndicator.textContent = 'Query-Only Mode (Render.com)';
                modeIndicator.className = 'mode-query';
                processCard.classList.add('hidden');
                queryOnlyInfo.classList.remove('hidden');
            } else {
                modeIndicator.textContent = 'Full Mode (Local)';
                modeIndicator.className = 'mode-full';
                processCard.classList.remove('hidden');
                queryOnlyInfo.classList.add('hidden');
            }
            
            // Status badge
            const badge = document.getElementById('status-badge');
            if (data.is_processing) {
                badge.textContent = 'Processing...';
                badge.className = 'status-badge status-running';
                document.getElementById('process-btn').disabled = true;
                document.getElementById('stop-btn').disabled = false;
            } else {
                badge.textContent = 'Idle';
                badge.className = 'status-badge status-idle';
                document.getElementById('process-btn').disabled = false;
                document.getElementById('stop-btn').disabled = true;
            }
            
            // Channel URL
            const urlDisplay = document.getElementById('channel-url-display');
            if (data.channel_url) {
                urlDisplay.textContent = 'Channel: ' + data.channel_url;
                document.getElementById('channel-input').placeholder = data.channel_url;
            } else {
                urlDisplay.textContent = 'No channel configured';
            }
            
            // Stats
            document.getElementById('stat-videos').textContent = data.total_videos;
            document.getElementById('stat-processed').textContent = data.fully_processed;
            document.getElementById('stat-pending').textContent = data.transcripts_pending;
            document.getElementById('stat-chunks').textContent = data.embedded_chunks;
            
            // Progress bar
            const progress = data.total_videos > 0 
                ? (data.fully_processed / data.total_videos * 100) 
                : 0;
            document.getElementById('progress-fill').style.width = progress + '%';
            
            // Source stats
            const sourceStats = document.getElementById('source-stats');
            if (Object.keys(data.source_stats).length > 0) {
                const parts = Object.entries(data.source_stats).map(([k, v]) => `${k}: ${v}`);
                sourceStats.textContent = 'Sources: ' + parts.join(', ');
            } else {
                sourceStats.textContent = '';
            }
            
            // Logs
            if (!isQueryOnlyMode) {
                const logBox = document.getElementById('log-box');
                if (data.logs && data.logs.length > 0) {
                    logBox.innerHTML = data.logs.map(l => 
                        `<div class="log-entry">${escapeHtml(l)}</div>`
                    ).join('');
                    logBox.scrollTop = logBox.scrollHeight;
                }
            }
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        async function startProcessing() {
            const channelUrl = document.getElementById('channel-input').value.trim();
            
            document.getElementById('process-btn').disabled = true;
            document.getElementById('log-box').innerHTML = '';
            
            try {
                const response = await fetch('/api/process', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({channel_url: channelUrl})
                });
                
                const data = await response.json();
                if (!data.success) {
                    alert(data.error || 'Failed to start processing');
                    document.getElementById('process-btn').disabled = false;
                }
            } catch (e) {
                alert('Error: ' + e.message);
                document.getElementById('process-btn').disabled = false;
            }
        }
        
        async function stopProcessing() {
            try {
                await fetch('/api/stop', {method: 'POST'});
            } catch (e) {
                console.error('Stop error:', e);
            }
        }
        
        async function exportData() {
            const btn = document.getElementById('export-btn');
            btn.disabled = true;
            btn.textContent = 'Exporting...';
            
            try {
                const response = await fetch('/api/export', {method: 'POST'});
                const data = await response.json();
                alert(data.message);
            } catch (e) {
                alert('Export error: ' + e.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Export for GitHub';
            }
        }
        
        async function askQuestion() {
            const question = document.getElementById('question-input').value.trim();
            if (!question) return;
            
            const askBtn = document.getElementById('ask-btn');
            const container = document.getElementById('answer-container');
            const answerText = document.getElementById('answer-text');
            const sourcesList = document.getElementById('sources-list');
            
            askBtn.disabled = true;
            askBtn.innerHTML = 'Thinking...<span class="loading"></span>';
            container.classList.add('hidden');
            
            try {
                const response = await fetch('/api/query', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({question: question})
                });
                
                const data = await response.json();
                
                answerText.textContent = data.answer;
                
                if (data.sources && data.sources.length > 0) {
                    sourcesList.innerHTML = '<h3 style="color: #888; font-size: 0.9rem; margin-bottom: 0.5rem;">Sources</h3>' +
                        data.sources.map((s, i) => `
                            <div class="source-item">
                                <a href="${escapeHtml(s.url)}" target="_blank">[${i+1}] ${escapeHtml(s.title)}</a>
                                <span class="relevance-badge">${s.relevance}% relevant</span>
                            </div>
                        `).join('');
                } else {
                    sourcesList.innerHTML = '';
                }
                
                container.classList.remove('hidden');
                
            } catch (e) {
                answerText.textContent = 'Error: ' + e.message;
                container.classList.remove('hidden');
            } finally {
                askBtn.disabled = false;
                askBtn.innerHTML = 'Ask';
            }
        }
        
        document.getElementById('question-input').addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                askQuestion();
            }
        });
        
        document.getElementById('channel-input').addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                startProcessing();
            }
        });
        
        fetchStatus();
        statusInterval = setInterval(fetchStatus, 2000);
    </script>
</body>
</html>
"""

# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/status')
def api_status():
    return jsonify(get_status())


@app.route('/api/process', methods=['POST'])
def api_process():
    if QUERY_ONLY_MODE:
        return jsonify({"success": False, "error": "Processing disabled in query-only mode"})
    
    if processing_state["is_running"]:
        return jsonify({"success": False, "error": "Already processing"})
    
    if not OPENROUTER_API_KEY:
        return jsonify({"success": False, "error": "OPENROUTER_API_KEY not configured"})
    
    data = request.get_json() or {}
    channel_url = data.get('channel_url', '').strip()
    
    if not channel_url:
        channel_url = get_config("channel_url", "")
    
    if not channel_url:
        return jsonify({"success": False, "error": "No channel URL provided"})
    
    thread = threading.Thread(target=background_process, args=(channel_url,), daemon=True)
    thread.start()
    
    return jsonify({"success": True})


@app.route('/api/stop', methods=['POST'])
def api_stop():
    with processing_lock:
        processing_state["is_running"] = False
    return jsonify({"success": True})


@app.route('/api/export', methods=['POST'])
def api_export():
    if QUERY_ONLY_MODE:
        return jsonify({"success": False, "message": "Export not available in query-only mode"})
    
    message = export_data_for_github()
    return jsonify({"success": True, "message": message})


@app.route('/api/query', methods=['POST'])
def api_query():
    if not OPENROUTER_API_KEY:
        return jsonify({"answer": "OPENROUTER_API_KEY not configured", "sources": []})
    
    data = request.get_json() or {}
    question = data.get('question', '').strip()
    
    if not question:
        return jsonify({"answer": "No question provided", "sources": []})
    
    result = query_rag(question)
    return jsonify(result)


@app.route('/health')
def health():
    return jsonify({"status": "ok", "mode": "query_only" if QUERY_ONLY_MODE else "full"})


# ============================================================================
# STARTUP
# ============================================================================

init_database()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
