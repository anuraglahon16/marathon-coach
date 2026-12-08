"""Fetch timestamped YouTube transcripts into data/videos/<id>.json."""
import json
import os

from youtube_transcript_api import YouTubeTranscriptApi

VIDEOS = {
    "neVZj2mYlxs": "Marathon Pacing & Warm-up Strategy (Strength Running)",
    "swPQrRvCSQ0": "How To Fuel A Marathon: Four runners share their race day strategies",
    "xQ7QO0lJ4Fs": "How To Taper For A Marathon",
    "btKgKarX5CY": "How to Run with PERFECT FORM | Coach Explains",
    "4Jg5vAdwd14": "Stop Trying To Run More. Do This Instead.",
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "videos")
api = YouTubeTranscriptApi()
for vid, title in VIDEOS.items():
    t = api.fetch(vid, languages=["en"])
    lines = [{"start": s.start, "duration": s.duration, "text": s.text} for s in t]
    with open(os.path.join(out, f"{vid}.json"), "w", encoding="utf-8") as f:
        json.dump({"id": vid, "title": title, "lines": lines}, f, indent=1)
    print(f"{vid}: {len(lines)} lines, last at {lines[-1]['start']:.0f}s")