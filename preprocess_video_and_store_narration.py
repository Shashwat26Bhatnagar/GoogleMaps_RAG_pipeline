import cv2
import os
import json
import re
import shutil
import tempfile
from tqdm import tqdm
from datetime import datetime

from narrate_scene import narrate_scene
from vector_lookup import get_top_k_context
from caption_frame import caption_image


# === CONFIG ===
VIDEO_PATH = r"C:\Users\shash\OneDrive\Desktop\code\Google_Tour\virtual-tour-videos\red-fort.mp4"
FRAME_OUTPUT_DIR = "./narrating_agent/frames/RedFort"
TEMP_JSON_PATH = "./narrating_agent/RedFort_temp_results.json"
BASE_JSON_NAME = "RedFort_generated"
FRAME_INTERVAL = 4  # seconds between frames
ERROR_PATTERN = re.compile(r"^\[ERROR\]", re.IGNORECASE)

# === HELPERS ===

def save_frame_every_n_seconds(video_path, output_dir, interval_sec):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0
    saved = []

    if not cap.isOpened():
        raise ValueError(f"❌ Could not open video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_count / fps
        if timestamp % interval_sec < 1.0 / fps:
            frame_filename = os.path.join(output_dir, f"frame_{int(timestamp)}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved.append((int(timestamp), frame_filename))

        frame_count += 1

    cap.release()
    return saved

def get_existing_frames(directory):
    frame_files = sorted([
        f for f in os.listdir(directory) if f.endswith(".jpg")
    ])
    frame_info = []
    for fname in frame_files:
        try:
            timestamp = int(fname.split("_")[1].split(".")[0])
            frame_info.append((timestamp, os.path.join(directory, fname)))
        except:
            continue
    return frame_info

def narration_failed(summary: str | None) -> bool:
    return (not summary) or bool(ERROR_PATTERN.match(summary.strip()))

def generate_new_json_path():
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_json_name = f"{BASE_JSON_NAME}_{timestamp_str}.json"
    return os.path.join("./narrating_agent", new_json_name)

def load_partial_results(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_partial_results(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# === MAIN ===

def main():
    os.makedirs(FRAME_OUTPUT_DIR, exist_ok=True)

    # Step 1: Use existing or extract frames
    if os.listdir(FRAME_OUTPUT_DIR):
        print("📂 Using existing frames...")
        frame_info_list = get_existing_frames(FRAME_OUTPUT_DIR)
    else:
        print("🎞️ Extracting frames from video...")
        frame_info_list = save_frame_every_n_seconds(VIDEO_PATH, FRAME_OUTPUT_DIR, FRAME_INTERVAL)

    # Step 2: Load already completed narrations
    scene_data = load_partial_results(TEMP_JSON_PATH)
    completed_timestamps = {entry["timestamp"] for entry in scene_data}

    # Step 3: Generate narrations
    print("🧠 Generating narrations...")
    for timestamp, frame_path in tqdm(frame_info_list):
        if timestamp in completed_timestamps:
            continue  # Skip already processed

        context_text = get_top_k_context(frame_path, k=1)
        narration = narrate_scene(image_path=frame_path, context_text=context_text)
        print(narration)
        if narration_failed(narration):
            print(f"[{timestamp:4}s] ❌ Narration failed")
            continue

        # ✅ Preview first 10 words
        preview = " ".join(narration.split()[:10])
        print(f"[{timestamp:4}s] ✅ {preview}...")

        result = {
            "timestamp": timestamp,
            "scene_summary": narration,
            "image_path": frame_path,
        }
        scene_data.append(result)

        # Save intermediate result
        save_partial_results(scene_data, TEMP_JSON_PATH)

    # Step 4: Save final JSON
    new_json_path = generate_new_json_path()
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json", dir=os.path.dirname(new_json_path))
    with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_file:
        json.dump(scene_data, tmp_file, indent=2, ensure_ascii=False)

    shutil.move(tmp_path, new_json_path)
    print(f"\n✅ Final JSON saved to: {new_json_path}")

    # Optional: Clean up intermediate file
    if os.path.exists(TEMP_JSON_PATH):
        os.remove(TEMP_JSON_PATH)

if __name__ == "__main__":
    main()
