# 📁 File: backend/preprocessing/process_webpage_faiss.py

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from uuid import uuid4
import os
import json
import torch
from PIL import Image
from io import BytesIO
import numpy as np
import pickle
import faiss
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModel

# ========== CONFIG ==========
DOWNLOAD_IMAGES = True
IMAGE_DIR = "./images"
FAISS_INDEX_PATH = "./vector_index.faiss"
TEXTS_PATH = "./texts.pkl"
EMBEDDING_DIM = 384  # MiniLM output size

# ========== BLIP SETUP ==========
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model.eval()
blip_device = "cuda" if torch.cuda.is_available() else "cpu"
blip_model.to(blip_device)

# ========== TEXT EMBEDDING MODEL SETUP ==========
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
model = AutoModel.from_pretrained(EMBED_MODEL_NAME).to(blip_device)
model.eval()

# ========== FUNCTIONS ==========
def caption_image_from_url(url):
    try:
        response = requests.get(url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        inputs = blip_processor(images=img, return_tensors="pt").to(blip_device)
        out = blip_model.generate(**inputs)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        return f"[ERROR: Failed to caption image: {e}]"

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]  # First element of output contains token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def get_embedding(text):
    try:
        encoded_input = tokenizer(text, padding=True, truncation=True, return_tensors="pt").to(blip_device)
        with torch.no_grad():
            model_output = model(**encoded_input)
        embedding = mean_pooling(model_output, encoded_input['attention_mask'])
        return embedding.squeeze().cpu().numpy().tolist()
    except Exception as e:
        print(f"[ERROR] Failed to fetch embedding: {e}")
        return [0.0] * EMBEDDING_DIM

def scrape_webpage(url):
    html = requests.get(url).text
    soup = BeautifulSoup(html, 'html.parser')

    headers = ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']
    content_chunks = []

    current_chunk = {
        "id": str(uuid4()),
        "header": "Introduction",
        "content": [],
        "images": [],
        "tables": []
    }

    if DOWNLOAD_IMAGES:
        os.makedirs(IMAGE_DIR, exist_ok=True)

    for elem in soup.body.descendants:
        if elem.name in headers:
            if current_chunk["content"] or current_chunk["images"] or current_chunk["tables"]:
                content_chunks.append(current_chunk)
            current_chunk = {
                "id": str(uuid4()),
                "header": elem.get_text(strip=True),
                "content": [],
                "images": [],
                "tables": []
            }

        elif elem.name == "p" or elem.name == "li":
            text = elem.get_text(strip=True)
            if text:
                current_chunk["content"].append(text)

        elif elem.name == "img":
            src = elem.get("src")
            alt = elem.get("alt", "").strip()
            if src:
                full_url = urljoin(url, src)
                caption = alt if alt else caption_image_from_url(full_url)
                local_path = None
                if DOWNLOAD_IMAGES:
                    try:
                        img_data = requests.get(full_url).content
                        filename = os.path.basename(urlparse(full_url).path)
                        local_path = os.path.join(IMAGE_DIR, filename)
                        with open(local_path, "wb") as f:
                            f.write(img_data)
                    except:
                        pass
                current_chunk["images"].append({"url": full_url, "caption": caption, "local_path": local_path})

    if current_chunk["content"] or current_chunk["images"] or current_chunk["tables"]:
        content_chunks.append(current_chunk)

    return content_chunks

def embed_and_store(chunks):
    all_texts = []
    all_embeddings = []

    for chunk in chunks:
        combined_text = chunk["header"] + "\n" + \
                        "\n".join(chunk["content"]) + "\n" + \
                        "\n".join(img["caption"] for img in chunk["images"])

        embedding = get_embedding(combined_text)
        all_texts.append(combined_text)
        all_embeddings.append(embedding)

    embeddings_np = np.array(all_embeddings).astype("float32")
    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    index.add(embeddings_np)

    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(TEXTS_PATH, "wb") as f:
        pickle.dump(all_texts, f)

    print(f"✅ Inserted {len(all_texts)} chunks into FAISS index.")

# ========== MAIN ==========
if __name__ == "__main__":
    urls = [
        "https://www.adventuresofjellie.com/india/red-fort-guide-delhi?utm_source=chatgpt.com",
        "https://delhitourguide.medium.com/red-fort-delhi-tour-guide-b5d7452c56ce"
    ]
    all_chunks = []
    for url in urls:
        print(f"[INFO] Scraping: {url}")
        chunks = scrape_webpage(url)
        all_chunks.extend(chunks)

    print("[INFO] Embedding and storing to FAISS...")
    embed_and_store(all_chunks)
