import os
import faiss
import pickle
import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer, AutoModel

# ========== CONFIG ==========
FAISS_INDEX_PATH = r"C:\Users\shash\OneDrive\Desktop\code\HawaMahal\preprocessing\vector_index.faiss"
TEXTS_PATH = r"C:\Users\shash\OneDrive\Desktop\code\HawaMahal\preprocessing\texts.pkl"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ========== SETUP ==========
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
model = AutoModel.from_pretrained(EMBED_MODEL_NAME).to(device)
model.eval()

# ========== FUNCTIONS ==========
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def get_top_k_context(image_path: str, k: int = 1) -> str:
    try:
        from narrating_agent.caption_frame import caption_image
        caption = caption_image(image_path)

        encoded_input = tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            model_output = model(**encoded_input)
        embedding = mean_pooling(model_output, encoded_input['attention_mask'])
        embedding_np = embedding.cpu().numpy().astype("float32")

        index = faiss.read_index(FAISS_INDEX_PATH)
        _, I = index.search(embedding_np, k)

        with open(TEXTS_PATH, "rb") as f:
            all_texts = pickle.load(f)

        top_k_chunks = [all_texts[i] for i in I[0]]
        return "\n\n".join(top_k_chunks)

    except Exception as e:
        return f"[ERROR retrieving context: {e}]"