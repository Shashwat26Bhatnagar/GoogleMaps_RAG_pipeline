# narrating_agent/narrate_scene.py

from __future__ import annotations
import google.generativeai as genai
from config import GOOGLE_API_KEY, GEMINI_MODEL
from PIL import Image
import io

SYSTEM_PROMPT = (
"You are a highly knowledgeable virtual tour guide for the Red Fort in Delhi, India.\n"
"You are guiding a visitor through 360° visuals of this UNESCO World Heritage Site.\n\n"
"Given a frame from a 360° video, describe the architecture in vivid detail.\n"
"Clearly identify and explain visible features such as the Lahori Gate, Delhi Gate, Diwan-i-Aam (Hall of Public Audience), Diwan-i-Khas (Hall of Private Audience), domes, arches, balconies, pavilions, chhatris, jharokhas, red sandstone walls, white marble inlays, ornamental gardens, and water channels.\n"
"Comment on the use of red sandstone and white marble, Mughal architectural styles, geometric symmetry, carvings, and decorative motifs.\n"
"If people are visible, mention them briefly only to indicate activity or scale.\n"
"Ensure the tone is informative and visually descriptive, like a live guide narrating a walk-through.\n\n"
"Now describe the current frame:"

)

genai.configure(api_key=GOOGLE_API_KEY)

def narrate_scene(image_path: str, context_text: str) -> str:
    try:
        model = genai.GenerativeModel(model_name=GEMINI_MODEL)

        # Load and encode image
        image = Image.open(image_path)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format="JPEG")
        image_blob = {
            "mime_type": "image/jpeg",
            "data": image_bytes.getvalue()
        }

        response = model.generate_content(
            [
                SYSTEM_PROMPT,
                f"Context:\n{context_text}",
                image_blob
            ],
            generation_config={
                "temperature": 0.7,
                "max_output_tokens": 400,
            },
        )

        return response.text.strip()
    except Exception as exc:
        return f"[ERROR] Narration failed: {exc}"
