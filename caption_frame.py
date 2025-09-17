from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

# Setup BLIP
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
blip_device = "cuda" if torch.cuda.is_available() else "cpu"
blip_model.to(blip_device)
blip_model.eval()

def caption_image(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = blip_processor(images=image, return_tensors="pt").to(blip_device)
    with torch.no_grad():
        out = blip_model.generate(**inputs)
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption
