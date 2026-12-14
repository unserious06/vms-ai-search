# Embedding with clip (ViT-B/32) for image/text embeddings 

import torch
import clip
from PIL import Image
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def get_embedding(image_input):
    if isinstance(image_input, str):
        image = Image.open(image_input)
    else:
        image = image_input
    image = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.encode_image(image)
        # normalize: critical for CLIP to work correctly
        embedding = F.normalize(embedding, dim=-1)
    return embedding

def get_text_embedding(text):
    with torch.no_grad():
        tokens = clip.tokenize([text]).to(device)
        embedding = model.encode_text(tokens)
        # normalize text embedding too
        embedding = F.normalize(embedding, dim=-1)
    return embedding

def similarity_score(emb1, emb2):
    return torch.cosine_similarity(emb1, emb2).item()