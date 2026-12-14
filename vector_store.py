import faiss
import numpy as np
import pickle
import os

DIMENSION = 512
INDEX_PATH = "vector_store.index"
METADATA_PATH = "vector_store_metadata.pkl"


class VectorStore:
    def __init__(self):
        # IndexFlatIP = inner product = cosine similarity when vectors are normalized
        self.index = faiss.IndexFlatIP(DIMENSION)
        self.metadata = []

    def add(self, embedding, camera_id, timestamp,
            track_id=None, label=None, bbox=None,
            dominant_colors=None, appearance_description=None, crop_b64=None):
        vector = embedding.cpu().detach().numpy().astype("float32")
        self.index.add(vector)
        self.metadata.append({
            "camera_id": camera_id,
            "timestamp": timestamp,
            "track_id": track_id,
            "label": label,
            "bbox": bbox,
            "dominant_colors": dominant_colors or [],
            "appearance_description": appearance_description,
            "crop_b64": crop_b64
        })

    def search(self, query_embedding, top_k=5,
               start_time=None, end_time=None, label_filter=None):
        vector = query_embedding.cpu().detach().numpy().astype("float32")
        scores, indices = self.index.search(vector, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if start_time and meta["timestamp"] < start_time:
                continue
            if end_time and meta["timestamp"] > end_time:
                continue
            if label_filter and meta["label"] != label_filter:
                continue
            results.append({
                "camera_id": meta["camera_id"],
                "timestamp": meta["timestamp"],
                "track_id": meta["track_id"],
                "label": meta["label"],
                "bbox": meta["bbox"],
                "dominant_colors": meta.get("dominant_colors", []),
                "appearance_description": meta.get("appearance_description"),
                "similarity": round(float(score), 4),
                "crop_b64": meta.get("crop_b64")
            })
        return results

    def save(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"Saved index with {self.index.ntotal} entries")

    def load(self):
        if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(METADATA_PATH, "rb") as f:
                self.metadata = pickle.load(f)
            print(f"Loaded index with {self.index.ntotal} entries")
        else:
            print("No existing index found, starting fresh")