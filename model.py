import clip
import numpy as np
import torch
from PIL import Image

BATCH = 32


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class ClipEncoder:
    #turns images and texts into vectors that can be compared: similar things, close vectors
    def __init__(self, name: str = "ViT-B/32", device: str = "auto"):
        self.device = best_device() if device == "auto" else device
        #load on cpu first: keeps float32, so every device gives the same result
        network, self.to_input = clip.load(name, device="cpu")
        self.network = network.to(self.device)

    def images(self, frames: list) -> np.ndarray:
        #frames in RGB, not in the BGR that opencv uses
        inputs = torch.stack([self.to_input(Image.fromarray(frame)) for frame in frames])
        return self._vectors(self.network.encode_image, inputs)

    def texts(self, sentences: list) -> np.ndarray:
        return self._vectors(self.network.encode_text, clip.tokenize(sentences))

    def _vectors(self, encode, inputs: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            parts = [encode(part.to(self.device)).cpu() for part in inputs.split(BATCH)]
        vectors = torch.cat(parts).numpy().astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
