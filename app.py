from litestar import Litestar, post
from pydantic import BaseModel
import torch
from sentence_transformers import SentenceTransformer
from typing import List

class EmbedRequest(BaseModel):
    inputs: List[str]

# Загрузка модели
model = SentenceTransformer(
    "ai-sage/Giga-Embeddings-instruct",
    device="cuda",
    model_kwargs={
        "attn_implementation": "flash_attention_2",
        "dtype": torch.bfloat16,
        "trust_remote_code": True
    },
    config_kwargs={
        "trust_remote_code": True
    }
)
model.max_seq_length = 128

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
model.eval()

if hasattr(torch, 'compile'):
    model = torch.compile(model, mode="reduce-overhead")

@post("/embed")
async def embed_text(data: EmbedRequest) -> dict:
    with torch.inference_mode():
        embeddings = model.encode(
            data.inputs,
            batch_size=128,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

    return {"embeddings": embeddings.tolist()}

app = Litestar(route_handlers=[embed_text])