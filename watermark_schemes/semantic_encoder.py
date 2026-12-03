"""Inference-only loader for the pinned SemStamp MPNet encoder.

The official checkpoint contains a Transformer, not a modules.json pipeline.
SentenceTransformer therefore applies its Transformer + masked mean pooling
fallback. Reproduce that inference path without optional training/dataset code.
No OS policy, native DLL, or model weights are modified.
"""
from pathlib import Path

import torch


def masked_mean_pool(token_embeddings, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand_as(token_embeddings).to(token_embeddings.dtype)
    return (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class PinnedSentenceEncoder:
    def __init__(self, snapshot: str | Path):
        from transformers import AutoModel, AutoTokenizer
        snapshot = Path(snapshot)
        if (snapshot / 'modules.json').exists():
            raise ValueError('Unexpected sentence-encoder pipeline; validate its pooling before use.')
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False).to('cpu').eval()
        if self.model.config.model_type != 'mpnet':
            raise ValueError('The pinned SemStamp encoder must be MPNet.')
        self.max_length = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)

    def get_sentence_embedding_dimension(self):
        return self.model.config.hidden_size

    def encode(self, texts, show_progress_bar=False):
        del show_progress_bar
        batch = self.tokenizer([text.strip() for text in texts], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors='pt')
        with torch.inference_mode():
            embeddings = self.model(**batch).last_hidden_state
            pooled = masked_mean_pool(embeddings, batch['attention_mask'])
        return pooled.cpu().numpy()
