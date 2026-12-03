# WISE watermark schemes

Every watermark implementation lives in this folder so generation and detection logic can be reviewed independently from the UI and HTTP server.

## KGW

[`kgw.py`](kgw.py) contains:

- parameter validation;
- deterministic green-list construction;
- the generation-time logits processor;
- the matching z-score detector;
- an explicit compatibility-profile identifier;
- primary-source links and implementation notes.

The active profile is `markllm-kgw-left-time-h1-v1`: one previous-token context, MarkLLM's `time` combination function, a left context window, and CPU-based partition RNG for reproducibility on the current runner. WISE records this profile with every configuration so a detector cannot silently use a different KGW variant.

Run the independent scheme checks from the repository root:

```powershell
python -m unittest -v watermark_schemes.test_kgw
```

## SynthID-Text

[`synthid_text.py`](synthid_text.py) contains parameter validation, an adapter to Transformers' official `SynthIDTextWatermarkingConfig`, and the public training-free weighted-mean detector. The saved profile is `hf-synthid-text-nondistortionary-weighted-mean-v1`.

Generation is deliberately delegated to Transformers through `watermarking_config=`. This keeps watermark reweighting after temperature, top-k, and top-p processing, as required by the public protocol, and constructs fresh context-history state for every independent response. Detection scores continuation tokens only, masks repeated contexts and EOS suffixes, and uses the official weighted-mean statistic. WISE's binary z-threshold is labeled exploratory until calibrated on independent unwatermarked text for the provider's target false-positive rate.

The form starts with Google DeepMind's public 30-key demonstration profile. Those public keys support reproducibility, not production secrecy.

```powershell
python -m unittest -v watermark_schemes.test_synthid_text
```

Primary references:

- https://www.nature.com/articles/s41586-024-08025-4
- https://github.com/google-deepmind/synthid-text
- https://huggingface.co/blog/synthid-text

## SemStamp

[`semstamp.py`](semstamp.py) implements sentence-level LSH hashing, seeded valid-region selection, margin-constrained rejection sampling, and the matching sentence-transition z-test. [`prepare_semstamp.py`](prepare_semstamp.py) downloads the pinned official `AbeHou/SemStamp-c4-sbert` encoder and NLTK sentence splitter into the app's ignored local assets directory. Install `requirements-semstamp.txt` and prepare assets before running this scheme.

WISE records the `wise-semstamp-lsh-cpu-v1` profile. It uses the official encoder but a CPU permutation and the experiment's DistilGPT2 model, not the reference CUDA/fine-tuned OPT generation profile. Its outputs must not be described as interoperable with the reference key or as reproducing the paper's benchmark scores. The token budget is a ceiling: an unfinished final sentence is excluded from detection, and a response with no complete sentence is reported as **insufficient evidence**, not a missed watermark. The default z threshold (2.3) is an exploratory, uncalibrated starting point; providers should calibrate on held-out unwatermarked responses before deployment.

Encoder inference is isolated in `semantic_encoder.py`: the pinned MPNet weights, tokenizer, and attention-mask mean pooling match the Transformer + Mean Pooling fallback used for this checkpoint (which has no `modules.json`). The runtime does not import SentenceTransformer training utilities, Hugging Face datasets, or Parquet. This removes an unnecessary inference dependency; it does not change Windows application-control settings or replace the encoder with a surrogate.

The generator records `bounded-complete-sentence-rejection-v2`: incomplete candidates are retried within the same remaining response-token budget, up to the configured maximum attempts. A final fallback is explicitly recorded, not called a successful watermark. This fixes the earlier premature exit after a single unfinished candidate.

The `skip-rejected-incomplete-embedding-v1` runtime avoids encoding intermediate incomplete candidates, which cannot pass acceptance. It still encodes final fallbacks for the audit record. Unpunctuated prefixes also skip English Punkt segmentation. The attempt limit, mask, margin, sampling parameters, and generation budget are unchanged. Progress callbacks report sentence/attempt numbers; `wise-app/qa_semstamp_speed.py` compares identical seeded output and acceptance metadata with eager encoding.

```powershell
python -m pip install -r requirements-semstamp.txt
python -m watermark_schemes.prepare_semstamp
python -m unittest -v watermark_schemes.test_semstamp
```

Primary references:

- https://arxiv.org/abs/2310.03991
- https://github.com/abehou/SemStamp

New schemes should be added as their own modules with both generation and detection code, an explicit profile/version, validation, and tests.
