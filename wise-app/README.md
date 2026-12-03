# WISE

For installation, dependencies, and a first experiment, start with the [repository README](../README.md). This page contains additional implementation and QA notes.

WISE is a local browser application for running matched text-watermark experiments. One experiment owns a shared prompt snapshot and one unwatermarked baseline. Each configured scheme gets its own watermarked generation and evaluation; Compare places eligible schemes from that same experiment side by side.

## Run

From the repository's `wise-app` directory:

```powershell
python server.py
```

Open `http://127.0.0.1:4173`. Generation loads the white-box model on first use. Records are stored locally in `data/experiments/`; deleting an experiment removes its saved record and evaluation artifacts.

## Pipeline

1. **Setup:** Name the experiment, choose the prompt source and count, and set generation parameters. The default model is `distilgpt2`, with an optional `WISE_MODEL_ID` override for a compatible causal model.
2. **Configure:** Add KGW, SynthID-Text, or SemStamp once per experiment. Each scheme exposes bounded parameters and a scheme-specific secret key. Changing a saved configuration requires regenerating its outputs.
3. **Generate:** Create the baseline once, then generate each scheme from the same prompts and decoding setup. KGW and SynthID-Text use the configured response-token budget. SemStamp uses it as a ceiling because its sentence-level rejection sampler may stop at the last complete sentence.
4. **Evaluate:** Run completeness, soundness, quality, and robustness for the active scheme. Test Bench provides separate one-off generation and detector checks without altering the saved benchmark.
5. **Compare:** Select two or more *different schemes* in the experiment. A four-property overview shows detection, false alarms, quality change, and the range of detection after matched attacks together; each row opens its detailed evidence. WISE aligns only current, matched evidence and identifies missing or non-comparable results instead of ranking schemes universally. The quality detail shows realized mean response lengths, which can differ for SemStamp despite a shared token ceiling.

Save experiment stores the current progress and returns to the experiment list. Neither generation nor evaluation is required. Adding an ungenerated scheme does not prevent saving existing responses. Workflow indicators reflect the actual completed work; saved does not mean that every scheme has been evaluated. Completed stages retain their indicators when the sidebar is collapsed.

## Interface

`styles.css` owns layout and `theme.css` owns the product palette and component finishes. The visual references are the [MLflow tracking interface](https://mlflow.org/docs/latest/ml/tracking/) and [Hugging Face model catalog](https://huggingface.co/models): neutral work surfaces, compact controls, and restrained color. WISE uses blue for actions and selection, green only for completion, and amber/red for warnings and errors. Selection is also expressed by border weight and `aria-pressed`, not redundant Selected/Not added badges.

Interface copy names the data, action, or state. Numeric limits, detector limitations, and recovery instructions are retained; development notes and promotional descriptions are not displayed.

The Task menu also lists disabled summarization, translation, question-answering, and dialogue previews for presentations. No generation or evaluation implementation for those tasks is provided; the executable task remains text continuation. The random seed controls generation sampling (seed plus prompt index), not the secret watermark key.

SemStamp progress reports sentence and attempt numbers. Its CPU rejection sampler still uses the configured attempt limit; it is not silently lowered for speed. Unfinished candidates skip encoder inference unless they are the final fallback, and unpunctuated token prefixes skip sentence segmentation. `python qa_semstamp_speed.py` checks identical seeded outputs and acceptance metadata against eager candidate encoding. One warm 64-token/8-attempt fixture reduced encoder calls from 25 to 17 and measured 21.014 versus 19.209 seconds; this is not a general latency guarantee.

Evaluation and Compare share compact segmented selectors. Evaluation tests can be visited in any order; completion is indicated without locking navigation. The bottom action continues to comparison (or explains why a second scheme is needed) alongside Save experiment. Test Bench rejects empty submissions, preserves text on errors, and invalidates a detector decision when its input changes. See `../usability-review.md` for the ten-heuristic design review and a proposed participant-study protocol; this review is not a substitute for a usability study.

## Scheme implementations

The independently inspectable implementations and tests are under `../watermark_schemes/`:

- `kgw.py`: keyed green-list logit bias and z-score detector.
- `synthid_text.py`: Transformers SynthID-Text logits processor and training-free detector profile.
- `semstamp.py`: CPU-adapted sentence-level semantic locality-sensitive hashing, rejection sampling, and sentence-transition detector. Download its pinned encoder assets before running SemStamp if the machine will be offline; see `../watermark_schemes/prepare_semstamp.py`. The pinned encoder is `AbeHou/SemStamp-c4-sbert`. This local DistilGPT2 profile is an exploratory adaptation, not a reproduction of the paper's model or benchmark results. Short outputs may have too few complete sentence transitions to score; WISE reports that as insufficient evidence rather than a negative detection.

The UI's statistical thresholds are configurable, not calibrated guarantees for an arbitrary provider workload. The quality score is conditional perplexity under the base model, not a human quality judgment. Random token edits are reproducible stress tests, not an exhaustive robustness claim. Watermark keys currently reside in local experiment records in plaintext; do not use production secrets in this version.

Robustness also supports English synonym substitution. Run `python -m evaluation.prepare_attacks` from the repository root to prepare its local WordNet/POS data. Word-based requested and actual edit rates are reported separately from token attacks, with highlighted replacements and detector decisions. See `../evaluation/README.md` for the exact definition and limitations. SemStamp uses an inference-only encoder loader so unnecessary training/data libraries cannot prevent generation.

## Tests

From the repository root:

```powershell
python -m unittest discover -s watermark_schemes -p 'test_*.py' -q
python -m unittest discover -s evaluation -p 'test_*.py' -q
```

From the repository's `wise-app` directory:

```powershell
python -m unittest test_server -q
python qa_pipeline.py
```

`qa_pipeline.py` exercises the live local service and removes its temporary experiment unless `--keep` is supplied.

`python qa_product_ui.py` creates and deletes its own study to check saving before generation, skipping evaluation, switching to an ungenerated scheme, retrying a failed save, and the desktop/mobile interface. Browser checks require Playwright and Chrome; local QA dependencies live in the ignored `.qa-deps/` directory.
