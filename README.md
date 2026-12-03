# WISE

**Watermark Interpretation and Selection Environment**

WISE is a browser-based application that helps LLM providers configure, test, and compare text-watermarking schemes. It brings the full workflow into one place: **Setup → Configure → Generate → Evaluate → Compare**.

One experiment can contain KGW, SynthID-Text, and SemStamp. Each scheme has its own configuration and watermarked responses, while the experiment shares the prompts, generation settings, and unwatermarked baseline.

![WISE comparing watermarking schemes](docs/images/wise-comparison.png)

*Example comparison screen from a saved 10-prompt experiment.*

## What you can do

- Configure multiple watermarking schemes within one experiment.
- Generate an unwatermarked baseline once and reuse it across schemes.
- Test **completeness** (detection on watermarked text), **soundness** (false alarms on unwatermarked text), **quality**, and **robustness**.
- Inspect paired responses, detector decisions, and highlighted attack edits.
- Try random token substitution, token deletion, and English synonym substitution.
- Use Test Bench to generate a pair for a new prompt or run a detector on your own text.
- Compare two or more different schemes under the same experiment.
- Save progress, reopen experiments, or delete them.

## Quick start

### 1. Clone and install

The project has been tested with **Python 3.10.11 on Windows**, using CPU inference. A modern browser is required. No Node.js build, API key, or paid LLM service is needed. The Python dependencies are pinned in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/paavanmparekh/WISE.git
cd WISE
python -m venv .venv
```

Activate the environment in **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on **macOS / Linux**:

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Prepare optional resources

Run these commands from the repository root, with an internet connection:

```bash
# Required before using SemStamp: sentence encoder and sentence-splitting data.
python -m watermark_schemes.prepare_semstamp

# Required before using the synonym attack: WordNet and English POS-tagging data.
python -m evaluation.prepare_attacks
```

You can skip these downloads to start with KGW or SynthID-Text and token-level attacks. SemStamp downloads a separate encoder and can take substantially longer to generate because it repeatedly samples candidate sentences.

### 3. Start WISE

```bash
python wise-app/server.py
```

Open **[http://127.0.0.1:4173](http://127.0.0.1:4173)**. Keep the terminal running; press `Ctrl+C` to stop the application.

The default generation model is **DistilGPT2**. Its weights are downloaded from Hugging Face on first generation and then cached. Selecting C4 prompts also downloads and caches a prompt set on first use. The built-in example prompts do not need a dataset download.

## Walk through an experiment

1. **Setup:** Create an experiment. Choose example prompts, C4 RealNewsLike prompts, or your own prompt file. Set the response length and sampling parameters. C4 and custom sets support 1–499 prompts; the example set contains eight. The seed controls repeatable sampling and is separate from a watermark key.
2. **Configure:** Add a scheme and save its parameters. You can add the other schemes to the same experiment and switch between them.
3. **Generate:** Generate the baseline, then generate watermarked responses for each scheme. Both use the prompts and settings from Setup. Review the responses side by side.
4. **Evaluate:** Select a scheme and run its property tests. Quality uses conditional perplexity and lexical diversity; robustness runs the detector again after text edits. Test Bench provides separate one-off checks.
5. **Compare:** Choose at least two different schemes and show their results. Open a property for more detail. Missing or incompatible results are identified rather than displayed as zero.

You can save an experiment without completing evaluation or comparison. Changing a configuration requires regenerating the affected responses before using its new results.

## Code structure

```text
WISE/
├── README.md                  # Installation, workflow, and project guide
├── requirements.txt           # Runtime dependencies
├── requirements-semstamp.txt  # NLTK dependency used by semantic/lexical tools
├── wise-app/
│   ├── index.html             # Pages, forms, and navigation
│   ├── app.js                 # Browser state, API calls, and result views
│   ├── styles.css             # Layout and responsive components
│   ├── theme.css              # Colors, typography, and visual styling
│   ├── server.py              # HTTP API, job queue, generation, and persistence
│   ├── test_server.py         # Server and workflow unit tests
│   ├── qa_*.py                # Opt-in live pipeline and browser checks
│   └── data/                  # Created locally; not included in Git
├── watermark_schemes/
│   ├── kgw.py                 # KGW generation processor and detector
│   ├── synthid_text.py        # Transformers SynthID-Text adapter and detector
│   ├── semstamp.py            # Sentence-level rejection sampling and detector
│   ├── semantic_encoder.py    # Pinned SemStamp encoder inference
│   ├── prepare_semstamp.py    # Downloads SemStamp resources
│   └── test_*.py              # Scheme tests
├── evaluation/
│   ├── engine.py              # Completeness, soundness, quality, robustness
│   ├── comparison.py          # Aligns results across schemes in an experiment
│   ├── attacks.py             # Random token substitution and deletion
│   ├── synonyms.py            # English synonym substitution
│   ├── quality.py             # Conditional perplexity and lexical diversity
│   ├── prepare_attacks.py     # Downloads synonym-attack resources
│   └── test_*.py              # Evaluation tests
├── docs/images/               # README screenshot
└── usability-review.md        # Nielsen heuristic review and proposed user study
```

The browser calls the Python API. The server runs generation and evaluation jobs in a background worker, calls the relevant scheme/evaluation modules, and saves JSON records locally. Scheme implementations are separate from the interface so generation and detection can be inspected independently.

See the [scheme implementation notes](watermark_schemes/README.md) and [attack definitions](evaluation/README.md) for protocol details and limitations.

## Tests

Run the unit tests from the repository root:

```bash
python -m unittest discover -s watermark_schemes -p "test_*.py" -q
python -m unittest discover -s evaluation -p "test_*.py" -q
python -m unittest discover -s wise-app -p "test_server.py" -q
```

These tests use synthetic inputs and mocks; they do not require downloading model weights or running the server.

For a live generation-to-comparison check, start WISE in another terminal, then run:

```bash
python wise-app/qa_pipeline.py --schemes KGW SYNTHID_TEXT --tokens 100
```

The live check downloads the base model if needed and creates a temporary experiment. It attempts to remove that experiment when it exits. Add `--keep` to retain a successful run. If a job is still active, cleanup can be deferred; inspect it in WISE before deleting it. After preparing the optional resources, omit `--schemes` to include all three schemes, or add `--synonyms` to test the synonym attack.

Browser QA scripts additionally require Playwright and an installed Google Chrome browser. They are optional and are not part of the runtime installation.

## Local data and settings

| Location or setting | Purpose |
| --- | --- |
| `wise-app/data/experiments/` | Saved experiments, configurations, and generated responses |
| `wise-app/data/evaluation_artifacts/` | Detailed evaluation results |
| `wise-app/data/prompt_sets/` | Downloaded C4 prompt cache |
| `wise-app/data/semantic_assets/` | SemStamp encoder and sentence-splitting resources |
| `wise-app/data/evaluation_assets/` | Synonym-attack resources |
| `WISE_PORT` | Optional server port; default `4173` |
| `WISE_MODEL_ID` | Optional compatible Hugging Face causal-model ID; default `distilgpt2` |

All `wise-app/data/` contents are excluded from Git. Back up that directory if you want to keep your experiments. Using another model is an advanced option and has not been validated for every scheme.

## Troubleshooting

- **The page cannot connect:** Start `python wise-app/server.py` and use the HTTP address above, not `index.html` directly.
- **The port is already in use:** Stop the other WISE process, or set `WISE_PORT` before starting the server.
- **The first generation is slow:** The model may still be downloading or loading. Watch the terminal for progress or errors.
- **SemStamp resources are missing:** Run `python -m watermark_schemes.prepare_semstamp` from the repository root in the same Python environment.
- **The synonym attack cannot run:** Run `python -m evaluation.prepare_attacks` once with internet access.
- **C4 is unavailable:** Use the example prompts or a custom prompt file while the dataset service is unreachable.
- **A short SemStamp response cannot be scored:** Its detector needs complete sentence transitions. Try a longer response; insufficient evidence is not the same as a negative detection.

## Scope and limitations

- This implementation runs local white-box models on CPU. It does not watermark responses from hosted black-box APIs such as ChatGPT or Claude.
- Open-ended text continuation is the implemented task. Other task names shown in the interface are disabled previews.
- KGW uses a one-token-context MarkLLM-compatible profile. SynthID-Text uses Transformers generation and a training-free detector profile. SemStamp is a CPU adaptation using the official pinned sentence encoder and DistilGPT2, not a reproduction of the paper's benchmark setup.
- Detection thresholds are configurable; they are not calibrated guarantees for every model or workload. SynthID-Text's initial keys are public demonstration keys.
- Perplexity is a proxy for text quality, not a measure of factual correctness or a human quality rating. Random and synonym edits do not cover all possible attacks.
- Watermark keys are stored in plaintext in local experiment records. Use demonstration keys, not production secrets. The server is for local use and has no production authentication.
- The project includes an internal Nielsen heuristic review. A participant study is proposed future work; no participant-study results are claimed.

## References and acknowledgements

WISE integrates existing watermarking methods; its contribution is the configuration, interpretation, and comparison interface.

- **KGW:** [A Watermark for Large Language Models](https://proceedings.mlr.press/v202/kirchenbauer23a.html); [MarkLLM](https://github.com/THU-BPM/MarkLLM).
- **SynthID-Text:** [Scalable watermarking for identifying large language model outputs](https://www.nature.com/articles/s41586-024-08025-4); [Google DeepMind implementation](https://github.com/google-deepmind/synthid-text).
- **SemStamp:** [SemStamp: A Semantic Watermark with Paraphrastic Robustness for Text Generation](https://arxiv.org/abs/2310.03991); [reference implementation](https://github.com/abehou/SemStamp).
- **Prompts:** [AllenAI C4](https://huggingface.co/datasets/allenai/c4), RealNewsLike validation passages.
- **Usability review:** [Nielsen's ten usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/).

Author: [Paavan M. Parekh](https://github.com/paavanmparekh).
