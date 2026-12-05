# WISE

**Watermark Interpretation and Selection Environment**

WISE is a local browser app for configuring, testing, and comparing **KGW, SynthID-Text, and SemStamp**. Schemes in the same experiment share prompts, generation settings, and one unwatermarked baseline.

![WISE comparison screen](docs/images/wise-comparison.png)

## Quick start

Tested with Python 3.10.11 on Windows using CPU inference. No API key or Node.js build is required.

```bash
git clone https://github.com/paavanmparekh/WISE.git
cd WISE
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
python -m pip install -r requirements.txt
python wise-app/server.py
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). DistilGPT2 downloads on first generation.

Run `python -m watermark_schemes.prepare_semstamp` before using SemStamp and `python -m evaluation.prepare_attacks` before using synonym substitution.

## Workflow

**Setup → Configure → Generate → Evaluate → Compare**

Choose example, C4, or custom prompts, configure your schemes, then generate the shared baseline and each scheme’s watermarked responses. Compare completeness, false-positive rates, text quality, and robustness to token or synonym edits. Use Test Bench for one-off generation or detection. Experiments are saved locally in `wise-app/data/`.

## Code structure

```text
WISE/
├── README.md                  # Installation, workflow, and project guide
├── requirements.txt           # Runtime dependencies
├── requirements-semstamp.txt  # NLTK dependency for semantic and lexical tools
├── wise-app/
│   ├── index.html             # Pages, forms, and navigation
│   ├── app.js                 # Browser state, API calls, and result views
│   ├── styles.css             # Layout and responsive components
│   ├── theme.css              # Colors, typography, and visual styling
│   ├── server.py              # HTTP API, job queue, generation, and persistence
│   ├── test_server.py         # Server and workflow unit tests
│   ├── qa_*.py                # Optional live pipeline and browser checks
│   └── data/                  # Created locally and excluded from Git
│       ├── experiments/       # Saved configurations and generated responses
│       ├── evaluation_artifacts/ # Detailed evaluation results
│       ├── prompt_sets/       # Cached C4 prompts
│       ├── semantic_assets/   # SemStamp encoder and sentence-splitting resources
│       └── evaluation_assets/ # Synonym-substitution resources
├── watermark_schemes/
│   ├── README.md              # Scheme implementation notes and limitations
│   ├── kgw.py                 # KGW generation processor and detector
│   ├── synthid_text.py        # Transformers SynthID-Text adapter and detector
│   ├── semstamp.py            # Sentence-level rejection sampling and detector
│   ├── semantic_encoder.py    # Inference with the pinned SemStamp encoder
│   ├── prepare_semstamp.py    # Downloads SemStamp resources
│   └── test_*.py              # Scheme unit tests
├── evaluation/
│   ├── README.md              # Attack definitions and evaluation notes
│   ├── engine.py              # Completeness, soundness, quality, and robustness
│   ├── comparison.py          # Aligns results across schemes in one experiment
│   ├── attacks.py             # Random token substitution and deletion
│   ├── synonyms.py            # English synonym substitution
│   ├── quality.py             # Conditional perplexity and lexical diversity
│   ├── prepare_attacks.py     # Downloads synonym-substitution resources
│   └── test_*.py              # Evaluation unit tests
├── docs/
│   └── images/
│       └── wise-comparison.png # Example comparison screen
└── usability-review.md        # Nielsen heuristic review and proposed user study
```

See the [scheme notes](watermark_schemes/README.md) and [evaluation notes](evaluation/README.md) for implementation details and limitations. WISE runs local models and stores watermark keys in plaintext, so use demonstration keys.

Author: [Paavan M. Parekh](https://github.com/paavanmparekh)
