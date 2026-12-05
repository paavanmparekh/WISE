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
├── requirements.txt           # Runtime dependencies
├── wise-app/
│   ├── index.html             # Pages and forms
│   ├── app.js                 # Browser state, API calls, and results
│   ├── styles.css             # Layout and components
│   ├── theme.css              # Colors and typography
│   ├── server.py              # API, background jobs, and persistence
│   ├── test_server.py         # Server tests
│   ├── qa_*.py                # Optional live and browser checks
│   └── data/                  # Local experiments, results, and caches
├── watermark_schemes/         # KGW, SynthID-Text, and SemStamp
├── evaluation/                # Metrics, text edits, and comparison
├── docs/images/               # README screenshot
└── usability-review.md       # Heuristic review and proposed study
```

See the [scheme notes](watermark_schemes/README.md) and [evaluation notes](evaluation/README.md) for implementation details and limitations. WISE runs local models and stores watermark keys in plaintext, so use demonstration keys.

Author: [Paavan M. Parekh](https://github.com/paavanmparekh)
