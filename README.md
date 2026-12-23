# Resume Matcher AI — Week 1 Project Setup

A reproducible Python project that creates a synthetic dataset for a future resume-to-job matching system. The dataset is fictional and contains no real candidate personal information.

## Dataset contents

Running the generator creates three JSON Lines (`.jsonl`) files:

- `data/synthetic/candidates.jsonl` — 300 synthetic candidates.
- `data/synthetic/jobs.jsonl` — 60 synthetic job postings.
- `data/synthetic/applications.jsonl` — 1,200 synthetic application outcomes.

All timestamps fall within the six-month period from 2025-01-01 through 2025-06-30 (UTC). Candidate profiles include a mix of fresh graduates, different experience levels, sparse skill lists, mixed skill casing, and aliases such as `Node.js` / `NodeJS`.

## 3-step local setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install pinned dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Generate the dataset and run tests

```bash
python -m matcher.data_gen --seed 42
python -m pytest -q
```

If running from the repository root without installing the package, set the source directory on the Python path first:

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

macOS / Linux:

```bash
export PYTHONPATH=src
```

Then run the two commands above. The generator defaults to `data/synthetic` and seed `42`.

## Reproducibility

The generator uses a local `random.Random(seed)` instance rather than global random state. Re-running it with the same seed produces identical records and byte-identical JSONL files. The test suite checks both conditions.

## Repository structure

```text
resume-matcher-ai/
├── src/matcher/
│   ├── __init__.py
│   ├── data_gen.py
│   ├── taxonomy/
│   ├── ranking/
│   ├── safety/
│   └── api/
├── tests/test_data_gen.py
├── data/synthetic/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Git workflow for the Week 1 task

Create the required feature branch before making the internship submission:

```bash
git checkout -b feat/w1-repo-bootstrap
git add .
git commit -m "Set up reproducible Week 1 ML repository"
git push -u origin feat/w1-repo-bootstrap
```

Open a Pull Request from `feat/w1-repo-bootstrap` into `main`. Review the changes, merge the PR, and submit the repository URL and PR URL in the internship Work Area. Do not claim a PR is merged until GitHub confirms it.
