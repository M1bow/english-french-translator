# English–French Statistical Machine Translator

A statistical machine translation (SMT) pipeline from English to French featuring a **Trigram Language Model with Viterbi decoding**, **POS-based reordering**, evaluation scripts, and an interactive **Streamlit UI**.

## Project Structure

```text
translator/
├── app.py                # Streamlit web interface
├── lm.py                 # N-gram / Trigram Language Model & Viterbi decoder
├── translate.py          # Candidate translation selection & POS reordering
├── preprocess.py         # Text preprocessing utilities
├── evaluate.py           # Translation accuracy evaluation
├── demo.ipynb            # Walkthrough notebook
└── data/
    ├── dictionary.csv    # Bilingual dictionary
    ├── french_corpus.zip # Compressed French corpus (unzip before running)
    └── test_sentences.csv
```

## Setup & Installation

1. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Extract the French corpus:**
   Unzip `data/french_corpus.zip` directly into `data/` so `data/french_corpus.txt` is available:
   ```powershell
   Expand-Archive -Path translator/data/french_corpus.zip -DestinationPath translator/data -Force
   ```

## Usage

### Run the Streamlit UI

```powershell
streamlit run translator/app.py
```

### Run Evaluation

```powershell
python translator/evaluate.py
```
