# Iris Recognition — Project 2 (Biometria, PW)

Iris segmentation and Daugman iris code recognition implemented as a Flask web app.

## Requirements

- Python 3.10+
- Node.js (only if regenerating the report)

## Setup

```bash
cd webapp
pip install -r requirements.txt
```

## Run the web app

```bash
cd webapp
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

## Usage

**Segmentation tab** — upload an eye image; the app detects the pupil and iris boundary, unwraps the iris ring to polar coordinates, and displays the generated iris code.

**Comparison tab** — upload two eye images; the app computes the normalised Hamming distance between their iris codes and decides match / no match against a configurable threshold (default 0.30).

Sliders in the sidebar let you tune ξ (iris threshold divisor), χ (pupil threshold divisor), Gabor frequency, and the decision threshold live.

## Evaluate on MMU Iris Database

Place the MMU Iris Database at `webapp/MMU-Iris-Database/` (folder structure: `1/left/`, `1/right/`, …), then run:

```bash
jupyter notebook evaluation.ipynb
```

The notebook computes genuine/impostor Hamming distance distributions, FAR, FRR, EER, AUC, and saves plots to the project root.

## Project structure

```
webapp/
  app.py              # Flask server
  iris_processor.py   # Core algorithm (segmentation + Daugman iris code)
  requirements.txt
  templates/
    index.html        # Single-page UI
evaluation.ipynb      # Accuracy evaluation on MMU database
```
