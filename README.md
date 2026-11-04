# LeafGuard implementation starter

## 1. Requirements
- Python 3.10 or 3.11 recommended
- VS Code (or another Python IDE)
- A dataset arranged in one folder per class

## 2. Example dataset layout
```text
leafguard-project/
  app.py
  requirements.txt
  dataset/
    Healthy/
      image001.jpg
    Fungal/
      image002.jpg
    Bacterial/
      image003.jpg
```
Use only relevant leaf-image classes from the project dataset. If the downloaded dataset has nested folders or mixed fruit categories, reorganize/select the relevant images first.

## 3. Install and run
Open a terminal in this folder:
```bash
python -m venv .venv
```
Windows:
```bash
.venv\Scripts\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```
Then:
```bash
pip install -r requirements.txt
streamlit run app.py
```
A local Streamlit URL will appear in the terminal. Open it in your browser.

## 4. Use
1. Choose **Train & Evaluate**.
2. Enter the path to your dataset folder (default `dataset`).
3. Start with 5 epochs to test the pipeline.
4. Review validation metrics and the confusion matrix.
5. Choose **Diagnose a Leaf** and upload a test image.

## Important limitations
- The CNN is a baseline, not a finished or validated model.
- The validation split is not a substitute for a separate held-out test set.
- The severity result is a rough color-based heuristic and can be inaccurate. Do not use it as agricultural treatment advice.
- TensorFlow installation may require a compatible Python version and hardware.
