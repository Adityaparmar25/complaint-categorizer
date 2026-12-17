# Installation and troubleshooting guide

## Section A: Running the standalone Windows 11 package

No Python installation, virtual environment, or internet connection is required.

1. Copy the entire `ComplaintCategorizer/` folder to a local directory on your Windows 11 machine (for example `Desktop\ComplaintCategorizer`). Keep `ComplaintCategorizer.exe` inside that folder alongside `_internal/`.
2. Double-click `ComplaintCategorizer.exe` to launch.
3. Because this is an unsigned local executable, Windows Defender SmartScreen may display "Windows protected your PC". Click More info and then Run anyway.
4. Your browser opens at `http://127.0.0.1:8501` (or `8502` to `8520` if `8501` is already in use).

## Section B: Troubleshooting

| Issue | Cause | Resolution |
| --- | --- | --- |
| Port 8501 is busy | Another local service or app instance is using port 8501. | The launcher scans ports 8501 to 8520 and picks the next free local port. Check the console window for the exact `http://127.0.0.1:<port>` URL. |
| Browser did not open automatically | Default browser settings or startup delay. | Copy the `http://127.0.0.1:<port>` URL printed in the console window and paste it into Edge or Chrome. |
| Corrupted or empty `.xlsx` / `.csv` error | Password protected Excel file, corrupted ZIP header, or 0 row sheet. | Save the file as a standard unencrypted `.xlsx` or `.csv` in Excel and verify the selected sheet has at least 1 non-empty complaint row. |
| Wrong or missing complaint column | Custom column header in uploaded file. | Use the complaint description column dropdown in Step 2 to select the column containing complaint text. |
| Antivirus warning or slow first launch | Endpoint security scanning local PyInstaller binaries. | Add the local `ComplaintCategorizer/` folder to your Windows Security exclusion list if startup is delayed or blocked. |

## Section C: Optional developer setup and retraining from source

If authorized newly verified categories are added to the raw dataset later, developers can retrain from source on Windows 11 (Python 3.13.5):

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run Phases 1 to 4 pipeline
python src/data_prep.py --input "data/raw/Consumer Complain.xlsx" --out-dir "data/processed" --report "reports/phase1_dataset_audit.md"
python src/train_baseline.py
python src/train_semisupervised.py
python src/novelty_clustering.py

# 4. Run functional and security test suite
pytest -v

# 5. Rebuild standalone Windows package
python build_windows.py
```
