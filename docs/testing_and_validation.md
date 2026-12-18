# Phase 9 local QA

Use the existing project root, including its trailing space if entering the path manually.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip check
python -m compileall -q app.py src ui qa tests
python -m qa.audit
python -m pytest -q
python -m streamlit run app.py --server.headless true
```

Open http://127.0.0.1:8501. If occupied use the existing project instance or append --server.port 8502. The read-only audit runs with Python assertions enabled. It verifies the Phase 8 hashes, reconstructs cleaning and RFM in memory, compares all customer assignments and regenerates expected neighbor order in small batches. All product API results are checked against the stored catalog and evidence. It also reconstructs historical cohorts and compares the aggregate evaluation files. The older suite includes isolated experimental model fits for reproducibility. Production models are loaded read-only.

For notebook review select shopper-spectrum, check approved model hashes and valid experiment caches, restart the kernel and run all cells. Earlier analytical sections generate report files. The approved segmentation section uses the read-only snapshot loader. Keep validated checkpoints with their matching code and inputs to avoid recomputation. Run the hash audit again after execution.

## Manual smoke sequence

Use the dashboard shortcuts, predict all four examples, edit a field and reset. Search WHITE HANGING HEART T-LIGHT HOLDER, explore 21733 and clear. Resolve HEART T-LIGHT HOLDER by code. Inspect 21655 and verify the separate fallback group. Compare Outside UK to the full geographic totals, download and compare the aggregate file, then filter products for POPCORN HOLDER. Rotate, zoom and hide one 3D trace. Inspect the cosine tab and About expanders. Repeat with different profiles in two tabs. Check mobile widths with the sidebar collapsed. See reports/phase9_verification.md for evidence and limits.
