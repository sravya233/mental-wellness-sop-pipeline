# Mental Wellness Crisis Response SOP Pipeline

Deterministic, schema-enforced, RAG-grounded multi-stage pipeline for generating and auditing an Engineering College Mental Wellness Crisis Response Standard Operating Procedure (SOP).

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit + 13 fault-injection tests
pytest -v

# Run full pipeline in deterministic offline mock mode
python -m sop_pipeline --mode both --provider mock --config configs/engineering_college.yaml --output-dir outputs/run_full

# Run generation-only mode
python -m sop_pipeline --mode generate --provider mock --config configs/engineering_college.yaml --output-dir outputs/run_gen

# Run audit-only mode on existing drafts
python -m sop_pipeline --mode audit --provider mock --config configs/engineering_college.yaml --output-dir outputs/run_gen
```
