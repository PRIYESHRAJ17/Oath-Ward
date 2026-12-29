# OathWard Curated Stage Demo Pack (100% Synthetic)

Regenerate cleanly at any time via:
```powershell
.\.venv\Scripts\python.exe tools\generate_demo_pack.py
```

Verify the canonical Judge Bundle strictly offline with zero external dependencies:
```powershell
.\.venv\Scripts\python.exe oathward_verify.py --strict --trusted-key demo_pack\node_public_key.json --bundle demo_pack\judge_bundle.json
```

Run the full offline stage pre-flight check:
```powershell
.\.venv\Scripts\python.exe tools\stage_preflight.py
```
