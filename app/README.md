# Desktop host and web demo

This directory provides two interaction entry points:

- **Desktop host (recommended):** double-click `run.bat` in the repository root on Windows 10/11.
- **Streamlit web demo (optional):** `streamlit run app/demo.py --server.port 8501`

Both read `config/model_config.yaml` and use the profile named by `active_profile` by default.

## Before you start

1. Install dependencies: `python -m pip install -r requirements.txt`.
2. Build the retrieval index once: `python scripts/ingest_rules.py --rebuild-only`.
3. If you use a local inference endpoint, confirm it is reachable, for example with `curl http://127.0.0.1:11434/v1/models`.
4. If you use a remote endpoint, set `profiles.remote_vl.base_url` and `model` to your own service. Remote start/release controls are disabled by default; see the root README for how to enable them.

## Desktop host features

- **Input:** built-in synthetic samples, local image drag-and-drop, single-frame USB camera capture, and ROI highlighting.
- **Scene modes:** `workstation` and `meeting_table`.
- **RAG toggle:** when enabled, runs visual screening plus rule retrieval; when disabled, uses the static baseline manual `manuals/desk_manual_v1.md`.
- **Result panel:** annotated 2D image, timing metrics, structured step table, matched-rule summary, and the standard `WorkflowPlan` JSON.
- **Capture panel:** `--capture-only` opens the offline capture view without a health check or inference connection. It supports device scanning, sharpness-based frame selection, scene classification (including `objects_check`), and opening the save folder. On Windows, opening the folder uses `QDesktopServices`.

## Web demo features

The left sidebar selects the image source (synthetic sample, local upload, or browser camera), scene mode, and RAG toggle. The right panel shows the annotated image, metrics, step table, matched rules, and JSON. Browser camera capture requires a secure context (`http://localhost` or `http://127.0.0.1`).

## Troubleshooting

| Symptom | Action |
| :--- | :--- |
| Remote endpoint shown as offline | Check that `base_url` and `model` match the service's `/v1/models` response; replace the `<YOUR_SERVER_HOST>` placeholder. |
| Chinese labels render as boxes | Install a Chinese font. On Linux, `VL_FONT_PATH` can point to your own `.ttc` / `.otf` file. |
| Windows camera name unreadable | `pygrabber` is optional; without it the app falls back to index plus frame probing, which still captures correctly. |
| `vector` / `hybrid` reports missing modules | Install `faiss-cpu`, `onnxruntime`, and `tokenizers` and provide your own embedding model, or switch back to `bm25`. |
