# vl-workflow-planner

A Windows desktop VLM + RAG planner for structured workspace organization, action planning, and offline RealSense D435i image capture.

> **Platform support:** Windows 10/11 is the primary, supported, and verified platform. The source keeps a few harmless cross-platform branches for basic Linux/macOS compatibility, but those platforms have not been validated on real hardware and no Linux/macOS launcher is provided.

## Overview

Give the app a single RGB image of a desk, workstation, or meeting table. It produces a reproducible planning chain:

**visual screening → rule retrieval (RAG) → action planning → validated WorkflowPlan JSON → annotated 2D image**

The inference backend is reached through an OpenAI-compatible HTTP API, so it can be swapped for a local or remote service without touching the planning code. The rule knowledge base is fully decoupled from the business logic. This project does **not** include robot arm low-level control or physics simulation.

## Key Features

- **Two-stage planning.** A vision-language model first performs visual screening (tags and scene understanding); a rule-driven planner then turns those tags plus retrieved procedures into ordered, executable action steps.
- **Structured output.** Every run emits a schema-validated `WorkflowPlan` JSON and a 2D annotated overlay drawn back onto the original image.
- **Scene-isolated RAG.** Rules are partitioned into `workstation`, `meeting_table`, `general`, and an optional `custom_policy` domain. Retrieval only considers the active scene plus `general`, which prevents cross-scene rule leakage. The default retriever is `bm25` — pure CPU and zero external model dependencies. Optional `vector` / `hybrid` modes add dense retrieval with ONNX embeddings and FAISS.
- **Optional remote model lifecycle control.** A desktop top-bar action can start and release a remote OpenAI-compatible VL service over SSH, with a VRAM preflight and exact-PID termination. It is disabled by default and never uses `pkill` / `killall`.
- **Offline RealSense D435i capture.** A dedicated capture panel discovers RGB camera channels, filters built-in/depth/infrared devices, probes frame sharpness, and saves scenes locally with no inference or network calls.

## Repository Layout

```text
app/           Desktop host (PySide6) and optional Streamlit demo
src/           Retrieval, VL client, planner, renderer, camera, remote control
scripts/       Rule ingestion, camera probes, demo asset generation
tests/         Offline unit tests (no real model or camera required)
config/        Model and retrieval configuration (+ .example template)
rules/         Rule knowledge base, example custom rules, raw_sources notes
manuals/       Generic desk-organizing reference manuals
schemas/       Typed WorkflowPlan schema
assets/        Synthetic demo images generated with Pillow (no real photos)
outputs/       Runtime artifacts (ignored by Git)
```

## Windows Quick Start

Requirements: Python 3.10+ (3.11 or 3.12 recommended) on Windows 10/11.

1. **Clone the repository**

   ```powershell
   git clone https://github.com/Crazypsy92/vl-workflow-planner.git
   cd vl-workflow-planner
   ```

2. **Create an environment** (choose one)

   ```powershell
   # venv
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   ```powershell
   # or conda
   conda create -n vl-planner python=3.11 -y
   conda activate vl-planner
   python -m pip install -r requirements.txt
   ```

3. **Build the local retrieval index.** The index lives in `outputs/rag_index/`, which is ignored by Git. Generate it once after every fresh clone (or after changing the rule base):

   ```powershell
   python scripts/ingest_rules.py --rebuild-only
   ```

   This loads the 85 bundled rules and writes a `bm25` index.

4. **Configure the inference backend.** Edit `config/model_config.yaml` (a safe template is provided at `config/model_config.example.yaml`). Point `active_profile` at an OpenAI-compatible endpoint that serves your vision-language model, then set `base_url`, `model`, and `max_image_size` for that profile. The bundled default is a local endpoint placeholder; replace it with your own local or remote service.

5. **Run the desktop app**

   Double-click `run.bat` in the repository root (no arguments needed), or launch it directly:

   ```powershell
   python app/desktop_app.py
   ```

   `run.bat` automatically discovers `.venv`, `venv`, a conda base environment, or `python` on `PATH`.

## Offline Capture Mode

To skip all inference and health checks and open only the offline capture panel:

```powershell
run.bat --capture-only
# or
python app/desktop_app.py --capture-only
```

Captures are written to `outputs/captures_435i/<scene>/`, which is ignored by Git. On Windows the capture backend uses DirectShow; `pygrabber` is optional and only improves camera display names.

## Custom Rules

`rules/custom_rules.example.json` contains two fictional example rules showing the expected schema. Validate or ingest them with:

```powershell
# Validate only; do not modify the knowledge base
python scripts/ingest_rules.py --input rules/custom_rules.example.json --dry-run

# Ingest into the rule base and rebuild the index (bm25 by default)
python scripts/ingest_rules.py --input rules/custom_rules.example.json

# Rebuild the index from the current rule base only
python scripts/ingest_rules.py --rebuild-only
```

`domain` / `scene` must be one of `workstation`, `meeting_table`, `general`, or `custom_policy`; `priority` must be `high`, `normal`, or `mandatory_safety`; `keywords` must be a non-empty array; `title` and `content` must be non-empty. `rule_id` is assigned automatically when omitted. See `rules/raw_sources/README.md` for the offline curation notes.

## Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `VL_REMOTE_SSH_TARGET` | SSH target (`<USER>@<HOST>`) for optional remote model start/release. Overrides `remote_control.ssh_target` in the config. |
| `VL_REMOTE_SSH_KEY` | Path to the SSH private key for that target. Overrides `remote_control.ssh_key` in the config. |

Both are optional. Leave them unset (and leave `ssh_target` / `ssh_key` empty in the config) to keep remote lifecycle control disabled.

## Known Limitations

- Windows 10/11 is the only verified platform. Linux/macOS compatibility branches are untested on real hardware, and no Linux/macOS launcher ships with this release.
- The interactive desktop window is intended for manual double-click use; automated verification covers unit tests and an offscreen Qt startup smoke test, not a visual inspection of the GUI.
- `vector` / `hybrid` retrieval requires you to install `faiss-cpu`, `onnxruntime`, and `tokenizers` and to supply your own embedding model. The default `bm25` mode needs none of these.
- A remote VL inference service and its SSH lifecycle control are optional; you must configure and operate your own endpoint.
- `outputs/rag_index/` and `outputs/captures_435i/` are generated locally and intentionally absent from the repository.

## License

MIT License. Copyright (c) 2026 Crazypsy92. See [LICENSE](LICENSE).
