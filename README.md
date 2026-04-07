---
title: MLDebugEnv
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# MLDebugEnv

An OpenEnv-compatible RL environment where an AI agent diagnoses and repairs broken ML pipelines.

## Tasks

| Task | Difficulty | Target |
|------|-----------|--------|
| `task1_data_bug` | Easy | accuracy >= 0.72 |
| `task2_pipeline_fix` | Medium | CV accuracy >= 0.84 |
| `task3_end_to_end` | Hard | weighted F1 >= 0.88 |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/reset` | Start episode |
| POST | `/step` | Submit action |
| GET | `/state` | Current state |

## Quick Start
```bash
pip install -r requirements.txt
python server.py
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `API_BASE_URL` | LLM API base URL |
| `MODEL_NAME` | Model identifier |
| `HF_TOKEN` | Hugging Face token |
