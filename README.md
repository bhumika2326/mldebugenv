# MLDebugEnv

An OpenEnv-compatible RL environment where an AI agent diagnoses and repairs broken ML pipelines.

## Tasks

| Task | Difficulty | Bug(s) | Target |
|------|-----------|--------|--------|
| `task1_data_bug` | Easy | 8% missing values | accuracy ≥ 0.72 |
| `task2_pipeline_fix` | Medium | Leakage feature + n_estimators=1 | CV accuracy ≥ 0.84 |
| `task3_end_to_end` | Hard | No scaling + class imbalance + train leakage | weighted F1 ≥ 0.88 |

## Action Space
Each action is a Python code string. Sandbox has `pd`, `np`, `sklearn` helpers pre-loaded.
- **Task 1:** `X_train`, `X_test`, `y_train`, `y_test` in scope
- **Tasks 2 & 3:** `X`, `y` in scope

Store final metric in `score` and `print` it.

## Reward Functions
- Task 1: `min(accuracy / 0.72, 1.0)`
- Task 2: `min(cv_accuracy / 0.84, 1.0)`
- Task 3: `0.7 * min(f1 / 0.88, 1.0) + 0.1*scaling + 0.1*cv + 0.1*class_weight`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check → `{"status":"ok"}` |
| GET | `/` | Environment info |
| POST | `/reset` | Start episode `{"task_name": "task1_data_bug"}` |
| POST | `/step` | Submit action `{"action": "<python code>"}` |
| GET | `/state` | Current state |
| GET | `/tasks` | List all tasks |

## Quick Start

```bash
# Local
pip install -r requirements.txt
python server.py

# Docker
docker build -t mldebugenv .
docker run -p 7860:7860 mldebugenv

# Test
curl http://localhost:7860/health
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name":"task1_data_bug"}'
```

## Inference

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="hf_..."
export ENV_URL="http://localhost:7860"
python inference.py
```

## Pre-submission Validation

```bash
python validate.py --url http://localhost:7860
# or against live HF Space:
python validate.py --url https://YOUR_USERNAME-mldebugenv.hf.space
```

## Environment Variables (required on HF Spaces)

| Variable | Description |
|----------|-------------|
| `API_BASE_URL` | LLM API base URL |
| `MODEL_NAME` | Model identifier |
| `HF_TOKEN` | Hugging Face token (write access) |
