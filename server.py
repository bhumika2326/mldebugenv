"""
server.py — FastAPI server exposing OpenEnv spec endpoints on port 7860.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
from environment import MLDebugEnv, TASKS

app = FastAPI(title="MLDebugEnv", description="OpenEnv RL environment for ML pipeline debugging", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

env = MLDebugEnv()

class ResetRequest(BaseModel):
    task_name: Optional[str] = "task1_data_bug"

class StepRequest(BaseModel):
    action: str

@app.get("/")
def root():
    return {"name": "MLDebugEnv", "version": "1.0.0",
            "description": "OpenEnv-compatible RL environment for debugging broken ML pipelines",
            "tasks": list(TASKS.keys()), "endpoints": ["/reset", "/step", "/state", "/health", "/tasks"]}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/reset")
def reset(req: ResetRequest = ResetRequest()):
    try:
        return env.reset(task_name=req.task_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/step")
def step(req: StepRequest):
    try:
        return env.step(req.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/state")
def state():
    return env.state()

@app.get("/tasks")
def list_tasks():
    return {"tasks": [
        {"name": "task1_data_bug",     "difficulty": "easy",   "target": "accuracy >= 0.72"},
        {"name": "task2_pipeline_fix", "difficulty": "medium", "target": "cv_accuracy >= 0.84"},
        {"name": "task3_end_to_end",   "difficulty": "hard",   "target": "weighted_f1 >= 0.88"},
    ]}

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=7860, reload=False)
