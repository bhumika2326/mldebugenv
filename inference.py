"""
inference.py — MLDebugEnv baseline inference script.
Hackathon requirement: structured [START], [STEP], [END] stdout logs.
Uses OpenAI-compatible client. Runs in < 20 min on 2 vCPU / 8 GB RAM.
"""
import os, json, time, requests
from openai import OpenAI

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN",     "")
ENV_URL      = os.environ.get("ENV_URL",      "http://localhost:7860")
MAX_STEPS    = int(os.environ.get("MAX_STEPS", "8"))

client = OpenAI(api_key=HF_TOKEN or "dummy", base_url=API_BASE_URL)
TASKS  = ["task1_data_bug", "task2_pipeline_fix", "task3_end_to_end"]


def env_reset(task_name):
    r = requests.post(f"{ENV_URL}/reset", json={"task_name": task_name}, timeout=30)
    r.raise_for_status()
    return r.json()

def env_step(action):
    r = requests.post(f"{ENV_URL}/step", json={"action": action}, timeout=60)
    r.raise_for_status()
    return r.json()

def build_prompt(obs):
    return f"""You are an expert ML engineer debugging a broken machine learning pipeline.

Current task state:
{json.dumps(obs, indent=2)}

Write Python code to fix the pipeline and achieve the target metric.
Variables already in scope: pd, np, RandomForestClassifier, GradientBoostingClassifier,
LogisticRegression, Pipeline, StandardScaler, LabelEncoder, train_test_split,
cross_val_score, accuracy_score, f1_score.
Task 1 also has: X_train, X_test, y_train, y_test.
Tasks 2 & 3 have: X, y.

Store your final metric in a variable called 'score' and print it.
Return ONLY executable Python code — no markdown fences, no explanations.
"""

def call_llm(prompt):
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000, temperature=0.2,
    )
    code = resp.choices[0].message.content.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return code

def run_task(task_name):
    print(json.dumps({"event": "[START]", "task": task_name, "timestamp": time.time()}), flush=True)
    obs_data = env_reset(task_name)
    obs = obs_data.get("observation", obs_data)
    final_reward = 0.0
    done = False

    for step_num in range(1, MAX_STEPS + 1):
        if done:
            break
        action = call_llm(build_prompt(obs))
        result = env_step(action)
        reward = result.get("reward", 0.0)
        done   = result.get("done", False)
        score  = result.get("score", 0.0)
        output = result.get("output", "")
        obs    = result.get("observation", obs)
        final_reward = reward

        print(json.dumps({
            "event": "[STEP]", "task": task_name, "step": step_num,
            "reward": reward, "score": score, "done": done,
            "action_preview": action[:120], "env_output": output[:200],
            "timestamp": time.time(),
        }), flush=True)

    print(json.dumps({
        "event": "[END]", "task": task_name,
        "final_reward": final_reward, "completed": done,
        "timestamp": time.time(),
    }), flush=True)
    return final_reward

def main():
    print(json.dumps({"event": "[START]", "run": "mldebugenv_baseline", "tasks": TASKS, "timestamp": time.time()}), flush=True)
    results = {task: run_task(task) for task in TASKS}
    mean_reward = sum(results.values()) / len(results)
    print(json.dumps({
        "event": "[END]", "run": "mldebugenv_baseline",
        "results": results, "mean_reward": round(mean_reward, 4),
        "timestamp": time.time(),
    }), flush=True)

if __name__ == "__main__":
    main()
