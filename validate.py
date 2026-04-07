"""
validate.py — pre-submission validator.
Run this before submitting to catch disqualifying issues early.
Usage: python validate.py [--url http://localhost:7860]
"""
import sys, json, argparse, time
import requests

def check(label, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    mark   = "✓" if passed else "✗"
    print(f"  [{status}] {mark} {label}" + (f"\n         → {detail}" if detail else ""))
    return passed

def run(base_url):
    print(f"\nMLDebugEnv Pre-Submission Validator")
    print(f"Target: {base_url}\n")
    results = []

    # 1. Health
    try:
        r = requests.get(f"{base_url}/health", timeout=10)
        results.append(check("GET /health returns 200", r.status_code == 200, r.text[:100]))
        body = r.json()
        results.append(check("health body has status=ok", body.get("status") == "ok"))
    except Exception as e:
        results.append(check("GET /health reachable", False, str(e)))

    # 2. Root
    try:
        r = requests.get(f"{base_url}/", timeout=10)
        results.append(check("GET / returns 200", r.status_code == 200))
    except Exception as e:
        results.append(check("GET / reachable", False, str(e)))

    # 3. Reset each task
    for task in ["task1_data_bug", "task2_pipeline_fix", "task3_end_to_end"]:
        try:
            r = requests.post(f"{base_url}/reset", json={"task_name": task}, timeout=30)
            ok = r.status_code == 200
            results.append(check(f"POST /reset task={task}", ok, "" if ok else r.text[:100]))
            if ok:
                body = r.json()
                has_obs = "observation" in body
                results.append(check(f"  reset response has 'observation'", has_obs))
        except Exception as e:
            results.append(check(f"POST /reset task={task}", False, str(e)))

    # 4. Step grader produces score in [0,1]
    fixes = {
        "task1_data_bug": "X_train_c=X_train.fillna(X_train.median());X_test_c=X_test.fillna(X_train.median());from sklearn.ensemble import RandomForestClassifier;m=RandomForestClassifier(n_estimators=50,random_state=42);m.fit(X_train_c,y_train);from sklearn.metrics import accuracy_score;score=accuracy_score(y_test,m.predict(X_test_c));print(score)",
        "task2_pipeline_fix": "from sklearn.model_selection import cross_val_score;from sklearn.ensemble import RandomForestClassifier;X_c=X.drop(columns=['target_copy']);m=RandomForestClassifier(n_estimators=100,random_state=42);scores=cross_val_score(m,X_c,y,cv=3);score=scores.mean();print(score)",
        "task3_end_to_end": "from sklearn.pipeline import Pipeline;from sklearn.preprocessing import StandardScaler;from sklearn.ensemble import RandomForestClassifier;from sklearn.model_selection import cross_val_score;pipe=Pipeline([('s',StandardScaler()),('c',RandomForestClassifier(class_weight='balanced',n_estimators=50,random_state=42))]);scores=cross_val_score(pipe,X,y,cv=3,scoring='f1_weighted');score=scores.mean();print(score)",
    }
    for task, code in fixes.items():
        try:
            requests.post(f"{base_url}/reset", json={"task_name": task}, timeout=30)
            r = requests.post(f"{base_url}/step", json={"action": code}, timeout=60)
            ok = r.status_code == 200
            if ok:
                body = r.json()
                reward = body.get("reward", -1)
                in_range = 0.0 <= reward <= 1.0
                results.append(check(f"  step grader {task} reward in [0,1]", in_range, f"reward={reward}"))
            else:
                results.append(check(f"  step grader {task}", False, r.text[:100]))
        except Exception as e:
            results.append(check(f"  step grader {task}", False, str(e)))

    # 5. State endpoint
    try:
        r = requests.get(f"{base_url}/state", timeout=10)
        results.append(check("GET /state returns 200", r.status_code == 200))
    except Exception as e:
        results.append(check("GET /state reachable", False, str(e)))

    # Summary
    passed = sum(results)
    total  = len(results)
    print(f"\n{'='*45}")
    print(f"  Result: {passed}/{total} checks passed")
    if passed == total:
        print("  READY TO SUBMIT")
    else:
        print("  Fix the FAIL items before submitting")
    print(f"{'='*45}\n")
    return passed == total

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:7860")
    args = parser.parse_args()
    success = run(args.url)
    sys.exit(0 if success else 1)
