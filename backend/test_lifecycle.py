"""Run API and training checks in a separate process with disposable storage."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time


def test_lifecycle():
    # A subprocess keeps the app's import-time settings and thread pool isolated
    # even when a caller has already imported app.main or provided a real DB URL.
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, DATABASE_URL="sqlite+aiosqlite:///./test.db",
                   DATABASE_URL_SYNC="sqlite:///./test.db", USE_CELERY="false",
                   UPLOAD_DIR="./uploads", MODEL_STORE_DIR="./models",
                   SECRET_KEY=secrets.token_hex(32), LLM_PROVIDER="disabled",
                   PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--isolated", directory],
                       cwd=directory, env=env, check=True, timeout=180)


def exercise():
    from fastapi.testclient import TestClient
    from sklearn.datasets import load_iris
    from app.main import app
    from app.ml.recommendation import ALGORITHM_REGISTRY
    from app.database.session import SyncSessionLocal
    from app.models.models import User
    from app.services.seed_data import seed_all

    def register(name):
        account = dict(email=f"{name}@example.org", username=name, password=secrets.token_hex(12))
        response = client.post("/api/v1/auth/register", json=account)
        assert response.status_code == 200, response.text
        seed_all()
        login = client.post("/api/v1/auth/login", json=account)
        assert login.status_code == 200
        tokens = login.json()
        assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer " + tokens["refresh_token"]}).status_code == 401
        return {"Authorization": "Bearer " + tokens["access_token"]}

    def get(path, headers=None):
        response = client.get("/api/v1/" + path, headers=headers or owner)
        assert response.status_code == 200, response.text
        return response.json()

    with TestClient(app) as client:
        assert client.get("/health").json()["database"] == "connected"
        assert client.get("/api/v1/projects/").status_code == 401
        with SyncSessionLocal() as db:
            assert db.query(User).count() == 0
        owner, other = register("owner"), register("other")
        stats = get("knowledge/stats")
        assert stats["known_algorithms"] == len(ALGORITHM_REGISTRY) > 0
        assert all(value == 0 for key, value in stats.items() if key != "known_algorithms")
        assert get("knowledge/experiences") == []

        # Limit runtime while exercising real sklearn models and the full chain.
        for name in list(ALGORITHM_REGISTRY):
            if name not in {"decision_tree", "knn"}:
                del ALGORITHM_REGISTRY[name]
        project = client.post("/api/v1/projects/", headers=owner,
                              json={"name": "Iris", "target_column": "target"}).json()
        pid = project["id"]
        goal = client.post(f"/api/v1/projects/{pid}/understand-goal", headers=owner,
                           json={"business_goal": "Predict the flower category"})
        assert goal.json()["problem_type"] == "multiclass_classification"
        frame = load_iris(as_frame=True).frame
        upload = client.post("/api/v1/datasets/upload", headers=owner, data={"project_id": pid},
                             files={"file": ("iris.csv", frame.to_csv(index=False), "text/csv")})
        assert upload.status_code == 200, upload.text
        did = upload.json()["id"]
        assert len(get(f"datasets/{did}/preview")["data"]) == 20
        deadline = time.monotonic() + 135
        while time.monotonic() < deadline:
            tasks = get(f"tasks/project/{pid}")
            assert not any(t["status"] == "failed" for t in tasks), tasks
            if any(t["task_type"] == "training" and t["status"] == "completed" for t in tasks):
                break
            time.sleep(0.25)
        else:
            raise AssertionError(tasks)
        assert get(f"datasets/{did}/profile")["is_profiled"]
        assert get(f"datasets/{did}/fingerprint")["num_rows"] == len(frame)
        assert get(f"datasets/{did}/similar")["similar_datasets"] == []
        assert get(f"projects/{pid}/recommendations")
        assert get(f"projects/{pid}/preprocessing")["applied"]
        models = get(f"projects/{pid}/leaderboard")
        best, = [m for m in models if m["is_best"]]
        mid = best["id"]
        assert get(f"models/{mid}/evaluation")["metrics"] == best["metrics"]
        assert "feature_importance" in get(f"models/{mid}/explain")
        deployment, = get("deployments/")
        dep = deployment["id"]
        assert deployment["model_id"] == mid and deployment["avg_latency_ms"] is None
        assert "target" not in deployment["feature_names"]
        assert get(f"monitoring/deployments/{dep}")["latency"]["avg_ms"] is None
        assert client.post(f"/api/v1/deployments/{dep}/predict", headers=owner,
                           json={"features": {}}).status_code == 400
        for row in frame.drop(columns="target").head(5).to_dict("records"):
            response = client.post(f"/api/v1/deployments/{dep}/predict", json={"features": row}, headers=owner)
            assert response.status_code == 200, response.text
        prediction = response.json()["prediction_id"]
        feedback = client.post(f"/api/v1/deployments/predictions/{prediction}/feedback",
                               json={"is_correct": response.json()["prediction"] == int(frame.target.iloc[4])},
                               headers=owner)
        assert feedback.status_code == 200, feedback.text
        assert get(f"deployments/{dep}/predictions")[0]["has_feedback"]
        assert client.post(f"/api/v1/monitoring/deployments/{dep}/check-drift", headers=owner).json()["status"] == "completed"
        assert get(f"monitoring/deployments/{dep}")["drift_records"]
        chat = client.post("/api/v1/chat/", json={"project_id": pid, "message": "Describe the model"}, headers=owner)
        assert chat.status_code == 503
        totals = get("knowledge/stats")
        assert totals["total_experiments"] == len(get(f"projects/{pid}/experiments")) > 0
        assert len(get("experiments/")) == totals["total_experiments"]
        assert get("datasets/")[0]["num_rows"] == len(frame)
        assert get("datasets/", other) == get("experiments/", other) == []
        assert totals["total_models_trained"] == len(models)
        assert totals["total_projects"] == totals["total_datasets"] == totals["historical_experiments"] == 1
        assert get("knowledge/stats", other) == stats
        assert get("deployments/", other) == get("knowledge/experiences", other) == []
        for path in [f"datasets/{did}/preview", f"models/{mid}", f"monitoring/deployments/{dep}", f"tasks/{tasks[0]['id']}"]:
            assert client.get("/api/v1/" + path, headers=other).status_code == 404
        # Reading an old task must never roll back the project's reported phase.
        get(f"tasks/{upload.json()['task_id']}")
        assert get(f"projects/{pid}")["phase"] == "deployed"
        verify_regression()
        verify_encoding()


def verify_regression():
    from sklearn.datasets import load_diabetes
    from app.ml.training import TrainingEngine
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    result = TrainingEngine().train_model(X.iloc[:300], y.iloc[:300], X.iloc[300:], y.iloc[300:],
                                          "decision_tree", "regression", n_trials=2)
    assert result["status"] == "completed", result
    assert result["model"].tree_.n_node_samples[0] == 300
    assert result["best_trial_value"] > 0


def verify_encoding():
    import pandas as pd
    from app.ml.preprocessing import PreprocessingPipeline
    pipeline = PreprocessingPipeline()
    frame = pd.DataFrame({"group": ["A", "B", "B"], "target": [0, 1, 0]})
    steps = [{"step": "encode_categorical", "strategy": "onehot", "columns": ["group"]}]
    fit, _ = pipeline.apply_pipeline(frame, steps, "target")
    one, _ = pipeline.transform(frame.iloc[[1]].drop(columns="target"))
    assert one.iloc[0].equals(fit.iloc[1])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated" and Path.cwd() == Path(sys.argv[2]).resolve():
        if os.environ.get("DATABASE_URL_SYNC") != "sqlite:///./test.db" or Path("test.db").exists():
            raise RuntimeError("Expected a fresh isolated database")
        exercise()
    else:
        test_lifecycle()
