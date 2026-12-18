# AI Data Scientist project audit

17 December 2026 · React and Vite frontend · FastAPI · SQLAlchemy · scikit-learn and Optuna

**Verdict — working local prototype for supervised tabular ML.** A fresh CSV project reached deployment and returned a prediction in Chrome. The two retained projects are readable. Their historical scores and model files have provenance problems. Treat their outputs as unverified until retraining and independent evaluation.

## What was verified

| Check | Evidence | Limit |
| --- | --- | --- |
| Browser workflow | A disposable account started with four zero counters. Chrome checked six workspace pages, created a project, uploaded Iris, rendered the preview and EDA charts, listed 20 models, rejected invalid JSON, predicted, showed history and reported insufficient drift data. | Local SQLite and the in-process worker. The full catalog was available, and the recommender selected candidates. |
| Backend lifecycle | `backend/test_lifecycle.py` passed. The isolated test runs real decision-tree and nearest-neighbor training, checks account isolation, validates prediction feedback and runs a drift check after five requests. It also checks regression fitting and single-row categorical encoding. | The full lifecycle test uses multiclass Iris. The regression check uses a decision tree on the bundled diabetes dataset. External AI calls are disabled. |
| Existing records | All 31 authenticated read requests succeeded against a private copy of the cleaned backend database, including both previews, fingerprints, leaderboards, histories and monitoring reports. | No legacy pickle was executed. Readable metadata cannot prove which fitted model a file contains. |
| Data integrity | Both SQLite stores passed integrity and foreign-key checks. A second cleanup scan found no matching fixtures. Retained accounts, projects, datasets, experiments, models, deployments, histories and predictions matched the backup apart from normalized file paths. | No production data migration was performed. |
| Frontend | TypeScript and Vite production build passed. Lint exited successfully with 13 React warnings. | The main JS bundle exceeds Vite's 500 kB warning threshold. |
| Chat | An unavailable provider returns HTTP 503 and the UI shows an error. | No configured external model was tested. |
| Containers | Docker Compose configuration validated. See the runtime note below. | A healthy API alone cannot establish that background training is available. |

### Container runtime

The initial Compose worker exited because Kombu 5.7.0 rejected redis-py 5.0.1. A compatible dependency constraint was added in the workspace during this review. After the rebuild, the backend reported Kombu 5.4.2 and the running worker responded to a Celery ping. The frontend, API, worker, PostgreSQL, Redis and MLflow containers were up. The API health response confirmed database connectivity. PostgreSQL contained 62 algorithm definitions and zero users, projects or learning histories at inspection. It is a separate workspace from the local SQLite databases.

An isolated integration run used PostgreSQL with pgvector, Redis and a single-process Celery worker. Worker logs confirmed that all five queued stages ran through Celery. The containers used an internal network with no public ports, and no test records were written to the running Compose database. This test does not cover concurrency, fault recovery or MLflow logging.

## Cleanup and repairs

The former cleanup matched by project name, used broad file deletion patterns, and copied one database over another. The replacement in [cleanup_demo_data.py](backend/cleanup_demo_data.py) checks the original test owner, project description, business goal, CSV content digest and legacy seed signatures. It handles each SQLite store independently, defaults to a dry run and backs up the affected files when applying changes.

| Item | Repository root before → after | Backend before → after |
| --- | --- | --- |
| Users | 1 → 0 | 3 → 3 |
| Projects | 3 → 0 | 14 → 2 |
| Dataset records | 2 → 0 | 14 → 2 |
| Experiments | 18 → 0 | 233 → 84 |
| Trained model records | 20 → 0 | 251 → 90 |
| Deployments | 1 → 0 | 10 → 2 |
| Predictions | 1 → 0 | 16 → 5 |
| Learning histories | 6 → 0 | 14 → 3 |
| Algorithm definitions | 15 → 15 | 62 → 62 |

- Removed 15 lifecycle projects and 14 byte-identical generated CSVs. One test project had no upload. Removed their associated model files, task results, feedback, drift records and derived artifacts. Ten standalone fabricated learning histories were removed across the two stores.
- Preserved the house-price and loan projects and all three backend users. The original admin owns both projects. Deleting that account would sever ownership. No password was reset. Two extra loan uploads without database links were preserved because their provenance is uncertain.
- Normalized the Windows path separators in 182 path fields after confirming all referenced files existed. Recomputed the two recommendation caches from the stored fingerprints without demo history. Closed orphaned loan training tasks 41, 44 and 47 as interrupted. These October jobs had no surviving local worker and blocked new training.
- Disabled automatic demo credentials, anonymous admin access, startup history insertion and password resets. Startup retains algorithm definitions. Protected project data by owner, restricted history comparisons to other projects of the same owner and problem type, and made task status reads side-effect free.
- Replaced hardcoded counts, scores, training stages, profiles, similarity matches, drift reports and prediction output with recorded data or explicit unavailable states. Removed controls that silently pretended to save settings, apply prior experiments or send sample inputs. Prediction forms start blank and use the feature schema.
- Updated [training](backend/app/ml/training.py), [preprocessing](backend/app/ml/preprocessing.py) and [workers](backend/app/workers/tasks.py). New fits separate validation rows before fitting transformations, tune on training rows, minimize positive regression error, evaluate the deployed prediction rule and save each run in a unique directory. A run without successful candidates fails. Its status can no longer claim a successful deployment.

Backups are outside the Git checkout. They contain sensitive account and dataset information. Keep them private. The working tree cleanup does not rewrite Git history.

## Remaining work in priority order

| Priority | Finding and impact | Resolution and acceptance check |
| --- | --- | --- |
| Critical | **Legacy scores cannot be certified.** The previous trainer concatenated training and validation rows, refit on both, and scored the same validation rows. It also tuned F1 on those labels and minimized negative MSE. | Retrain in separate projects. Freeze a test partition before exploration. Fit transformations separately inside each cross-validation fold and use the test set once after selection. Compare reproduced results with a simple baseline. The current validation partition is still used for selection and some preprocessing decisions use the full profile. |
| Critical | **Legacy artifact identity is ambiguous.** The house-price project has 40 model rows and 20 distinct model paths. Loan has 50 and 20. Each uses one historical pipeline path. All 90 model rows lack experiment IDs. | Keep old deployments out of production. Recover versioned files from a trusted archive or rebuild. Record dataset hash, split, dependency versions, model hash, pipeline hash and experiment ID together. Confirm historical and new predictions remain reproducible after a second training run. New non-ensemble models now link to experiment rows. |
| Critical | **Data and credentials require separation before sharing.** Databases, user hashes, uploads, model files, bytecode and 1,551 virtual environment files were tracked. The original account and development secrets remain. | Rotate credentials and signing keys, transfer project ownership if needed, restrict service ports, and untrack private state after a verified backup. Review prior repository distribution. The added ignore rules only prevent new untracked files. Load only trusted, verified artifacts. |
| High | **Multiple dataset versions and workers can diverge.** Several worker stages select the latest project dataset. The system can start an entire pipeline after upload and can auto-activate its winner. A crash may leave a task running indefinitely. | Carry an immutable dataset and run ID through every stage. Add transactional job claims, heartbeats, cancellation, timeout recovery, and an explicit deployment approval gate. Verify two successive uploads, a worker restart and rollback. |
| High | **Storage depends on launch mode.** Local relative paths select different SQLite databases. Compose uses a separate PostgreSQL database and volumes. Schema creation uses SQLAlchemy without a complete migration history. | Select a canonical store, use explicit database and artifact locations, add versioned migrations and rehearse backup restoration. Verify ownership, row counts and artifact hashes before switching. |
| High | **Catalog size is not runtime coverage.** Local LightGBM could not load because the macOS OpenMP library was missing. Some linear SVM fits raised convergence warnings. Tree SHAP was unavailable for nearest-neighbor and naive Bayes models. | Fix the macOS OpenMP dependency or use a verified container image. Probe each estimator before ranking, record failures in the UI, and select explainers by estimator type. Check every advertised algorithm with a small supported dataset. |
| High | **Input quality and scale are under-tested.** Upload inspection reads up to 5,000 rows, and profiling loads the entire file. Tiny, constant or sparse datasets can yield undefined statistics. | Enforce file and row budgets, validate targets, handle nonfinite values, and test CSV, Excel, empty files, mixed types, missing columns and large inputs. Confirm the schema used for every prediction matches the trained version. |
| Medium | **Tracking, chat and monitoring are incomplete.** No MLflow run ID is stored on the 84 retained experiments. No persistent chat history, notification preferences or scheduled alert delivery were verified. Drift checks are manual. | Integrate tracking or remove its operational dependency. Configure and test a provider with approved data. Add durable history and notifications only with retention controls. Validate drift alerts against known distributions and track performance using verified outcomes. |
| Medium | **Release checks are incomplete.** No repository CI suite was found. React lint warnings remain. | Automate isolated backend tests, browser tests and a PostgreSQL/Redis worker integration run. Include fresh installs, migrations, a second account, duplicate submissions and failed jobs. Split large routes and address hook dependencies. |

## Reproduce the checks

Run from the repository checkout using the existing Mac environment.

```sh
(cd backend && .venv_mac/bin/python -B -m pytest -q test_lifecycle.py)
(cd frontend && npm run build && npm run lint)
python3 backend/cleanup_demo_data.py .
python3 backend/cleanup_demo_data.py backend
docker compose config --quiet
docker compose ps --all
docker compose exec -T worker celery -A app.workers.celery_app inspect ping
bash backend/test_containers.sh
```

The container test expects the locally built Compose backend image. Set `BACKEND_IMAGE` if its name differs. The two cleanup commands above are read-only in effect and roll back the proposed changes. The lifecycle test runs in a temporary directory and never uses the workspace database. For the retained local projects, run FastAPI from `backend/` on port 8001 and use the local frontend with its default API origin. The Compose frontend uses port 8000 for its API and will show only PostgreSQL records. A new account starts empty.
