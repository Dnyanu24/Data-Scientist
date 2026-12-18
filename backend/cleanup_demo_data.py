"""Remove only the original lifecycle fixtures from a local SQLite store.

Dry run by default. Stop writers first. Specify a new, private --backup directory
outside the checkout to apply. Never copy data between the two stores.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3

# Hash the original upload and the immutable fields of the five legacy seeds.
UPLOAD = "f9aec424d4991f0da3e2a3d94deb64dbfc96866cd442993b64e46aa235b4b99e"
SEEDS = {
    "37c72ddaa78451e11452295bb1173d3c0d1458bd0b208c2874f1d51ae993a445",
    "e855ac9cf162c8ddfcd269e0e431a08120998635f91e5e233339925c2d062c17",
    "53bc2eec1c35ba7b9ed0ae928ed8b9f701ce6e58fa39e5aa3329286a48c99868",
    "85bce587dfee4f3e711f1f9b844206b4ed03ae957e700b95c0a9a59768d6933c",
    "82f48ab64f53f7aff4f288223b8aee1c5b41bf328672df34926f2a490c60d596",
}


def clean(db, root, backup):
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA secure_delete=ON")
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TEMP TABLE fixtures(id INTEGER PRIMARY KEY)")
    paths = []
    for pid, phase in db.execute("""
        SELECT p.id, p.phase FROM projects p JOIN users u ON u.id=p.owner_id
        WHERE u.email='admin@aidatascientist.io' AND u.username='admin'
        AND p.name='Customer Churn Prediction'
        AND p.description='Predict whether a subscription customer will churn next month.'
        AND p.business_goal='Identify high-risk churn customers to reduce annual attrition by 15%.'
    """):
        files = db.execute("SELECT filename FROM datasets WHERE project_id=?", (pid,)).fetchall()
        if not files and phase != "CREATED":
            continue
        uploads = [root / "uploads" / name for name, in files]
        if any(p.parent != root / "uploads" or p.is_symlink() or not p.is_file()
               or not p.name.startswith(f"{pid}_") or sha256(p.read_bytes()).hexdigest() != UPLOAD
               for p in uploads):
            continue
        store = root / "model_store" / str(pid)
        if store.exists():
            if not files or store.is_symlink() or any(p.suffix != ".pkl" or not p.is_file() or p.is_symlink()
                                                       for p in store.iterdir()):
                raise ValueError(f"Unexpected artifacts in {store}")
            paths.append(store)
        paths.extend(uploads)
        db.execute("INSERT INTO fixtures VALUES (?)", (pid,))

    seeds = [row[0] for row in db.execute("""
        SELECT id,problem_type,dataset_size,num_features,best_algorithm,best_metrics,
               best_hyperparameters,all_results FROM experience_records WHERE project_id IS NULL
    """) if sha256(json.dumps(row[1:]).encode()).hexdigest() in SEEDS]
    ids = [r[0] for r in db.execute("SELECT id FROM fixtures")]
    print("Matched projects", ids, "seed records", seeds)
    if not (ids or seeds):
        db.rollback()
        return

    if backup:
        backup.mkdir(mode=0o700, parents=False, exist_ok=False)
        with closing(sqlite3.connect(root / "ai_datascientist.db")) as src, \
                closing(sqlite3.connect(backup / "ai_datascientist.db")) as dst:
            src.backup(dst)
            if dst.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("Backup verification failed")
        for path in paths:
            target = backup / path.relative_to(root)
            target.parent.mkdir(exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, target)
            else:
                shutil.copy2(path, target)

    db.executemany("DELETE FROM experience_records WHERE id=?", [(i,) for i in seeds])
    db.execute("DELETE FROM prediction_feedbacks WHERE prediction_id IN "
               "(SELECT id FROM predictions WHERE project_id IN fixtures)")
    db.execute("DELETE FROM drift_records WHERE deployment_id IN "
               "(SELECT id FROM deployments WHERE project_id IN fixtures)")
    for table in ("predictions", "deployments", "experience_records", "trained_models",
                  "experiments", "dataset_fingerprints", "algorithm_recommendations",
                  "preprocessing_configs", "datasets", "background_tasks"):
        print(table, db.execute(f"DELETE FROM {table} WHERE project_id IN fixtures").rowcount)
    db.execute("DELETE FROM projects WHERE id IN fixtures")
    if ids:
        db.execute("""DELETE FROM users WHERE email='admin@aidatascientist.io' AND username='admin'
            AND NOT EXISTS (SELECT 1 FROM projects WHERE owner_id=users.id)
            AND NOT EXISTS (SELECT 1 FROM prediction_feedbacks WHERE user_id=users.id)""")
    if db.execute("PRAGMA foreign_key_check").fetchall():
        raise RuntimeError("Foreign key check failed")
    if not backup:
        db.rollback()
        print("Dry run only")
        return
    db.commit()
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    print("Backup saved to", backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    with closing(sqlite3.connect((root / "ai_datascientist.db").as_uri() + "?mode=rw", uri=True)) as db:
        clean(db, root, args.backup)
