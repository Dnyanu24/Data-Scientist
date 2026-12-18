"""Synchronize algorithm definitions only."""
import logging
from app.database.session import SyncSessionLocal
from app.models.models import AlgorithmKnowledge
from app.ml.recommendation import ALGORITHM_REGISTRY

logger = logging.getLogger(__name__)


def seed_algorithm_knowledge(db):
    """Seed and sync the algorithm knowledge base from ALGORITHM_REGISTRY."""
    existing_algos = {a.name: a for a in db.query(AlgorithmKnowledge).all()}
    added_count = 0

    for name, info in ALGORITHM_REGISTRY.items():
        if name in existing_algos:
            continue
        supports = info.get("supports", [])
        algo = AlgorithmKnowledge(
            name=name,
            display_name=info.get("display_name", name),
            category=info.get("category", "general"),
            library=info.get("library", "sklearn"),
            class_path=info.get("class_path") or info.get("class_path_clf") or "",
            supports_classification="binary_classification" in supports or "multiclass_classification" in supports,
            supports_regression="regression" in supports,
            supports_multiclass="multiclass_classification" in supports,
            handles_missing=info.get("handles_missing", False),
            handles_categorical=info.get("handles_categorical", False),
            handles_text=info.get("handles_text", False),
            handles_imbalanced=info.get("handles_imbalanced", False),
            supports_feature_importance="feature_importance" in info.get("best_for", []),
            is_ensemble=info.get("category") == "ensemble",
            training_speed=info.get("training_speed", "medium"),
            prediction_speed=info.get("prediction_speed", "fast"),
            memory_usage=info.get("memory_usage", "medium"),
            scalability=info.get("scalability", "medium"),
            search_space=info.get("search_space", {}),
            description=f"Advanced ML algorithm {info.get('display_name')} from {info.get('library')}",
            strengths=info.get("best_for", []),
            weaknesses=["May require feature scaling" if not info.get("category") in ["tree", "ensemble", "boosting"] else "Higher compute overhead"],
        )
        db.add(algo)
        added_count += 1

    if added_count > 0:
        db.commit()
        logger.info(f"Seeded {added_count} new algorithms into Knowledge Base (Total: {len(ALGORITHM_REGISTRY)}).")


def seed_all():
    with SyncSessionLocal() as db:
        seed_algorithm_knowledge(db)
