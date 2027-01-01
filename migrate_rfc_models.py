# Databricks notebook source
# MAGIC %pip install \
# MAGIC   bupaml==2.1.6.dev2 \
# MAGIC   numpy==1.24.4 \
# MAGIC   xgboost==2.1.4 \
# MAGIC   scikit-learn==1.3.0 \
# MAGIC   category_encoders==2.6.0 \
# MAGIC   optuna==4.5.0 \
# MAGIC   shap==0.49.1 \
# MAGIC   mlflow-skinny==3.18.0 \
# MAGIC   pydantic==2.14.4 \
# MAGIC   fairlearn==0.13.0 \
# MAGIC   cloudpickle==3.0.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,1. Verify source registrations and target metadata without writing
"""Run once from src/train with the corrected config/metadata.json.

Check both approved runs and destination names before registering any version.
Use a single session and avoid concurrent registrations during this migration.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import mlflow
from BupaML import BupaModel
from BupaML.ml.utils import register_model_by_run_id

mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()
catalog = "bdp4_prod_ml_build"
source_schema = "hi_customer_right_fit_cover_data"
destination = "hi_customer_right_fit_cover_scores"
base = "hi_right_fit_cover"
runs = {
    "uncalibrated": "ee3243e5d1ef42fe8e985945c85bc831",
    "calibrated": "f81198b164a0402f972db63da60415cf",
}
contract = mlflow.artifacts.load_dict(
    f"runs:/{runs['calibrated']}/model_contract/calibrated.json"
)
if (contract["stage1_uri"] != f"models:/{catalog}.{source_schema}.{base}_uncalibrated/1"
        or contract["stage1_run_id"] != runs["uncalibrated"]
        or contract["output_columns"] != ["p0", "p1"]
        or contract["input_column"] != "stage1_probability"):
    raise ValueError("Unexpected original calibration lineage. Stop before registration.")


def artifact_manifest(uri: str) -> dict[str, str]:
    """Fingerprint the packaged model without loading executable model code.

    Args:
        uri: Versioned registry URI or source run artifact URI.
    Returns:
        Relative file names and SHA-256 digests for exact comparison.
    """
    with TemporaryDirectory() as folder:
        root = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=folder))
        if not (root / "MLmodel").is_file():
            raise ValueError(f"Missing MLmodel at {uri}")
        result = {}
        for path in root.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
        return result


def existing_version(name: str, run_id: str):
    """Accept only a previously created version 1 from the approved run.

    Args:
        name: Fully qualified destination.
        run_id: Expected source run.
    Returns:
        Prior version or None for a new destination.
    """
    versions = client.search_model_versions(filter_string=f"name = '{name}'")
    if not versions:
        return None
    if len(versions) != 1 or str(versions[0].version) != "1" or versions[0].run_id != run_id:
        raise ValueError(f"Review existing destination versions before proceeding: {name}")
    return versions[0]


plan = {}
for role, run_id in runs.items():
    meta = BupaModel(config_location="../../config", catalog=catalog, model_name=base)
    if (meta.data_schema != source_schema or meta.model_output_schema != destination
            or meta.model_location != f"{catalog}.{destination}.{base}"):
        raise ValueError("Check metadata.json and the build catalog.")
    name = f"{base}_{role}"
    original = f"{catalog}.{source_schema}.{name}"
    target = f"{catalog}.{destination}.{name}"
    source_uri = f"models:/{original}/1"
    artifact = "rfc_final_prediction_pipeline" + ("_calibrated" if role == "calibrated" else "")
    version = client.get_model_version(original, "1")
    if version.run_id != run_id or client.get_run(run_id).info.status != "FINISHED":
        raise ValueError(f"Unexpected source run for {original}")
    existing_version(target, run_id)
    # Compare the actual source version with the artifact BupaML will register.
    manifest = artifact_manifest(source_uri)
    if artifact_manifest(f"runs:/{run_id}/{artifact}") != manifest:
        raise ValueError(f"Run artifact differs from {source_uri}. Stop and inspect.")
    meta.model_location = target
    plan[role] = (meta, target, artifact, source_uri, manifest)
    print("Verified source", source_uri, "->", target)
print("Preflight passed for both models. No registry changes made.")

# COMMAND ----------
# DBTITLE 1,2. Register both versions and verify their contents
"""Create missing registrations through BupaML and record verified lineage.

Leave all original versions, aliases and runs untouched. If interrupted, run
from the top to verify and reuse any version already created by this notebook.
"""
if set(plan) != set(runs):
    raise RuntimeError("Complete Section 1 first.")
for role, run_id in runs.items():
    meta, target, artifact, source_uri, manifest = plan[role]
    registered = existing_version(target, run_id)
    if registered is None:
        registered = register_model_by_run_id(
            bupamodel=meta, run_id=run_id, artifact_path=artifact, user_prefix=None
        )
    if registered.name != target or str(registered.version) != "1":
        raise RuntimeError(f"Unexpected registration. Inspect {registered.name} v{registered.version}")
    current = client.get_model_version(target, "1")
    if (current.run_id != run_id or current.status != "READY"
            or artifact_manifest(f"models:/{target}/1") != manifest):
        raise RuntimeError(f"Verification failed for {target}. Do not score.")
    # Only mark a version after comparing every file with the approved source.
    client.set_model_version_tag(target, "1", "rfc_verified_source_uri", source_uri)
    print("Verified", target, "version 1", run_id)

# COMMAND ----------
# DBTITLE 1,3. Verify the registered pair with the deployed scoring rules
"""Resolve both versioned models and check their signatures without scoring policies."""
import sys
folder = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
sys.path.insert(0, str(Path("/Workspace", folder.removeprefix("/Workspace/").lstrip("/")).parent.parent / "score"))
from rfc_scoring_functions import resolve_models

pair, features = resolve_models(
    dict(model_alias="", calibrated_version="1", uncalibrated_version="1", historical_test="false"),
    BupaModel(config_location="../../config", catalog=catalog, model_name=base),
)
if len(features) != 140:
    raise ValueError("Review feature contract before scoring.")
print("Pair verified for local scoring", len(features), "features")
