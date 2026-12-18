import math
import os
from pathlib import Path

# MLflow login/tracking disabled — every helper short-circuits on
# MLFLOW_AVAILABLE = False below, so no remote calls are made.
# try:
#     import mlflow
#     from mlflow.tracking import MlflowClient
#
#     MLFLOW_AVAILABLE = True
# except ImportError:
#     mlflow = None
#     MlflowClient = None
#     MLFLOW_AVAILABLE = False
mlflow = None
MlflowClient = None
MLFLOW_AVAILABLE = False


DEFAULT_TRACKING_URI = "https://mlflow.vpn.aitrics.com"
DEFAULT_EXPERIMENT_NAME = "andy-flow-matching"
RUN_ID_FILENAME = "mlflow_run_id.txt"

# Training forward() logs per optimizer step; set >1 to reduce log call frequency.
_DEFAULT_TRAIN_METRIC_LOG_EVERY = 1


def _env_async_enabled() -> bool:
    v = os.environ.get("FLOW_MLFLOW_ASYNC", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _apply_mlflow_builtin_async(enable: bool | None = None) -> None:
    """
    Toggle MLflow's built-in async logging (mlflow.config.enable_async_logging).
    When enable is None, use env FLOW_MLFLOW_ASYNC (default: on).
    No-op if mlflow version has no such API.
    """
    if not MLFLOW_AVAILABLE:
        return
    cfg = getattr(mlflow, "config", None)
    fn = getattr(cfg, "enable_async_logging", None) if cfg is not None else None
    if fn is None:
        return
    if enable is None:
        enable = _env_async_enabled()
    try:
        fn(bool(enable))
    except Exception:
        pass


def train_metric_log_interval(explicit: int | None = None) -> int:
    """
    Return stride for logging train/* metrics from model.forward (e.g. loss components).
    explicit: from YAML/model param mlflow_log_every when provided.
    Else env FLOW_MLFLOW_LOG_EVERY, else default _DEFAULT_TRAIN_METRIC_LOG_EVERY.
    """
    if explicit is not None:
        return max(1, int(explicit))
    return max(
        1,
        int(
            os.environ.get(
                "FLOW_MLFLOW_LOG_EVERY", str(_DEFAULT_TRAIN_METRIC_LOG_EVERY)
            )
        ),
    )


def get_tracking_uri():
    return os.environ.get(
        "FLOWMATCHING_MLFLOW_TRACKING_URI",
        os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )


def get_experiment_name():
    return os.environ.get(
        "FLOWMATCHING_MLFLOW_EXPERIMENT_NAME",
        DEFAULT_EXPERIMENT_NAME,
    )


def get_run_name(default="hierarchical_rectified_flow"):
    return os.environ.get("FLOWMATCHING_MLFLOW_RUN_NAME", default)


def get_save_dir(default=None):
    return os.environ.get("FLOWMATCHING_MLFLOW_SAVE_DIR", default)


def get_run_id_path(save_dir=None):
    save_dir = save_dir or get_save_dir()
    if not save_dir:
        return None
    return Path(save_dir) / "logs" / RUN_ID_FILENAME


def _read_run_id(run_id_path):
    if run_id_path is None or not run_id_path.exists():
        return None
    run_id = run_id_path.read_text().strip()
    return run_id or None


def _write_run_id(run_id_path, run_id):
    if run_id_path is None or not run_id:
        return
    run_id_path.parent.mkdir(parents=True, exist_ok=True)
    run_id_path.write_text(str(run_id).strip() + "\n")


def _active_run_id():
    if not MLFLOW_AVAILABLE:
        return None
    active = mlflow.active_run()
    if active is None:
        return None
    return active.info.run_id


def _existing_params(run_id):
    if not MLFLOW_AVAILABLE or not run_id:
        return {}
    try:
        client = MlflowClient()
        return dict(client.get_run(run_id).data.params)
    except Exception:
        return {}


def _coerce_nonnegative_int_step(value) -> int | None:
    """Parse a user-provided step; None if missing or not usable as MLflow step."""
    if value is None:
        return None
    try:
        n = float(value.item()) if hasattr(value, "item") else float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(n):
        return None
    return max(0, int(n))


def trainer_eval_mlflow_step_hint(trainer) -> int | None:
    """
    Training progress for tagging eval/* metrics. Uses model.step (forward counter) when
    set, else trainer.step. Avoids `tensor or 0` and non-numeric `.step` attributes.
    """
    if trainer is None:
        return None
    model = getattr(trainer, "model", None)
    if model is not None:
        for obj in (model, getattr(model, "module", None)):
            if obj is None:
                continue
            hint = _coerce_nonnegative_int_step(getattr(obj, "step", None))
            if hint is not None and hint > 0:
                return hint
    t = _coerce_nonnegative_int_step(getattr(trainer, "step", None))
    if t is None or t <= 0:
        return None
    return t


def setup_or_resume_mlflow(run_name=None, tags=None, params=None):
    if not MLFLOW_AVAILABLE:
        return None

    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(get_experiment_name())
    # MLflow-native async logging for fluent APIs (log_metric, log_param, …).
    _apply_mlflow_builtin_async()

    active = mlflow.active_run()
    if active is None:
        run_id_path = get_run_id_path()
        run_id = _read_run_id(run_id_path)
        if run_id is not None:
            try:
                active = mlflow.start_run(run_id=run_id)
            except Exception:
                active = None
        if active is None:
            active = mlflow.start_run(run_name=get_run_name(run_name or "run"))
            _write_run_id(run_id_path, active.info.run_id)
    else:
        run_id_path = get_run_id_path()
        _write_run_id(run_id_path, active.info.run_id)

    auto_tags = {}
    save_dir = get_save_dir()
    mode = os.environ.get("FLOWMATCHING_MLFLOW_MODE")
    if save_dir:
        auto_tags["save_dir"] = save_dir
    if mode:
        auto_tags["last_entry_mode"] = mode
    if auto_tags:
        set_tags_safe(auto_tags)
    if tags:
        set_tags_safe(tags)
    if params:
        log_params_safe(params)
    return active


def set_tags_safe(tags):
    if not MLFLOW_AVAILABLE or not tags:
        return
    try:
        clean_tags = {str(k): str(v) for k, v in tags.items() if v is not None}
        if clean_tags:
            mlflow.set_tags(clean_tags)
    except Exception:
        return


def infer_eval_metrics_log_step(save_dir=None, explicit: int | None = None) -> int:
    """
    Choose an MLflow step for eval/* metrics.

    Training logs (e.g. train/*) use stepped history; eval should also pass an explicit
    step so the UI keeps a consistent time axis and does not treat eval as "scalar-only"
    rows that look like missing training metrics.

    Order: explicit integer from caller, env MLFLOW_EVAL_LOG_STEP, checkpoint-last step,
    then a large default for standalone eval with no checkpoint.
    """
    if explicit is not None:
        coerced = _coerce_nonnegative_int_step(explicit)
        if coerced is not None:
            return coerced
    env = os.environ.get("MLFLOW_EVAL_LOG_STEP")
    if env is not None and str(env).strip() != "":
        env_step = _coerce_nonnegative_int_step(env)
        if env_step is not None:
            return env_step
    if save_dir:
        ckpt = Path(save_dir) / "checkpoints" / "checkpoint-last.pt"
        if ckpt.is_file():
            try:
                import torch

                try:
                    data = torch.load(ckpt, map_location="cpu", weights_only=False)
                except TypeError:
                    data = torch.load(ckpt, map_location="cpu")
                if isinstance(data, dict) and data.get("step") is not None:
                    return max(0, int(data["step"]))
            except Exception:
                pass
    return 10_000_000


def log_params_safe(params):
    if not MLFLOW_AVAILABLE or not params:
        return
    run_id = _active_run_id()
    existing = _existing_params(run_id)
    for key, value in params.items():
        if value is None:
            continue
        key = str(key)
        value = str(value)
        if existing.get(key) is not None:
            continue
        try:
            mlflow.log_param(key, value)
        except Exception:
            continue


def log_metrics_safe(metrics, step=None):
    if not MLFLOW_AVAILABLE or not metrics:
        return
    clean_metrics = {}
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        clean_metrics[str(key)] = numeric

    if not clean_metrics:
        return

    safe_step = None if step is None else _coerce_nonnegative_int_step(step)

    try:
        if safe_step is None:
            mlflow.log_metrics(clean_metrics)
        else:
            mlflow.log_metrics(clean_metrics, step=safe_step)
    except Exception:
        for key, value in clean_metrics.items():
            try:
                if safe_step is None:
                    mlflow.log_metric(key, value)
                else:
                    mlflow.log_metric(key, value, step=safe_step)
            except Exception:
                continue


def log_artifact_safe(path, artifact_path=None):
    if not MLFLOW_AVAILABLE:
        return
    if path is None or not os.path.exists(path):
        return
    try:
        mlflow.log_artifact(path, artifact_path=artifact_path)
    except Exception:
        return


def end_active_mlflow_run():
    if not MLFLOW_AVAILABLE:
        return
    if mlflow.active_run() is None:
        return
    try:
        mlflow.end_run()
    except Exception:
        return
