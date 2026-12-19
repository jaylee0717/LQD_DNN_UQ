"""Load model code only when a runner starts fitting."""
import importlib
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace


def load_models(source_dir, *, predictive=False):
    """Use the bundled modules or a compatible external --source-dir."""
    src = Path(source_dir).resolve()
    bundled = src == Path(__file__).resolve().parents[1] / "LQD_DNN"
    package = "LQD_DNN"
    if not bundled:
        # Dedicated package preserves relative imports in the original flat files.
        package = f"_lqd_external_{abs(hash(src))}"
        module = ModuleType(package)
        module.__path__ = [str(src)]
        sys.modules[package] = module

    def load(name):
        path = src / (name + ".py")
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Check --source-dir.")
        return importlib.import_module(f"{package}.{name}")

    training = load("training")
    if not bundled:
        # Older copies only implement train_model and reformat_data.
        from LQD_DNN import training as shared
        training = SimpleNamespace(
            train_model=training.train_model,
            tune_dnn=partial(shared.tune_dnn, fit_fn=training.train_model),
            dnn_data=partial(shared.dnn_data, formatter=training.reformat_data),
            split_center_and_format=partial(shared.split_center_and_format,
                                            formatter=training.reformat_data),
        )
    if predictive:
        import tensorflow as tf
        return training, load("uncertainty"), tf

    coverage = load("metrics" if bundled else "utils").calculate_y_coverage_metrics
    try:
        integrate = load("transformations").lqd_to_quantile
    except ModuleNotFoundError as exc:
        if exc.name != "KDEpy":
            raise
        integrate = None
    return training, coverage, integrate
