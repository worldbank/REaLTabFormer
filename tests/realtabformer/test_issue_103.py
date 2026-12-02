import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd


def _ensure_ml_stubs():  # noqa: C901
    """Install lightweight stubs only when optional ML dependencies are absent."""
    created = []
    if "datasets" not in sys.modules and importlib.util.find_spec("datasets") is None:
        ds_mod = types.ModuleType("datasets")

        class _FakeDataset:
            def __init__(self, rows, column_names=None):
                self._rows = rows
                self.column_names = column_names or []

            def __len__(self):
                return len(self._rows)

            def __getitem__(self, idx):
                return self._rows[idx]

            def train_test_split(self, test_size=0.1, seed=None):
                return {"train": self, "test": self}

            @classmethod
            def from_pandas(cls, df, preserve_index=False):
                return cls(
                    [{"input_ids": [0, 1, 2]} for _ in range(len(df))],
                    column_names=list(df.columns),
                )

            def map(self, fn, remove_columns=None, with_indices=False):
                return self

        ds_mod.Dataset = _FakeDataset
        ds_mod.utils = types.SimpleNamespace(
            disable_progress_bar=lambda: None,
            enable_progress_bar=lambda: None,
        )
        sys.modules["datasets"] = ds_mod
        created.append("datasets")

    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        torch_mod.tensor = lambda x: x
        torch_mod.Tensor = object
        torch_mod.device = str
        torch_mod.manual_seed = lambda seed: None
        torch_mod.save = lambda state, path: Path(path).write_bytes(b"weights")
        torch_mod.load = lambda path, map_location=None: {}
        torch_mod.cuda = types.SimpleNamespace(
            device_count=lambda: 0,
            manual_seed_all=lambda seed: None,
            empty_cache=lambda: None,
            is_available=lambda: False,
        )
        torch_mod.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        )
        torch_mod.nn = types.SimpleNamespace(Module=object)
        torch_mod.optim = types.SimpleNamespace(
            Optimizer=object,
            lr_scheduler=types.SimpleNamespace(LambdaLR=object),
        )
        torch_utils = types.ModuleType("torch.utils")
        torch_utils_data = types.ModuleType("torch.utils.data")
        torch_utils_data.DataLoader = object
        sys.modules["torch"] = torch_mod
        sys.modules["torch.utils"] = torch_utils
        sys.modules["torch.utils.data"] = torch_utils_data
        created.extend(["torch", "torch.utils", "torch.utils.data"])

    if (
        "transformers" not in sys.modules
        and importlib.util.find_spec("transformers") is None
    ):
        tf_mod = types.ModuleType("transformers")

        class _FakeConfig:
            def __init__(self, **kwargs):
                self.n_layer = kwargs.get("n_layer", 6)
                self.n_positions = kwargs.get("n_positions", 1024)
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def to_dict(self):
                return dict(self.__dict__)

            @classmethod
            def from_dict(cls, data):
                return cls(**data)

        class _FakeModel:
            def __init__(self, config=None):
                self.config = config
                self.device = "cpu"

            def state_dict(self):
                return {}

            def load_state_dict(self, state, strict=True):
                return types.SimpleNamespace(missing_keys=[])

            @classmethod
            def from_pretrained(cls, path):
                return cls()

        class _FakeTrainer:
            def __init__(self, *args, **kwargs):
                self.state = types.SimpleNamespace(
                    save_to_json=lambda path: Path(path).write_text("{}")
                )

            def train(self, resume_from_checkpoint=False):
                return None

            def save_model(self, output_dir):
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "model.safetensors").write_bytes(b"weights")
                (out / "config.json").write_text("{}")

        for attr in [
            "EarlyStoppingCallback",
            "EncoderDecoderModel",
            "PreTrainedModel",
            "Seq2SeqTrainer",
            "Seq2SeqTrainingArguments",
            "DefaultDataCollator",
            "DataCollator",
            "EvalPrediction",
            "PreTrainedTokenizerBase",
            "TrainerCallback",
            "TrainerControl",
            "TrainerState",
        ]:
            setattr(tf_mod, attr, MagicMock)

        tf_mod.EncoderDecoderConfig = _FakeConfig
        tf_mod.Trainer = _FakeTrainer
        tf_mod.TrainingArguments = lambda **kwargs: types.SimpleNamespace(**kwargs)
        tf_mod.logging = types.SimpleNamespace(get_logger=lambda *a: MagicMock())

        tf_models = types.ModuleType("transformers.models")
        tf_gpt2 = types.ModuleType("transformers.models.gpt2")
        tf_gpt2.GPT2Config = _FakeConfig
        tf_gpt2.GPT2LMHeadModel = _FakeModel

        tf_opt = types.ModuleType("transformers.optimization")
        tf_opt.get_scheduler = lambda *a, **kw: None

        sys.modules["transformers"] = tf_mod
        sys.modules["transformers.models"] = tf_models
        sys.modules["transformers.models.gpt2"] = tf_gpt2
        sys.modules["transformers.optimization"] = tf_opt
        created.extend(
            [
                "transformers",
                "transformers.models",
                "transformers.models.gpt2",
                "transformers.optimization",
            ]
        )

    return created


_ensure_ml_stubs()

import realtabformer.realtabformer as rtf_mod  # noqa: E402
from realtabformer import REaLTabFormer  # noqa: E402


def test_fit_with_default_gen_kwargs_and_save_full_every_epoch(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {
            "a": list(range(30)),
            "b": [f"cat_{i % 3}" for i in range(30)],
        }
    )

    class _DummyTrainer:
        def __init__(self, *args, **kwargs):
            self.state = types.SimpleNamespace(
                save_to_json=lambda path: Path(path).write_text(
                    json.dumps({"epoch": 5})
                )
            )

        def train(self, resume_from_checkpoint=False):
            return None

        def save_model(self, output_dir):
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_bytes(b"weights")

    class _DummyModel:
        def __init__(self, config=None):
            self.config = config
            self.device = "cpu"

        def state_dict(self):
            return {}

        def load_state_dict(self, state):
            return None

        @classmethod
        def from_pretrained(cls, path):
            return cls()

    monkeypatch.setattr(rtf_mod, "ResumableTrainer", _DummyTrainer)
    monkeypatch.setattr(rtf_mod, "GPT2LMHeadModel", _DummyModel)
    monkeypatch.setattr(
        rtf_mod.SyntheticDataBench,
        "compute_sensitivity_threshold",
        staticmethod(lambda **kwargs: [0.1, 0.2]),
    )
    monkeypatch.setattr(
        rtf_mod.SyntheticDataBench,
        "compute_sensitivity_metric",
        staticmethod(lambda **kwargs: 0.05),
    )

    checkpoints_dir = tmp_path / "checkpoints"
    samples_dir = tmp_path / "samples"
    full_save_dir = tmp_path / "full_save"

    model = REaLTabFormer(
        model_type="tabular",
        epochs=6,
        checkpoints_dir=checkpoints_dir.as_posix(),
        samples_save_dir=samples_dir.as_posix(),
        full_save_dir=full_save_dir.as_posix(),
    )

    sample_calls = []

    def _fake_sample(self, n_samples=None, device="cuda", **kwargs):
        sample_calls.append((n_samples, device, kwargs))
        return df.iloc[:n_samples].copy()

    monkeypatch.setattr(REaLTabFormer, "sample", _fake_sample)

    # Call fit() leaving gen_kwargs and save_full_every_epoch at their defaults.
    model.fit(df, device="cpu", num_bootstrap=1, n_critic=5)

    assert len(sample_calls) == 2
    assert all(kwargs == {} for _, _, kwargs in sample_calls)
    assert model.experiment_id is not None

    epoch_5_dir = full_save_dir / "epoch_005" / model.experiment_id
    assert (epoch_5_dir / "rtf_config.json").exists()
    assert (epoch_5_dir / "rtf_model.pt").exists()

    loaded = REaLTabFormer.load_from_dir(epoch_5_dir)
    assert loaded.experiment_id == model.experiment_id
    assert isinstance(loaded.full_save_dir, Path)
    assert loaded.full_save_dir == full_save_dir

    # Verify explicit gen_kwargs continue to forward to sample().
    sample_calls.clear()
    model.fit(
        df,
        device="cpu",
        num_bootstrap=1,
        n_critic=5,
        save_full_every_epoch=0,
        gen_kwargs={"gen_batch": 16},
    )
    assert len(sample_calls) == 2
    assert all(kwargs == {"gen_batch": 16} for _, _, kwargs in sample_calls)
