import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd


def _ensure_ml_stubs():  # noqa: C901
    """Install lightweight stubs only when optional ML dependencies are absent."""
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


_ensure_ml_stubs()

from realtabformer import data_utils as du  # noqa: E402
from realtabformer.rtf_analyze import SyntheticDataBench  # noqa: E402
from realtabformer.rtf_sampler import TabularSampler  # noqa: E402


def test_process_data_handles_missing_values():
    df = pd.DataFrame(
        {
            "int_with_na": [1, 2, np.nan, 4],
            "float_with_na": [1.5, np.nan, 2.5, 3.5],
            "nullable_float_with_na": pd.Series(
                [1.5, pd.NA, 2.5, 3.5], dtype="Float64"
            ),
            "dt_with_nat": pd.to_datetime(
                ["2020-01-01", None, "2020-01-03", "2020-01-04"]
            ),
            "str_with_na": ["a", None, "c", "d"],
            "obj_with_na": pd.Series(["x", np.nan, "z", "w"], dtype=object),
        }
    )

    processed_df, _ = du.process_data(
        df, numeric_max_len=10, numeric_precision=4, numeric_nparts=2
    )
    assert len(processed_df) == len(df)
    assert not processed_df.isna().any().any()

    vocab = du.build_vocab(
        processed_df, special_tokens=du.SpecialTokens.tokens(), add_columns=False
    )
    assert du.SpecialTokens.UNK in vocab["token2id"]


def test_process_datetime_all_nat():
    s = pd.Series(pd.to_datetime([None, None]))
    series, transform_data = du.process_datetime_data(s)
    assert transform_data["mean_date"] == 0
    assert len(series) == 2


def test_compute_sensitivity_metric_with_numeric_nans():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0] * 5,
            "b": [10, 20, 30, np.nan, 50, 60] * 5,
        }
    )
    val = SyntheticDataBench.compute_sensitivity_metric(
        original=df.iloc[:15].copy(),
        synthetic=df.iloc[15:22].copy(),
        test=df.iloc[22:].copy(),
        qt_interval=2,
    )
    assert np.isfinite(val)


def test_compute_sensitivity_metric_with_mixed_nans_and_nullable_dtypes():
    original = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0],
            "i64": pd.Series([1, pd.NA, 3, 4, 5], dtype="Int64"),
            "cat": pd.Series(["a", pd.NA, "b", "a", "c"], dtype="string"),
            "obj": pd.Series(["x", pd.NA, None, np.nan, "y"], dtype=object),
            "dt": pd.to_datetime(
                ["2020-01-01", None, "2020-01-03", "2020-01-04", "2020-01-05"]
            ),
        }
    )
    test = pd.DataFrame(
        {
            "num": [np.nan, np.nan],
            "i64": pd.Series([pd.NA, 2], dtype="Int64"),
            "cat": pd.Series([pd.NA, "a"], dtype="string"),
            "obj": pd.Series([pd.NA, "x"], dtype=object),
            "dt": pd.to_datetime([None, "2020-01-02"]),
        }
    )
    synthetic = pd.DataFrame(
        {
            "num": [2.0, 3.0],
            "i64": pd.Series([3, pd.NA], dtype="Int64"),
            "cat": pd.Series(["b", pd.NA], dtype="string"),
            "obj": pd.Series(["y", None], dtype=object),
            "dt": pd.to_datetime(["2020-01-01", None]),
        }
    )
    val = SyntheticDataBench.compute_sensitivity_metric(
        original=original,
        synthetic=synthetic,
        test=test,
        qt_interval=2,
    )
    assert np.isfinite(val)


def test_sampler_roundtrip_with_missing_values():
    train_df = pd.DataFrame(
        {
            "float_na": [1.5, np.nan, 2.5, 3.5],
            "nullable_int": pd.Series([10, pd.NA, 30, 40], dtype="Int64"),
            "nullable_float": pd.Series([1.25, pd.NA, 2.5, 3.75], dtype="Float64"),
            "dt_na": pd.to_datetime(
                ["2020-01-01", None, "2020-01-03", "2020-01-05"]
            ),
            "obj_na": pd.Series(["x", np.nan, "z", "w"], dtype=object),
        }
    )

    processed_df, col_transform_data = du.process_data(
        train_df, numeric_max_len=10, numeric_precision=4, numeric_nparts=2
    )
    processed_columns = processed_df.columns.to_list()
    vocab = du.build_vocab(
        processed_df, special_tokens=du.SpecialTokens.tokens(), add_columns=False
    )
    col_idx_ids = {
        ix: vocab["column_token_ids"][col] for ix, col in enumerate(processed_columns)
    }

    class _DummyModel:
        device = "cpu"

        def eval(self):
            return self

        def to(self, device):
            return self

    column_has_missing = (train_df.isnull().sum() > 0).to_dict()
    sampler = TabularSampler(
        model_type=du.ModelType.tabular,
        model=_DummyModel(),
        vocab=vocab,
        processed_columns=processed_columns,
        max_length=len(processed_columns) + 2,
        col_size=len(processed_df),
        col_idx_ids=col_idx_ids,
        columns=train_df.columns.to_list(),
        datetime_columns=["dt_na"],
        column_dtypes=train_df.dtypes.astype(str).to_dict(),
        column_has_missing=column_has_missing,
        drop_na_cols=[c for c, m in column_has_missing.items() if not m],
        col_transform_data=col_transform_data,
        random_state=1029,
        device="cpu",
    )

    bos_id = vocab["token2id"][du.SpecialTokens.BOS]
    eos_id = vocab["token2id"][du.SpecialTokens.EOS]
    sample_rows = [
        [bos_id] + [vocab["token2id"][val] for val in row.tolist()] + [eos_id]
        for _, row in processed_df.iterrows()
    ]

    out_df = sampler._processes_sample(
        sample_outputs=np.array(sample_rows),
        vocab=vocab,
    )

    assert len(out_df) == 4
    assert np.isclose(out_df["float_na"].iloc[0], 1.5)
    assert pd.isna(out_df["float_na"].iloc[1])
    assert out_df["nullable_int"].iloc[0] == 10
    assert pd.isna(out_df["nullable_int"].iloc[1])
    assert np.isclose(out_df["nullable_float"].iloc[0], 1.25)
    assert pd.isna(out_df["nullable_float"].iloc[1])
    assert out_df["dt_na"].iloc[0] == pd.Timestamp("2020-01-01")
    assert pd.isna(out_df["dt_na"].iloc[1])
    assert out_df["dt_na"].iloc[3] == pd.Timestamp("2020-01-05")
    assert out_df["obj_na"].iloc[0] == "x"
    assert pd.isna(out_df["obj_na"].iloc[1])
