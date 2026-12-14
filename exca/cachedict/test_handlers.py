# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import torch

from . import dumpcontext


@pytest.mark.parametrize("cache_type", ["PandasDataFrame", "ParquetPandasDataFrame"])
def test_dataframe_roundtrip(tmp_path: Path, cache_type: str) -> None:
    df = pd.DataFrame(
        [{"type": "Word", "text": "None"}, {"type": "Something", "number": 12}]
    )
    ctx = dumpcontext.DumpContext(tmp_path, key="dataframe")
    with ctx:
        info = ctx.dump(df, cache_type=cache_type)
    reloaded = ctx.load(info)
    assert reloaded.loc[0, "text"] == "None"
    assert pd.isna(reloaded.loc[1, "text"])
    assert pd.isna(reloaded.loc[0, "number"])
    assert set(reloaded.columns) == set(df.columns)


@pytest.mark.parametrize("ch_type", ["eeg", "ecog", "seeg", "mag", "grad", "ref_meg"])
@pytest.mark.parametrize("cache_type", ["MneRawFif", "MneRawBrainVision"])
def test_mne_raw_roundtrip(tmp_path: Path, ch_type: str, cache_type: str) -> None:
    info = mne.create_info(4, sfreq=64, ch_types=[ch_type] * 4)
    raw = mne.io.RawArray(np.random.rand(4, 64 * 60), info=info)
    ctx = dumpcontext.DumpContext(tmp_path, key="raw")
    with ctx:
        info = ctx.dump(raw, cache_type=cache_type)
    reloaded = ctx.load(info)
    assert isinstance(reloaded, mne.io.BaseRaw)
    assert np.allclose(raw.get_data(), reloaded.get_data(), atol=1e-8)


@pytest.mark.parametrize("data", [torch.arange(8)[:2], torch.tensor(7)])
def test_torch_roundtrip(tmp_path: Path, data: torch.Tensor) -> None:
    ctx = dumpcontext.DumpContext(tmp_path, key="tensor")
    with ctx:
        info = ctx.dump(data, cache_type="TorchTensor")
    size = sum(f.stat().st_size for f in tmp_path.rglob("*.data"))
    assert size == data.nbytes, f"wrote {size} bytes for a {data.nbytes}-byte view"
    reloaded = ctx.load(info)
    torch.testing.assert_close(reloaded, data)


@pytest.mark.parametrize(
    "string,expected",
    [
        (
            "whave\t-er I want/to\nput i^n there",
            "whave--er-I-want-to-put-i^n-there-391137b5",
        ),
        (
            "whave\t-er I want/to put i^n there",
            "whave--er-I-want-to-put-i^n-there-cef06284",
        ),
        (50 * "a" + 50 * "b", 40 * "a" + "[.]" + 40 * "b" + "-932620a9"),
        (51 * "a" + 50 * "b", 40 * "a" + "[.]" + 40 * "b" + "-86bb658a"),
    ],
)
def test_string_uid(string: str, expected: str) -> None:
    assert dumpcontext.string_uid(string) == expected
