"""Tests for atmcast.loader: parser, checksum, download and summary.

Every fixture is a tiny synthetic file created on the fly. The tests never use
the network and never need the real NN5 data.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmcast import loader

SAMPLE_TSF = """\
# Synthetic file for unit tests - NOT the NN5 data.
@relation synthetic_sample
@attribute series_name string
@attribute start_timestamp date
@frequency daily
@horizon 14
@missing true
@equallength true
@data
A1:2000-01-01 00-00-00:1.0,2.5,?,4.0,0
A2:2000-01-01 00-00-00:?,?,3.5,7.25,8
"""


def _md5(payload: bytes) -> str:
    return hashlib.md5(payload, usedforsecurity=False).hexdigest()


def _write_zip(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def test_parse_tsf_returns_long_table() -> None:
    dataset = loader.parse_tsf(SAMPLE_TSF)

    assert list(dataset.data.columns) == ["series_id", "date", "value"]
    assert len(dataset.data) == 10  # 2 series x 5 days
    assert dataset.metadata["frequency"] == "daily"
    a1 = dataset.data[dataset.data["series_id"] == "A1"]
    assert a1["date"].iloc[0] == pd.Timestamp("2000-01-01")
    assert a1["date"].iloc[-1] == pd.Timestamp("2000-01-05")
    assert a1["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()


def test_parse_tsf_marks_missing_values_as_nan() -> None:
    dataset = loader.parse_tsf(SAMPLE_TSF)

    a1 = dataset.data.loc[dataset.data["series_id"] == "A1", "value"].to_numpy()
    assert np.isnan(a1[2])
    assert not np.isnan(a1[[0, 1, 3, 4]]).any()
    assert a1[4] == 0.0  # a real zero is not a missing value


def test_parse_tsf_rejects_unparsable_value() -> None:
    broken = SAMPLE_TSF.replace("1.0,2.5", "1.0,abc")

    with pytest.raises(ValueError, match="A1"):
        loader.parse_tsf(broken)


def test_parse_tsf_rejects_unsupported_attribute_layout() -> None:
    broken = SAMPLE_TSF.replace(
        "@attribute start_timestamp date",
        "@attribute start_timestamp date\n@attribute region string",
    )

    with pytest.raises(ValueError, match="attribute layout"):
        loader.parse_tsf(broken)


def test_parse_tsf_requires_data_section() -> None:
    with pytest.raises(ValueError, match="@data"):
        loader.parse_tsf("@attribute series_name string\n")


# --------------------------------------------------------------------------- #
# Facts computed from the data
# --------------------------------------------------------------------------- #
def test_summarize_counts_facts_from_the_data() -> None:
    facts = loader.summarize(loader.parse_tsf(SAMPLE_TSF).data)

    assert facts["n_series"] == 2
    assert facts["n_rows"] == 10
    assert facts["days_per_series_min"] == facts["days_per_series_max"] == 5
    assert facts["all_series_share_dates"] is True
    assert (facts["date_min"], facts["date_max"]) == ("2000-01-01", "2000-01-05")
    assert facts["n_missing"] == 3
    assert facts["pct_missing"] == pytest.approx(30.0)
    assert facts["n_series_with_missing"] == 2
    assert facts["max_missing_in_one_series"] == 2
    assert facts["n_zero"] == 1
    assert facts["n_negative"] == 0
    assert facts["value_min"] == 0.0
    assert facts["value_max"] == 8.0
    assert facts["value_median"] == pytest.approx(3.5)


# --------------------------------------------------------------------------- #
# Checksum, zip reading, download
# --------------------------------------------------------------------------- #
def test_verify_md5_accepts_matching_and_rejects_other_checksum(tmp_path: Path) -> None:
    file = tmp_path / "x.bin"
    file.write_bytes(b"hello")

    loader.verify_md5(file, _md5(b"hello"))  # must not raise
    with pytest.raises(ValueError, match="Checksum mismatch"):
        loader.verify_md5(file, "0" * 32)


def test_read_tsf_text_from_zip(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    _write_zip(archive, {"sample.tsf": SAMPLE_TSF})

    assert loader.read_tsf_text(archive) == SAMPLE_TSF


@pytest.mark.parametrize("members", [{}, {"a.tsf": SAMPLE_TSF, "b.tsf": SAMPLE_TSF}])
def test_read_tsf_text_requires_exactly_one_tsf_in_zip(
    tmp_path: Path, members: dict[str, str]
) -> None:
    archive = tmp_path / "bad.zip"
    _write_zip(archive, members)

    with pytest.raises(ValueError, match="exactly one"):
        loader.read_tsf_text(archive)


def test_download_file_keeps_only_verified_files(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"payload")
    dest = tmp_path / "out" / "copy.bin"

    result = loader.download_file(source.as_uri(), dest, _md5(b"payload"))

    assert result == dest
    assert dest.read_bytes() == b"payload"
    assert not list(dest.parent.glob("*.part"))


def test_download_file_rejects_wrong_checksum_and_leaves_nothing(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"payload")
    dest = tmp_path / "out" / "copy.bin"

    with pytest.raises(ValueError, match="Checksum mismatch"):
        loader.download_file(source.as_uri(), dest, "0" * 32)

    assert not dest.exists()
    assert not list(dest.parent.glob("*.part"))


def test_download_file_skips_download_when_valid_file_exists(tmp_path: Path) -> None:
    dest = tmp_path / "copy.bin"
    dest.write_bytes(b"payload")
    unused_source = (tmp_path / "does_not_exist.bin").as_uri()  # would fail if it were used

    assert loader.download_file(unused_source, dest, _md5(b"payload")) == dest


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def test_cli_summary_prints_facts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = tmp_path / "synthetic.zip"
    _write_zip(archive, {"synthetic.tsf": SAMPLE_TSF})

    exit_code = loader.main(["summary", "--path", str(archive)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Integrity check:         skipped" in output  # custom files are not checksum-verified
    assert any(
        line.startswith("Series:") and line.split()[-1] == "2" for line in output.splitlines()
    )


def test_cli_download_reports_network_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(loader, "NN5_URL", (tmp_path / "missing.zip").as_uri())

    exit_code = loader.main(["download", "--source", "zenodo", "--dest", str(tmp_path / "raw")])

    assert exit_code == 1
    assert "Zenodo download failed" in capsys.readouterr().err


def test_cli_download_auto_falls_back_to_tspred_when_zenodo_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(loader, "NN5_URL", (tmp_path / "missing.zip").as_uri())  # Zenodo "unreachable"
    monkeypatch.setattr(loader, "fetch_tspred", lambda dest: [dest / "NN5.A.rda"])  # no real network

    exit_code = loader.main(["download", "--dest", str(tmp_path / "raw")])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Falling back" in captured.err
    assert "fallback source" in captured.out


def test_cli_download_never_falls_back_after_a_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong_file = tmp_path / "wrong.zip"
    wrong_file.write_bytes(b"this is not the official file")
    monkeypatch.setattr(loader, "NN5_URL", wrong_file.as_uri())
    monkeypatch.setattr(loader, "fetch_tspred", lambda dest: pytest.fail("must not fall back"))

    exit_code = loader.main(["download", "--dest", str(tmp_path / "raw")])

    assert exit_code == 2
    assert "Download rejected" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Fallback source (TSPred .rda files), source selection, source comparison
# --------------------------------------------------------------------------- #
def _write_rda_pair(raw_dir: Path) -> None:
    """Write synthetic stand-ins for NN5.A.rda (3 training days) and NN5.A.cont.rda (2 days)."""
    import pyreadr

    train = pd.DataFrame({"NN5.001": [1.0, np.nan, 3.0], "NN5.002": [4.0, 5.0, 0.0]})
    cont = pd.DataFrame({"NN5.001": [7.0, 8.0], "NN5.002": [9.0, 10.0]})
    pyreadr.write_rdata(str(raw_dir / "NN5.A.rda"), train, df_name="NN5.A")
    pyreadr.write_rdata(str(raw_dir / "NN5.A.cont.rda"), cont, df_name="NN5.A.cont")


def test_load_tspred_stacks_training_and_continuation_days(tmp_path: Path) -> None:
    _write_rda_pair(tmp_path)

    dataset = loader.load_tspred(tmp_path, verify=False)

    data = dataset.data
    assert sorted(data["series_id"].unique()) == ["T1", "T2"]
    assert len(data) == 10  # 2 series x (3 + 2) days
    t1 = data[data["series_id"] == "T1"]
    assert t1["date"].iloc[0] == pd.Timestamp(loader.NN5_START_DATE)
    assert t1["date"].iloc[-1] == pd.Timestamp(loader.NN5_START_DATE) + pd.Timedelta(days=4)
    assert np.isnan(t1["value"].iloc[1])
    assert t1["value"].iloc[3] == 7.0  # first continuation day follows the last training day
    assert dataset.metadata["source"] == "tspred-github"


def test_load_tspred_verifies_checksums_by_default(tmp_path: Path) -> None:
    _write_rda_pair(tmp_path)  # synthetic files do not match the pinned SHA-256 values

    with pytest.raises(ValueError, match="Checksum mismatch"):
        loader.load_tspred(tmp_path)


def test_load_nn5_prefers_official_zip_and_reports_missing_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No NN5 data"):
        loader.load_nn5(tmp_path)

    _write_rda_pair(tmp_path)
    (tmp_path / loader.NN5_ZIP_NAME).write_bytes(b"not a real zip")  # official name present
    with pytest.raises(ValueError, match="Checksum mismatch"):  # official file is tried first
        loader.load_nn5(tmp_path)


def test_compare_datasets_detects_identical_and_different_sources() -> None:
    data = loader.parse_tsf(SAMPLE_TSF).data

    assert loader.compare_datasets(data, data.copy())["identical"] is True

    changed = data.copy()
    changed.loc[0, "value"] = 99.0
    result = loader.compare_datasets(data, changed)
    assert result["identical"] is False
    assert result["max_abs_difference"] == pytest.approx(98.0)

    moved_nan = data.copy()
    moved_nan.loc[1, "value"] = np.nan  # a different missing position
    assert loader.compare_datasets(data, moved_nan)["same_missing_positions"] is False


def test_load_nn5_falls_back_to_tspred_when_the_official_file_cannot_be_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_rda_pair(tmp_path)
    official = tmp_path / loader.NN5_ZIP_NAME
    _write_zip(official, {"x.tsf": "@data\nnot a series line\n"})  # right checksum (patched below) but unparsable
    monkeypatch.setattr(loader, "NN5_MD5", _md5(official.read_bytes()))
    monkeypatch.setattr(loader, "TSPRED_FILES", {name: loader.file_digest(tmp_path / name, "sha256") for name in ("NN5.A.rda", "NN5.A.cont.rda")})

    dataset = loader.load_nn5(tmp_path)

    assert dataset.metadata["source"] == "tspred-github"
    assert "could not be parsed" in capsys.readouterr().err


def test_load_nn5_explains_how_to_get_the_fallback_when_nothing_else_is_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    official = tmp_path / loader.NN5_ZIP_NAME
    _write_zip(official, {"x.tsf": "@data\nnot a series line\n"})
    monkeypatch.setattr(loader, "NN5_MD5", _md5(official.read_bytes()))

    with pytest.raises(ValueError, match="fallback"):
        loader.load_nn5(tmp_path)
