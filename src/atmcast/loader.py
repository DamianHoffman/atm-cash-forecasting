"""Load the NN5 daily ATM dataset into a tidy pandas table (one row per ATM and day).

Two sources give the same competition data:

* ``zenodo`` (official): the Monash .tsf file ``nn5_daily_dataset_with_missing_values.zip``
  (Zenodo record 4656110, CC BY 4.0), verified with the md5 printed on the record page.
* ``tspred`` (fallback): the same NN5 competition data as distributed in the R package TSPred
  (GitHub), pinned to one commit and verified with SHA-256. It is used only when Zenodo is not
  reachable. ``python -m atmcast.loader compare-sources`` checks cell by cell that both sources
  hold identical numbers (run it wherever Zenodo is reachable, e.g. in GitHub Actions).

The .tsf format stores one line per series (a "wide" layout): name, start date and a
comma-separated list of daily values, where "?" marks a missing value. For pandas and SQL it is
more convenient to have one row per series and day (a "long" layout): series_id, date, value.

Run from the repository root:

    python -m atmcast.loader download          # official file; falls back to TSPred if Zenodo is blocked
    python -m atmcast.loader summary           # facts computed from the data
    python -m atmcast.loader compare-sources   # official file vs fallback, cell by cell
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --- Official source: Zenodo record 4656110 (licence CC BY 4.0) -------------------------------
NN5_ZIP_NAME = "nn5_daily_dataset_with_missing_values.zip"
NN5_URL = (
    "https://zenodo.org/records/4656110/files/"
    "nn5_daily_dataset_with_missing_values.zip?download=1"
)
NN5_MD5 = "2529489455b2d9f730fbb3c65d39df88"  # printed on the Zenodo record page for this file

# --- Fallback source: R package TSPred on GitHub, pinned to one commit -----------------------
TSPRED_COMMIT = "75d706b876dfb60ff47ab142edee2a1946d639ba"
TSPRED_BASE_URL = f"https://raw.githubusercontent.com/rebeccasalles/TSPred/{TSPRED_COMMIT}/data/"
TSPRED_FILES = {
    "NN5.A.rda": "1244b35a2dbfdfaf7f523a6386d889435d4c1eb37659cdabd71ef41e4b58cc25",  # training days
    "NN5.A.cont.rda": "a24e717b2439a7351b7d630e7a562ed41d91ba65e6bc339ec6bca35d603b65d7",  # 56 continuation days
}
# The R files contain no dates. Day 1 is the first day of every series in the Monash .tsf header
# and in the NN5 competition description; calendar.py cross-checks it against bank holidays.
NN5_START_DATE = "1996-03-18"

DEFAULT_RAW_DIR = Path("data/raw")
MISSING_MARKER = "?"
_TIMESTAMP_FORMATS = ("%Y-%m-%d %H-%M-%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d")
_PANDAS_FREQUENCY = {"daily": "D"}


class ChecksumError(ValueError):
    """A file does not have the expected checksum (corrupted, or not the official file)."""


@dataclass(frozen=True)
class TsfDataset:
    """Header tags (e.g. frequency, source) and all series in one long table."""

    metadata: dict[str, str]
    data: pd.DataFrame  # columns: series_id, date, value (NaN means missing)


# --------------------------------------------------------------------------- #
# Checksums and download
# --------------------------------------------------------------------------- #
def file_digest(path: Path, algorithm: str = "md5", chunk_size: int = 1 << 20) -> str:
    """Return the hex digest of a file (a fingerprint: any change gives a different digest)."""
    options = {"usedforsecurity": False} if algorithm == "md5" else {}
    digest = hashlib.new(algorithm, **options)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_of_file(path: Path) -> str:
    """Return the hex md5 digest of a file."""
    return file_digest(path, "md5")


def verify_digest(path: Path, expected: str, algorithm: str = "md5") -> None:
    """Raise ValueError if the digest of ``path`` differs from ``expected``."""
    actual = file_digest(path, algorithm)
    if actual != expected.lower():
        raise ChecksumError(
            f"Checksum mismatch for {path.name}: expected {algorithm} {expected}, got {actual}. "
            "The file is corrupted or is not the official one."
        )


def verify_md5(path: Path, expected_md5: str) -> None:
    """Raise ValueError if the md5 of ``path`` differs from ``expected_md5``."""
    verify_digest(path, expected_md5, "md5")


def download_file(
    url: str, dest: Path, expected_digest: str, algorithm: str = "md5", timeout: int = 60
) -> Path:
    """Download ``url`` to ``dest`` and keep the file only if its checksum is correct.

    The bytes are written to a temporary ``.part`` file first, so a broken or wrong download can
    never be mistaken for the real file. If ``dest`` already exists with the right checksum,
    nothing is downloaded.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and file_digest(dest, algorithm) == expected_digest.lower():
        return dest

    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "atmos-data-fetch/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify_digest(part, expected_digest, algorithm)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)  # no-op after a successful replace()
    return dest


def fetch_tspred(dest_dir: Path) -> list[Path]:
    """Download the two TSPred .rda files (pinned commit, SHA-256 verified) into ``dest_dir``."""
    return [
        download_file(TSPRED_BASE_URL + name, dest_dir / name, digest, algorithm="sha256")
        for name, digest in TSPRED_FILES.items()
    ]


# --------------------------------------------------------------------------- #
# Parsing the Monash .tsf format
# --------------------------------------------------------------------------- #
def read_tsf_text(path: Path) -> str:
    """Return the text of a .tsf file, or of the single .tsf inside a .zip archive."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".tsf")]
            if len(members) != 1:
                raise ValueError(
                    f"Expected exactly one .tsf file in {path.name}, found {len(members)}: {members}"
                )
            return archive.read(members[0]).decode("utf-8-sig")
    return path.read_text(encoding="utf-8-sig")


def parse_tsf(text: str) -> TsfDataset:
    """Parse the text of a Monash .tsf file into a long table.

    Supported layout (the one used by the NN5 file): the attributes ``series_name`` and
    ``start_timestamp``, a daily frequency, and data lines ``name:start_timestamp:v1,v2,...``
    where "?" means a missing value. Anything else raises ValueError, so a different file never
    loads silently.
    """
    metadata: dict[str, str] = {}
    attributes: list[str] = []
    data_lines: list[tuple[int, str]] = []
    in_data = False

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue  # blank lines and comments
        if in_data:
            data_lines.append((line_no, line))
        elif line.lower() == "@data":
            in_data = True
        elif line.lower().startswith("@attribute"):
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"Line {line_no}: malformed attribute line {line!r}")
            attributes.append(parts[1])
        elif line.startswith("@"):
            tag, _, value = line[1:].partition(" ")
            metadata[tag.lower()] = value.strip()
        else:
            raise ValueError(
                f"Line {line_no}: expected a header line starting with '@', got {line[:40]!r}"
            )

    if not in_data:
        raise ValueError("No '@data' line found: this does not look like a .tsf file.")
    if attributes != ["series_name", "start_timestamp"]:
        raise ValueError(
            f"Unsupported attribute layout {attributes}; expected ['series_name', 'start_timestamp']."
        )
    frequency = metadata.get("frequency", "")
    if frequency not in _PANDAS_FREQUENCY:
        raise ValueError(
            f"Unsupported frequency {frequency!r}; only {sorted(_PANDAS_FREQUENCY)} is implemented."
        )

    frames = [
        _parse_series_line(line, line_no, _PANDAS_FREQUENCY[frequency])
        for line_no, line in data_lines
    ]
    if not frames:
        raise ValueError("The '@data' section contains no series.")
    return TsfDataset(metadata=metadata, data=pd.concat(frames, ignore_index=True))


def _parse_timestamp(text: str, line_no: int) -> pd.Timestamp:
    """Parse a start timestamp such as '1996-03-18 00-00-00' (the Monash convention)."""
    for fmt in _TIMESTAMP_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text.strip(), fmt))
        except ValueError:
            continue
    raise ValueError(f"Line {line_no}: unrecognised start timestamp {text!r}")


def _parse_series_line(line: str, line_no: int, freq: str) -> pd.DataFrame:
    """Turn one data line ``name:start_timestamp:v1,v2,...`` into a long table for that series."""
    if line.count(":") < 2:
        raise ValueError(
            f"Line {line_no}: expected 'name:start_timestamp:values', got {line[:40]!r}"
        )
    name, rest = line.split(":", 1)  # the name is before the first colon
    start_text, values_text = rest.rsplit(":", 1)  # the values are after the last colon
    start = _parse_timestamp(start_text, line_no)

    tokens = values_text.split(",")
    values = np.empty(len(tokens), dtype=float)
    for position, token in enumerate(tokens):
        token = token.strip()
        if token == MISSING_MARKER:
            values[position] = np.nan
        else:
            try:
                values[position] = float(token)
            except ValueError as error:
                raise ValueError(
                    f"Series {name!r}, value #{position}: cannot parse {token!r} as a number"
                ) from error

    dates = pd.date_range(start=start, periods=len(values), freq=freq)
    return pd.DataFrame({"series_id": name, "date": dates, "value": values})


# --------------------------------------------------------------------------- #
# Fallback source (R files) and source selection
# --------------------------------------------------------------------------- #
def load_tspred(raw_dir: Path = DEFAULT_RAW_DIR, verify: bool = True) -> TsfDataset:
    """Load NN5 from the two TSPred .rda files: training days followed by the continuation days.

    Columns ``NN5.001`` ... ``NN5.111`` become the series ``T1`` ... ``T111`` (the Monash naming).
    """
    import pyreadr  # imported here because only this fallback source needs it

    paths = {name: raw_dir / name for name in TSPRED_FILES}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m atmcast.loader download'.")
        if verify:
            verify_digest(path, TSPRED_FILES[name], "sha256")

    train = pyreadr.read_r(str(paths["NN5.A.rda"]))["NN5.A"]
    continuation = pyreadr.read_r(str(paths["NN5.A.cont.rda"]))["NN5.A.cont"]
    expected_columns = [f"NN5.{i:03d}" for i in range(1, train.shape[1] + 1)]
    if list(train.columns) != expected_columns or list(continuation.columns) != expected_columns:
        raise ValueError("Unexpected column names in the TSPred files (expected NN5.001, NN5.002, ...).")

    wide = pd.concat([train, continuation], ignore_index=True).astype(float)
    dates = pd.date_range(NN5_START_DATE, periods=len(wide), freq="D")
    frames = [
        pd.DataFrame({"series_id": f"T{i}", "date": dates, "value": wide[column].to_numpy()})
        for i, column in enumerate(wide.columns, start=1)
    ]
    metadata = {
        "source": "tspred-github",
        "frequency": "daily",
        "start_date_assumed": NN5_START_DATE,
        "tspred_commit": TSPRED_COMMIT,
        "training_days": str(len(train)),
        "continuation_days": str(len(continuation)),
    }
    return TsfDataset(metadata=metadata, data=pd.concat(frames, ignore_index=True))


def load_official(raw_dir: Path = DEFAULT_RAW_DIR) -> TsfDataset:
    """Load the official Monash .tsf zip (md5 verified)."""
    path = raw_dir / NN5_ZIP_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'python -m atmcast.loader download'.")
    verify_md5(path, NN5_MD5)
    dataset = parse_tsf(read_tsf_text(path))
    return TsfDataset(metadata={**dataset.metadata, "source": "zenodo-monash"}, data=dataset.data)


def load_nn5(raw_dir: Path = DEFAULT_RAW_DIR) -> TsfDataset:
    """Load the official file if it is present, otherwise the TSPred fallback.

    A file with the wrong checksum is never replaced silently. If the official file has the right
    checksum but cannot be parsed, the TSPred copy is used (with a warning) when it is present.
    """
    official_present = (raw_dir / NN5_ZIP_NAME).exists()
    fallback_present = all((raw_dir / name).exists() for name in TSPRED_FILES)
    if official_present:
        try:
            return load_official(raw_dir)
        except ChecksumError:
            raise
        except ValueError as error:
            if not fallback_present:
                raise ValueError(
                    f"The official file could not be parsed ({error}). "
                    "Run 'python -m atmcast.loader download --source tspred' to get the fallback copy."
                ) from error
            print(f"Warning: the official file could not be parsed ({error}); using the TSPred copy instead.", file=sys.stderr)
    if fallback_present:
        return load_tspred(raw_dir)
    raise FileNotFoundError(
        f"No NN5 data in {raw_dir}. Run 'python -m atmcast.loader download' "
        "(or put the official zip there)."
    )


def compare_datasets(first: pd.DataFrame, second: pd.DataFrame, atol: float = 1e-9) -> dict[str, object]:
    """Compare two long tables cell by cell (same series, dates, missing positions and values)."""
    wide_a = first.pivot(index="date", columns="series_id", values="value").sort_index()
    wide_b = second.pivot(index="date", columns="series_id", values="value").sort_index()
    result: dict[str, object] = {
        "same_shape": wide_a.shape == wide_b.shape,
        "shape_first": tuple(wide_a.shape),
        "shape_second": tuple(wide_b.shape),
    }
    if not (result["same_shape"] and wide_a.columns.equals(wide_b.columns) and wide_a.index.equals(wide_b.index)):
        result["identical"] = False
        return result
    a, b = wide_a.to_numpy(), wide_b.to_numpy()
    same_missing = bool((np.isnan(a) == np.isnan(b)).all())
    both = ~np.isnan(a) & ~np.isnan(b)
    max_diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
    result.update(
        same_missing_positions=same_missing,
        n_cells=int(a.size),
        max_abs_difference=max_diff,
        identical=bool(same_missing and max_diff <= atol),
    )
    return result


# --------------------------------------------------------------------------- #
# Facts computed from the data
# --------------------------------------------------------------------------- #
def summarize(data: pd.DataFrame) -> dict[str, object]:
    """Compute basic facts about the long table. Nothing is assumed: every number comes from ``data``."""
    by_series = data.groupby("series_id", sort=False)
    days = by_series.size()
    first_day = by_series["date"].min()
    last_day = by_series["date"].max()
    is_missing = data["value"].isna()
    missing_per_series = is_missing.groupby(data["series_id"], sort=False).sum()
    observed = data["value"].dropna()

    return {
        "n_series": int(days.size),
        "n_rows": int(len(data)),
        "days_per_series_min": int(days.min()),
        "days_per_series_max": int(days.max()),
        "all_series_share_dates": bool(first_day.nunique() == 1 and last_day.nunique() == 1),
        "date_min": first_day.min().date().isoformat(),
        "date_max": last_day.max().date().isoformat(),
        "n_missing": int(is_missing.sum()),
        "pct_missing": float(100 * is_missing.mean()),
        "n_series_with_missing": int((missing_per_series > 0).sum()),
        "max_missing_in_one_series": int(missing_per_series.max()),
        "n_zero": int((observed == 0).sum()),
        "n_negative": int((observed < 0).sum()),
        "value_min": float(observed.min()),
        "value_median": float(observed.median()),
        "value_max": float(observed.max()),
    }


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _cmd_download(dest_dir: Path, source: str) -> int:
    if source in ("auto", "zenodo"):
        try:
            path = download_file(NN5_URL, dest_dir / NN5_ZIP_NAME, NN5_MD5)
            print(f"OK: {path} is in place and its md5 matches the Zenodo record.")
            return 0
        except ValueError as error:  # checksum mismatch: never fall back silently
            print(f"Download rejected: {error}", file=sys.stderr)
            return 2
        except (OSError, http.client.HTTPException) as error:  # no network, blocked host, timeout
            print(f"Zenodo download failed: {error}", file=sys.stderr)
            if source == "zenodo":
                return 1
            print("Falling back to the TSPred copy of the same competition data (GitHub).", file=sys.stderr)
    try:
        paths = fetch_tspred(dest_dir)
    except ValueError as error:
        print(f"Download rejected: {error}", file=sys.stderr)
        return 2
    except (OSError, http.client.HTTPException) as error:
        print(f"TSPred download failed: {error}", file=sys.stderr)
        return 1
    print("OK (fallback source): " + ", ".join(str(p) for p in paths) + " (SHA-256 verified, pinned commit).")
    print("Note: these are not the Zenodo files. Run 'compare-sources' where Zenodo is reachable to confirm they match.")
    return 0


def _print_summary(source: str, integrity: str, dataset: TsfDataset) -> None:
    facts = summarize(dataset.data)
    tags = ", ".join(f"{key}={value}" for key, value in sorted(dataset.metadata.items()))
    print(f"Source:                  {source}")
    print(f"Integrity check:         {integrity}")
    print(f"Header tags:             {tags}")
    print(f"Series:                  {facts['n_series']}")
    print(f"Days per series:         min={facts['days_per_series_min']} max={facts['days_per_series_max']}")
    print(f"All series same dates:   {'yes' if facts['all_series_share_dates'] else 'no'}")
    print(f"Date range:              {facts['date_min']} to {facts['date_max']}")
    print(f"Rows (long table):       {facts['n_rows']}")
    print(f"Missing values:          {facts['n_missing']} ({facts['pct_missing']:.2f}%)")
    print(
        f"Series with >=1 missing: {facts['n_series_with_missing']} "
        f"(max missing in one series: {facts['max_missing_in_one_series']})"
    )
    print(f"Zero values:             {facts['n_zero']}")
    print(f"Negative values:         {facts['n_negative']}")
    print(
        f"Observed value range:    min={facts['value_min']:.2f} "
        f"median={facts['value_median']:.2f} max={facts['value_max']:.2f}"
    )


def _cmd_summary(path: Path | None) -> int:
    try:
        if path is None:
            dataset = load_nn5(DEFAULT_RAW_DIR)
            if dataset.metadata["source"] == "zenodo-monash":
                _print_summary(f"{DEFAULT_RAW_DIR / NN5_ZIP_NAME} (official, Zenodo)", "md5 OK (matches the Zenodo record)", dataset)
            else:
                _print_summary("TSPred files (fallback, same competition data)", "SHA-256 OK (pinned commit)", dataset)
        else:
            dataset = parse_tsf(read_tsf_text(path))
            _print_summary(str(path), "skipped (custom file)", dataset)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


def _cmd_compare_sources(raw_dir: Path) -> int:
    try:
        official, fallback = load_official(raw_dir), load_tspred(raw_dir)
    except FileNotFoundError as error:
        print(f"{error}\nBoth sources are needed: download the official zip (Zenodo) and the TSPred files.", file=sys.stderr)
        return 1
    result = compare_datasets(official.data, fallback.data)
    for key, value in result.items():
        print(f"{key}: {value}")
    print("RESULT: the two sources are identical." if result["identical"] else "RESULT: the sources DIFFER.")
    return 0 if result["identical"] else 3


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m atmcast.loader",
        description="Download and inspect the NN5 daily ATM dataset.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download the data and verify its checksums")
    download.add_argument("--dest", type=Path, default=DEFAULT_RAW_DIR, help="target folder (default: data/raw)")
    download.add_argument(
        "--source",
        choices=["auto", "zenodo", "tspred"],
        default="auto",
        help="auto = official Zenodo file, falling back to the TSPred copy if Zenodo is unreachable",
    )

    summary = commands.add_parser("summary", help="load the data and print facts computed from it")
    summary.add_argument("--path", type=Path, default=None, help="optional custom zip or .tsf file")

    compare = commands.add_parser("compare-sources", help="compare the official file with the TSPred copy")
    compare.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)

    args = parser.parse_args(argv)
    if args.command == "download":
        return _cmd_download(args.dest, args.source)
    if args.command == "summary":
        return _cmd_summary(args.path)
    return _cmd_compare_sources(args.raw_dir)


if __name__ == "__main__":
    raise SystemExit(main())
