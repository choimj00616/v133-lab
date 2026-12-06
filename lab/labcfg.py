"""Single place for lab paths and constants (SPEC section 0.5 and 2).

Path resolution
---------------
* ``data_dir()`` resolves the data root at *call time*: the ``LAB_DATA_DIR`` environment variable if set and
  non-empty, otherwise ``<repo>/lab_data``. Tests override it per test via the environment variable.
* ``ledger_path()`` and ``data_grade_file()`` are derived from ``data_dir()`` at call time.
* For SPEC compatibility the module attributes ``DATA_DIR`` and ``DATA_GRADE_FILE`` exist, but they are computed
  on every access (PEP 562 module ``__getattr__``), so they always reflect the current environment.

Nothing here touches the disk except ``write_data_grade``.
"""
from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

#: Repository root (the directory that contains ``lab/``).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: Name of the environment variable that overrides the data directory.
ENV_DATA_DIR: str = "LAB_DATA_DIR"

#: Window definitions (frozen by the ledger, SPEC section 6).
WINDOWS_PATH: Path = REPO_ROOT / "lab" / "windows.json"

#: Return assigned on the first day after the last bar of a security that was delisted for a non-'acquired'
#: reason (per cent as a fraction: -0.30 == -30 %). An assumption (usual correction for missing performance
#: delisting returns), configurable here only.
DELIST_RET_PERF: float = -0.30

#: Allowed values of the data grade recorded with a snapshot.
DATA_GRADES: tuple[str, ...] = ("survivors_only", "pit")

#: Grade assumed when no DATA_GRADE file exists.
DEFAULT_DATA_GRADE: str = "survivors_only"


class ConfigError(ValueError):
    """Raised for an invalid configuration value (for example an unknown data grade)."""


def data_dir() -> Path:
    """Return the data root directory (absolute path, not created here).

    ``LAB_DATA_DIR`` (if set and non-empty) wins, otherwise ``<repo>/lab_data``. Evaluated on every call.
    """
    env = os.environ.get(ENV_DATA_DIR, "").strip()
    if env:
        return Path(os.path.abspath(os.path.expanduser(env)))
    return REPO_ROOT / "lab_data"


def ledger_path() -> Path:
    """Return the path of the trial/read ledger SQLite file (``<data dir>/lab_ledger.sqlite``)."""
    return data_dir() / "lab_ledger.sqlite"


def data_grade_file() -> Path:
    """Return the path of the DATA_GRADE text file (``<data dir>/DATA_GRADE``)."""
    return data_dir() / "DATA_GRADE"


def __getattr__(name: str):  # PEP 562: dynamic module attributes
    if name == "DATA_DIR":
        return data_dir()
    if name == "DATA_GRADE_FILE":
        return data_grade_file()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _check_grade(grade: object) -> str:
    if not isinstance(grade, str) or grade not in DATA_GRADES:
        raise ConfigError(f"data grade must be one of {DATA_GRADES}, got {grade!r}")
    return grade


def read_data_grade() -> str:
    """Return the data grade of the current data directory: ``'survivors_only'`` or ``'pit'``.

    Defaults to ``'survivors_only'`` when the DATA_GRADE file is absent. A file with unknown content raises
    ``ConfigError`` (no silent fallback).
    """
    path = data_grade_file()
    if not path.exists():
        return DEFAULT_DATA_GRADE
    text = path.read_text(encoding="utf-8").strip()
    return _check_grade(text)


def write_data_grade(grade: str) -> Path:
    """Validate and atomically write the data grade file; return its path.

    Raises ``ConfigError`` for any value other than ``'survivors_only'`` or ``'pit'`` (nothing is written).
    """
    _check_grade(grade)
    path = data_grade_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(grade + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log.info("data grade set to %s (%s)", grade, path)
    return path


# ----------------------------------------------------------------------------------------------------------------
# crypto lane (added 2026-11-28; nothing above this line changed)
# ----------------------------------------------------------------------------------------------------------------
#: Environment variable that overrides the crypto data root.
ENV_CRYPTO_DATA_DIR: str = "LAB_CRYPTO_DATA_DIR"

#: Market name used for the crypto lane in ``windows.json`` and the ledger. One market for 4h and 1d: both are built
#: from the same 1h data, so two markets would double the read budget on one dataset.
CRYPTO_MARKET: str = "crypto"

#: Bar intervals the crypto store and panel support (hours per bar).
CRYPTO_INTERVAL_HOURS: dict[str, int] = {"1h": 1, "4h": 4, "1d": 24}

#: Bybit linear taker fee, bps of traded notional per side (0.055 %). Source: /opt/v133_evo src/config.py
#: ``FEE_BPS_SIDE`` (the old system's arena constant).
CRYPTO_TAKER_FEE_BPS: float = 5.5
#: Extra impact beyond crossing the spread, bps per side. Source: /opt/v133_evo src/config.py ``SLIP_BPS_FIXED``.
CRYPTO_SLIPPAGE_BPS: float = 1.0
#: Floor on taker fee + slippage per side. The old system's ``PERP_COST_BPS_SIDE`` (mhconfig.py) is 6.5 and carries an
#: assert that it is never weakened; the lab keeps that rule: a cost model below this floor raises.
CRYPTO_MIN_COST_BPS_SIDE: float = 6.5
#: Cost multiplier of the standard stress run (design 5.5: "still positive at 2x cost").
CRYPTO_STRESS_MULT: float = 2.0
#: Return booked on the first row after the last bar of a sid whose identity says ``delisted``: 0.0 = the contract
#: settles at the last stored close (Bybit settles delisted perps at a delivery price). An assumption, configurable
#: here only. It exists so that a backtest holder is cashed out instead of being frozen forever.
CRYPTO_DELIST_RET: float = 0.0
#: Writer sanity bound on one funding settlement (fraction; 0.05 = 5 % per settlement). Bybit caps are far lower;
#: a larger value is a unit error (bps or percent stored as a fraction) and is refused.
CRYPTO_FUNDING_ABS_MAX: float = 0.05
#: Contract types kept by the importer (instruments ``symbol_type``): '' = plain crypto, 'innovation' = Bybit's
#: innovation zone (also crypto). Excluded: stock, ETF, commodity, forex perps.
CRYPTO_SYMBOL_TYPES: tuple[str, ...] = ("", "innovation")


def crypto_data_dir() -> Path:
    """Crypto store root: ``LAB_CRYPTO_DATA_DIR`` if set and non-empty, otherwise ``<repo>/lab_data_crypto``.

    Kept outside ``data_dir()`` on purpose: ``store.write_manifest`` hashes every parquet under ``data_dir()``, so crypto
    files there would change the US snapshot id. Evaluated on every call.
    """
    env = os.environ.get(ENV_CRYPTO_DATA_DIR, "").strip()
    if env:
        return Path(os.path.abspath(os.path.expanduser(env)))
    return REPO_ROOT / "lab_data_crypto"


def crypto_data_grade_file() -> Path:
    """DATA_GRADE file of the crypto store (``<crypto data dir>/DATA_GRADE``)."""
    return crypto_data_dir() / "DATA_GRADE"


def read_crypto_data_grade() -> str:
    """Data grade of the crypto store; ``'survivors_only'`` when the file is absent, ``ConfigError`` when invalid.

    The ledger reads the *US* grade by default (``read_data_grade``); a crypto runner must pass this value as
    ``Ledger(data_grade=read_crypto_data_grade())``.
    """
    path = crypto_data_grade_file()
    if not path.exists():
        return DEFAULT_DATA_GRADE
    return _check_grade(path.read_text(encoding="utf-8").strip())
#: Longest normal spacing between two funding settlements of one perp (Bybit: 1, 2, 4 or 8 hours). The panel treats
#: bars that close more than this after the last settlement (or before the first one minus this) as "funding unknown"
#: and drops them; a longer interior spacing is counted as a funding gap (``panel_meta``).
CRYPTO_FUNDING_MAX_GAP_HOURS: int = 8
