"""
Created on: 13/11/2026 16:51

Author: Shyam Bhuller

Description: Tools for testing code.
"""
import hashlib
import os

from _hashlib import HASH

import dill

from rich.console import Console
from rich.table import Table
from rich.text import Text

from python.analysis import io

REFERENCE_HASH_FILE = os.environ["PYTHONPATH"] + "/data/hash_dict.json"

def create_hash_from_data(data : object) -> str:
    byte_data = dill.dumps(data)
    return hashlib.sha256(byte_data).hexdigest()


def create_hash_from_file(file : str) -> str:
    """ Opens any file in binary format and convert to a SHA256 hex string.

    Args:
        file (str): File path.

    Returns:
        str: SHA256 hex string.
    """
    with open (file, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def compare_hashes(workarea_hashfile : dict, reference_hashfile : dict, top_level : bool = True) -> dict:
    """ Compare two hash dictionaries to see if hashes are equal.
        Note the reference hashfile must be complete and contain all hashes to compare to the workarea hashfile.

    Args:
        workarea_hashfile (dict): first hash dictionary.
        reference_hashfile (dict): second hash dictionary.

    Returns:
        dict: Result of comparing hash dictionaries. 
    """
    out = {}
    keys = workarea_hashfile.keys() if top_level else workarea_hashfile.keys() | reference_hashfile.keys()
    for k in keys:
        if k not in workarea_hashfile:
            if isinstance(reference_hashfile[k], dict):
                out[k] = compare_hashes({}, reference_hashfile[k], top_level=False)
            else:
                out[k] = None
            continue
        if k not in reference_hashfile:
            continue

        workarea_value = workarea_hashfile[k]
        reference_value = reference_hashfile[k]
        if isinstance(workarea_value, dict) and isinstance(reference_value, dict):
            out[k] = compare_hashes(workarea_value, reference_value, top_level=False)
        else:
            out[k] = workarea_value == reference_value
    return out


def _flatten_comparison(comparison : dict, parent : str = "") -> list[tuple[str, bool | None]]:
    rows = []
    for key, value in comparison.items():
        path = f"{parent}.{key}" if parent else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_comparison(value, path))
        else:
            rows.append((path, value))
    return rows


def update_hash_file(hashes : dict, analysis_path : str) -> str:
    file = f"{analysis_path}/.hash_dict.json"
    if os.path.exists(file):
        updated_hashes = merge_hash_dict([io.read_json(file), hashes])
    else:
        updated_hashes = hashes
    io.write_json(updated_hashes, file)

    return file


def merge_hash_dict(dicts : list[dict]) -> dict:
    merged_dict = {}
    for d in dicts:
        for k, v in d.items():
            if k not in merged_dict:
                merged_dict[k] = v
            else:
                if type(v) is dict:
                    merged_dict[k] = merge_hash_dict([merged_dict[k], v])
                else:
                    merged_dict[k] = v
    return merged_dict


def validate(workarea_hashfile : str, reference_hashfile : str = REFERENCE_HASH_FILE, strict : bool = False) -> dict:
    comparison = compare_hashes(
        io.read_json(workarea_hashfile),
        io.read_json(reference_hashfile),
    )
    rows = _flatten_comparison(comparison)

    console = Console()

    table = Table(
        title="Hash file validation",
        title_style="bold",
        show_lines=False,
    )
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Status", justify="center")

    passed = 0
    for key, status in rows:
        if status is True:
            passed += 1
            table.add_row(key, Text("PASS", style="bold green"))
        elif status is False:
            table.add_row(key, Text("FAIL", style="bold red"))
        else:
            table.add_row(key, Text("MISSING", style="bold yellow"))

    console.print(table)
    failures = sum(status is False for _, status in rows)
    missing = sum(status is None for _, status in rows)
    console.print(
        f"[bold]Summary:[/bold] {passed} passed, "
        f"{failures} failed, {missing} missing"
    )
    if strict is False:
        assert (failures + missing) == 0, "Data validation resulted in one or more failures/misisng entries."
    return comparison
