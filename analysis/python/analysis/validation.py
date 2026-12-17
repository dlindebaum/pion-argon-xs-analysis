"""
Created on: 13/11/2026 16:51

Author: Shyam Bhuller

Description: Tools for testing code.
"""
import hashlib
import os

from _hashlib import HASH
from enum import Enum

import dill

from rich.console import Console
from rich.table import Table
from rich.text import Text

from python.analysis import io

REFERENCE_HASH_FILE = os.environ["PYTHONPATH"] + "/data/hash_dict.json"


class ComparisonResult(Enum):
    """ Result codes for the hash file validation.
    """
    Fail = 0
    Pass = 1
    Missing = 2
    New = 3


def create_hash_from_data(data : object) -> str:
    """ Create a hash from a python object by first serializing it to byte data.

    Args:
        data (object): python object.

    Returns:
        str: hexidecimal hash.
    """
    byte_data = dill.dumps(data)
    return hashlib.sha256(byte_data, usedforsecurity=False).hexdigest()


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
    # keys = workarea_hashfile.keys() if top_level else workarea_hashfile.keys() | reference_hashfile.keys()
    keys = workarea_hashfile.keys() | reference_hashfile.keys()
    for k in keys:
        if k not in workarea_hashfile:
            if isinstance(reference_hashfile[k], dict):
                out[k] = compare_hashes({}, reference_hashfile[k], top_level=False)
            else:
                out[k] = ComparisonResult.Missing
            continue
        if k not in reference_hashfile:
            out[k] = ComparisonResult.New
            continue

        workarea_value = workarea_hashfile[k]
        reference_value = reference_hashfile[k]
        if isinstance(workarea_value, dict) and isinstance(reference_value, dict):
            out[k] = compare_hashes(workarea_value, reference_value, top_level=False)
        else:
            out[k] = ComparisonResult(workarea_value == reference_value)
    return out


def _flatten_comparison(comparison : dict, parent : str = "") -> list[tuple[str, bool | None]]:
    """ Flattens hash comparison result for tabulation.

    Args:
        comparison (dict): Result of hash file comparison.
        parent (str, optional): Parent string for the table entry. Defaults to "".

    Returns:
        list[tuple[str, bool | None]]: Flat list of the comparison results.
    """
    rows = []
    for key, value in comparison.items():
        path = f"{parent}.{key}" if parent else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_comparison(value, path))
        else:
            rows.append((path, value))
    return rows


def update_hash_file(hashes : dict, analysis_path : str) -> str:
    """ Update a workarea hash file.

    Args:
        hashes (dict): Hashes to add/update.
        analysis_path (str): Path to workarea.

    Returns:
        str: Analysis hash file path.
    """
    file = f"{analysis_path}/.hash_dict.json"
    if os.path.exists(file):
        updated_hashes = merge_hash_dict([io.read_json(file), hashes])
    else:
        updated_hashes = hashes
    io.write_json(updated_hashes, file)

    return file


def merge_hash_dict(dicts : list[dict]) -> dict:
    """ Merge hash dictionaries accounting for recursive dictionary appending.

    Args:
        dicts (list[dict]): Hash disctionaries.

    Returns:
        dict: Merged hash dictionary.
    """
    merged_dict = {}
    for d in dicts:
        if d is None: continue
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
    """ Main function to compare two hashfiles, one being worked on and the other as reference.
        Then prints the comparison result in a table.

    Args:
        workarea_hashfile (str): Path to the workarea hashfile.
        reference_hashfile (str, optional): Path to the reference hash file. Defaults to REFERENCE_HASH_FILE.
        strict (bool, optional): Enable strict checking (assertion errors upon failure or missing hashfiles). Defaults to False.

    Returns:
        dict: Comparison result dictionary.
    """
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
        if status is ComparisonResult.Pass:
            passed += 1
            table.add_row(key, Text("PASS", style="bold green"))
        elif status is ComparisonResult.Fail:
            table.add_row(key, Text("FAIL", style="bold red"))
        elif status is ComparisonResult.Missing:
            table.add_row(key, Text("MISSING", style="bold yellow"))
        elif status is ComparisonResult.New:
            table.add_row(key, Text("NEW", style="bold blue"))
        else:
            table.add_row(key, Text("UNKNOWN", style="bold red"))

    console.print(table)
    failures = sum(status is ComparisonResult.Fail for _, status in rows)
    missing = sum(status is ComparisonResult.Missing for _, status in rows)
    new = sum(status is ComparisonResult.New for _, status in rows)

    console.print(
        f"[bold]Summary:[/bold] {passed} passed, "
        f"{failures} failed, {missing} missing, {new} new"
    )
    if strict is False:
        assert (failures + missing) == 0, "Data validation resulted in one or more failures/misisng entries."
    if new > 0:
        print(f"{new} files are not included in the reference has file.")
    return comparison
