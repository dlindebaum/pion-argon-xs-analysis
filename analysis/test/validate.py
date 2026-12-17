#!/usr/bin/env python3
"""
Created on: 23/11/2026 17:15

Author: Shyam Bhuller

Description: Validate a work areas hash file to a reference hash file.
"""

import argparse

from rich import print

from python.analysis import validation


def main(args : argparse.Namespace):
    validation.validate(**vars(args))
    return

if __name__ == "__main__":

    parser = argparse.ArgumentParser("Validate a work areas hash file to a reference hash file.")
    parser.add_argument(dest = "workarea_hashfile", type = str, help="Path to workarea hash file.")
    parser.add_argument("-r", "--reference-hsah", dest = "reference_hashfile", type = str, default = validation.REFERENCE_HASH_FILE, help = "Path to reference hash file")

    args = parser.parse_args()
    print(args)
    main(args)