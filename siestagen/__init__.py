"""
SIESTAGEN | siestagen
=====================

Deterministic SIESTA input generator: a CIF and a pinned parameter file give
the same input files for the same commit.

Modules
-------
params
    `Params`, a TOML parameter file loaded, validated and hashed.
structure
    `Structure`, a CIF as cell, species sorted by Z and atoms.
fdf
    `render`, the fdf text of one SCF run.
"""
