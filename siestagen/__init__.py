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
kmesh
    `kgrid_from_spacing`, the Monkhorst-Pack mesh from a k-point spacing.
fdf
    `render`, the fdf text of one SCF run.
"""
