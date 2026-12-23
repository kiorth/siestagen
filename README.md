# siestagen

Generates SIESTA inputs deterministically from a CIF and a pinned parameter file.

```bash
pip install -e .[test]
pytest
```

Parameter files live in `params/`. A parameter file is identified by
`siestagen.params.load(path).hash`, a sha256 of its parsed content.

The k-mesh follows from `k_spacing_inv_ang`, the spacing λ in 1/Angstrom:
n_i = ceil(|b_i| / λ), with a_i · b_j = 2π δ_ij. Axes that the point group
mixes take the largest n_i among them. An axis with more than 8 Angstrom
between neighbouring atomic planes takes one k-point.
