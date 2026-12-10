# siestagen

Generates SIESTA inputs deterministically from a CIF and a pinned parameter file.

```bash
pip install -e .[test]
pytest
```

Parameter files live in `params/`. A parameter file is identified by
`siestagen.params.load(path).hash`, a sha256 of its parsed content.
