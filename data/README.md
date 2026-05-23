# data

Datasets are pulled at runtime. Run:

```
ragbench data pull --dataset fiqa
ragbench data pull --dataset msmarco
```

Outputs land in `data/<name>/`. They're gitignored — don't check them in.

License terms come from the underlying datasets (FiQA: CC BY 4.0; MS MARCO: Microsoft Research
license — check before redistributing).
