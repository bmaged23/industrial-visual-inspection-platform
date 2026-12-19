# kaggle

All training and the full-dataset evaluations ran as Kaggle kernels (T4 GPU for training, 4-core
CPU sessions for evaluation). Each kernel embeds the exact commit it runs, so every result in
`reports/` names the code that produced it.

| File | What it does |
|---|---|
| `build_kernels.py` | Builds one kernel folder per stage: the committed `src/`, `scripts/`, `configs/` as a tarball, plus `kernel-metadata.json` with its GPU flag and the kernels whose outputs it reads |
| `runner.py` | Runs a stage inside the kernel (data QA, training per model, evaluation jobs, threshold sweep, deployment build and test), with time budgets so a session saves its work before Kaggle's 12-hour limit |
| `pixel_qa.py` | Decodes every image and mask of the archive (data QA) |

```bash
python kaggle/build_kernels.py --user <kaggle-user> --only vi-deploy-test
kaggle kernels push -p build/kaggle/vi-deploy-test
```

Kernel outputs chain: `vi-data` (archive, manifest) feeds training kernels, whose runs feed the
evaluation kernels, which feed `vi-deploy` (ONNX export) and `vi-deploy-test`.
