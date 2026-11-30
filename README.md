# Gen_AI_Anonymization

## Running the experiments

The project downloads the CICIoT2023 dataset through KaggleHub. Install and run
the training dependencies with `uv`, then run the commands below from the
repository root.

### Original features and DP-TAL

This command runs five-fold cross-validation and validation/test evaluation for
the original features and DP-TAL, across all classifiers and the 2-, 8-, and
34-class scenarios. `--mia` also runs membership inference attacks on the
final trained models, including the frozen DP-TAL encoder.

```powershell
uv run --extra training python main.py --comparar --cenarios 2 8 34 --mia
```

### DP-Gauss and PPM-anon

Run this command to evaluate both anonymization methods across all classifiers
and scenarios, with membership inference enabled:

```powershell
uv run --extra training python -m gen_ai_anonymization.training.anon_pipeline --cenarios 2 8 34 --mia
```

Together, these commands run all four representations: original, DP-TAL,
DP-Gauss, and PPM-anon. They are separate commands; run them one at a time.

### Options and results

- Omit `--mia` to skip membership inference.
- Add `--modelos LR` to run only logistic regression instead of all classifiers.
- Add `--mia-max-por-classe N` to change the maximum number of records sampled
  per class, membership group, and attack partition (default: `500`).
- Specify a subset of scenarios, for example `--cenarios 2`.

Classification results are written under `results\ciciot2023\comparacao`.
Membership inference results are written to
`results\ciciot2023\mia\resumo.csv`. Rerunning the same representation,
scenario, target, and membership domain replaces that result row.

The full run may take a long time, especially for the 34-class scenario and
all classifiers. Membership inference results are empirical attack outcomes;
they are not, by themselves, a privacy guarantee.

