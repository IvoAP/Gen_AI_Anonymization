# Gen_AI_Anonymization

## Running the experiments

The project downloads the CICIoT2023 dataset through KaggleHub. Install and run
the training dependencies with `uv`, then run the commands below from the
repository root.

The loader downloads only parts 0 through 5 of
`madhavmalhotra/unb-cic-iot-dataset`. It combines their rows and uses a
reproducible, source-label-stratified split (seed 42) of approximately 70%
training, 15% validation and 15% test. The same split is used for the 2-, 8-
and 34-class scenarios. Run `uv run python main.py` to inspect the partition
sizes and class counts. The smallest classes have few samples, so their
validation and test metrics should be interpreted with caution.
Keep results from the previous dataset source separately: reruns replace only
the rows matching the selected methods, scenarios, models and partitions.

### Run all experiments

This command runs five-fold cross-validation and validation/test evaluation for
original features, DP-TAL, DP-Gauss and PPM-anon, across all classifiers and
the 2-, 8-, and 34-class scenarios. It also runs membership inference attacks
on the final trained models, including the frozen DP-TAL encoder.

```powershell
uv run --extra training python main.py --todos
```

### Options and results

- Add `--sem-mia` to skip membership inference.
- Add `--modelos LR` to run only logistic regression instead of all classifiers.
- Add `--mia-max-por-classe N` to change the maximum number of records sampled
  per class, membership group, and attack partition (default: `500`).
- Specify a subset of scenarios, for example `--cenarios 2`.
- Select methods with `--metodos original dp_tal dp_gauss ppm_anon`; for
  example, `--metodos dp_gauss` runs only DP-Gauss.

Each method has its own directory under `results\ciciot2023\experimentos`:
`original`, `dp_tal`, `dp_gauss` or `ppm_anon`. Each contains classification
CSVs (`resumo.csv` and `por_classe.csv`) and, when enabled, the membership
inference CSV (`mia\resumo.csv`). MIA runs immediately after each final model
is trained, while the model is still in memory; trained models are not saved.
For DP-TAL, membership of real and synthetic records is evaluated separately.

Rerunning the same method, scenario, model and partition replaces its previous
result rows, even if parameters have changed. Existing results outside the
`experimentos` directory are not modified by this command.

The existing `--comparar` command remains available for original features and
DP-TAL, as does the separate `anon_pipeline` command for DP-Gauss and PPM-anon.
They retain their previous output locations and require `--mia` to enable MIA.

The full run may take a long time, especially for the 34-class scenario and
all classifiers. Membership inference results are empirical attack outcomes;
they are not, by themselves, a privacy guarantee.

