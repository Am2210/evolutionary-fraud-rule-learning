# Obtain BAF Variant IV

This project uses **Variant IV** of the Bank Account Fraud (BAF) Dataset Suite. The benchmark contains 1,000,000 synthetic bank-account-opening applications across months 0–7, of which 11,030 are labeled fraud. The suite simulates several fairness and temporal-bias settings. Variant IV changes prevalence imbalance across groups over time. [Benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/d9696563856bd350e4e7ac5e5812f23c-Paper-Datasets_and_Benchmarks.pdf)

1. Use the authors' [official BAF repository](https://github.com/feedzai/bank-account-fraud) to reach the publisher's [Kaggle dataset release](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). Review the publisher's datasheet and the release terms.
2. Download the release through Kaggle and extract the original CSV named `Variant IV.csv` to this directory. Keep the header, row order, and file bytes unchanged. The repository does not download or package the benchmark or provide a link to a personal copy.
3. Verify the file with the commands below. The pipeline also checks the hash, 32-column ordered schema, numeric types, binary `fraud_bool` target, month coverage and row count before fitting.

   ```powershell
   Get-FileHash -Algorithm SHA256 "data/Variant IV.csv"
   ```

   ```bash
   sha256sum "data/Variant IV.csv"    # Linux
   shasum -a 256 "data/Variant IV.csv"  # macOS
   ```

The recorded CSV SHA-256 is:

```text
c6cddebbad34fa262a278deeb7985e7b669a64308d26e480d8eb85bfd08dac75
```

The comparison uses the physical source row index as a deterministic tie-break. If the hash differs, compare the archive version, file type, line endings, and row order before treating a new evaluation as a reproduction. See [Reproducibility](../docs/REPRODUCIBILITY.md) for commands and read-only aggregate outputs.

## Dataset terms

The authors' datasheet identifies the dataset suite as **CC BY-NC-ND 4.0** in distribution question Q44 and the author statement. The authors' public GitHub repository includes its own license for repository materials. Review the publisher terms applicable to the downloaded release separately. This project carries no BAF raw or derived row-level data and grants no license to the dataset or to this project's code. [BAF datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

CI and the smoke configuration use only an independent synthetic fixture included under [tests](../tests). The fixture contains no BAF records or sponsor data.
