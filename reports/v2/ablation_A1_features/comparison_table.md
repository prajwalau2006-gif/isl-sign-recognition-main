| Model | Params | Test Acc % (mean ± std over seeds) | Top-5 % | Macro P | Macro R | Macro F1 | Weighted F1 | Val F1 | CPU ms / seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM_Attention | 988,678 | 94.00 ± 0.17 | 98.41 | 0.9487 | 0.9437 | 0.9383 ± 0.0023 | 0.9378 | 0.9304 | 14.53 |
| CNN_BiLSTM_Attention | 1,799,942 | 92.20 ± 0.06 | 98.04 | 0.9258 | 0.9213 | 0.9137 ± 0.0023 | 0.9185 | 0.9168 | 18.73 |
| **Ensemble** (BiLSTM_Attention_s42) | – | **94.24** | 98.16 | 0.9520 | 0.9471 | **0.9414** | 0.9401 | 0.9379 | – |
| Seed ensemble of BiLSTM_Attention (3 seeds) | – | 94.98 | 98.65 | 0.9572 | 0.9531 | 0.9492 | 0.9481 | 0.9394 | – |
