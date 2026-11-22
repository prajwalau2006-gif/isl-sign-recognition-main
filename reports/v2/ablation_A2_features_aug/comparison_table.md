| Model | Params | Test Acc % (mean ± std over seeds) | Top-5 % | Macro P | Macro R | Macro F1 | Weighted F1 | Val F1 | CPU ms / seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM_Attention | 988,678 | 93.46 ± 0.35 | 98.08 | 0.9444 | 0.9380 | 0.9327 ± 0.0006 | 0.9326 | 0.9205 | 14.89 |
| CNN_BiLSTM_Attention | 1,799,942 | 92.69 ± 0.64 | 98.00 | 0.9345 | 0.9281 | 0.9219 ± 0.0113 | 0.9239 | 0.9137 | 19.76 |
| **Ensemble** (BiLSTM_Attention_s2026 + CNN_BiLSTM_Attention_s2026) | – | **94.49** | 98.53 | 0.9557 | 0.9493 | **0.9473** | 0.9425 | 0.9319 | – |
| Seed ensemble of BiLSTM_Attention (3 seeds) | – | 94.85 | 98.65 | 0.9590 | 0.9541 | 0.9506 | 0.9470 | 0.9371 | – |
