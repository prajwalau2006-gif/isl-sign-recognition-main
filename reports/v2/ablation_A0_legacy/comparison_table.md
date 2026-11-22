| Model | Params | Test Acc % (mean ± std over seeds) | Top-5 % | Macro P | Macro R | Macro F1 | Weighted F1 | Val F1 | CPU ms / seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM_Attention | 987,910 | 74.10 ± 1.80 | 90.44 | 0.7369 | 0.7268 | 0.7047 ± 0.0278 | 0.7261 | 0.7057 | 12.72 |
| CNN_BiLSTM_Attention | 1,795,334 | 83.05 ± 0.32 | 94.32 | 0.8398 | 0.8216 | 0.8082 ± 0.0018 | 0.8240 | 0.8142 | 16.45 |
| **Ensemble** (CNN_BiLSTM_Attention_s123) | – | **83.21** | 94.49 | 0.8500 | 0.8225 | **0.8087** | 0.8261 | 0.8206 | – |
| Seed ensemble of CNN_BiLSTM_Attention (3 seeds) | – | 85.66 | 95.83 | 0.8647 | 0.8530 | 0.8406 | 0.8496 | 0.8467 | – |
