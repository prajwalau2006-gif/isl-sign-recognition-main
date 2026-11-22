# Phase 1 results — corrected (v2) pipeline

All numbers are on the **locked 816-video test split**, which was only read after models, seeds and ensemble members were chosen on validation data. v2 values are mean ± std over 3 seeds (42, 123, 2026).

## 1. Model comparison (v2, 9 architectures)

| Model | Params | Test Acc % (mean ± std over seeds) | Top-5 % | Macro P | Macro R | Macro F1 | Weighted F1 | Val F1 | CPU ms / seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 299,014 | 93.59 ± 0.15 | 98.20 | 0.9493 | 0.9380 | 0.9350 ± 0.0011 | 0.9338 | 0.9409 | 3.55 |
| CNN | 1,700,870 | 94.65 ± 0.71 | 98.45 | 0.9603 | 0.9520 | 0.9492 ± 0.0081 | 0.9454 | 0.9444 | 10.25 |
| LSTM | 1,285,382 | 93.75 ± 0.46 | 97.92 | 0.9447 | 0.9409 | 0.9356 ± 0.0054 | 0.9343 | 0.9347 | 11.12 |
| BiLSTM | 1,023,238 | 93.75 ± 1.11 | 98.16 | 0.9509 | 0.9452 | 0.9410 ± 0.0115 | 0.9361 | 0.9387 | 14.18 |
| LSTM_Attention | 1,250,822 | 92.89 ± 0.46 | 97.96 | 0.9440 | 0.9374 | 0.9312 ± 0.0063 | 0.9271 | 0.9352 | 12.39 |
| BiLSTM_Attention | 988,678 | 93.71 ± 0.65 | 98.04 | 0.9495 | 0.9418 | 0.9375 ± 0.0067 | 0.9352 | 0.9371 | 15.24 |
| CNN_LSTM | 2,096,646 | 93.22 ± 0.67 | 98.04 | 0.9451 | 0.9360 | 0.9308 ± 0.0061 | 0.9298 | 0.9358 | 15.00 |
| CNN_BiLSTM | 1,834,502 | 93.83 ± 0.31 | 98.24 | 0.9535 | 0.9463 | 0.9426 ± 0.0021 | 0.9368 | 0.9355 | 17.51 |
| CNN_BiLSTM_Attention | 1,799,942 | 93.18 ± 0.32 | 98.04 | 0.9365 | 0.9351 | 0.9278 ± 0.0071 | 0.9282 | 0.9379 | 19.63 |
| **Ensemble** (MLP_s123 + CNN_LSTM_s2026) | – | **95.34** | 98.41 | 0.9680 | 0.9576 | **0.9563** | 0.9524 | 0.9519 | – |
| Seed ensemble of CNN (3 seeds) | – | 95.47 | 98.53 | 0.9682 | 0.9607 | 0.9592 | 0.9543 | 0.9436 | – |


Ensemble members were picked by greedy forward selection on **validation** macro-F1 (equal weights): MLP_s123, CNN_LSTM_s2026.

## 2. Before vs after (matched architectures)

| Architecture (legacy name → v2 name) | Legacy test acc % (reported, best seed) | Legacy mean of 2 seeds % | v2 test acc % (mean ± std) | Δ mean (pp) | Legacy macro-F1 | v2 macro-F1 (mean) |
|---|---:|---:|---:|---:|---:|---:|
| Hierarchical_MLP → MLP | 56.74 | 56.92 | 93.59 ± 0.15 | +36.66 | 0.5340 | 0.9350 |
| TCN_Kinematic → CNN | 70.96 | 71.57 | 94.65 ± 0.71 | +23.08 | 0.6751 | 0.9492 |
| Standard_LSTM → LSTM | 82.48 | 83.33 | 93.75 ± 0.46 | +10.42 | 0.7974 | 0.9356 |
| LSTM_Attention → LSTM_Attention | 83.46 | 82.90 | 92.89 ± 0.46 | +9.99 | 0.7993 | 0.9312 |
| BiLSTM_Attention → BiLSTM_Attention | 83.09 | 82.17 | 93.71 ± 0.65 | +11.54 | 0.8066 | 0.9375 |
| CNN_BiLSTM → CNN_BiLSTM_Attention | 80.88 | 78.43 | 93.18 ± 0.32 | +14.75 | 0.7834 | 0.9278 |
| Ensemble (legacy: fixed 0.4/0.3/0.3 weights → v2: validation-selected) | 86.03 | – | 95.34 | +9.31 | 0.8317 | 0.9563 |

Legacy CNN_BiLSTM already contained attention pooling, so it is matched with v2 CNN_BiLSTM_Attention; legacy TCN (a dilated temporal CNN) is matched with v2 CNN.

## 3. Ablation — what each correction contributes

Same architectures, same seeds, same split; one change added per row.

| Step | Model | Test acc % | Test macro-F1 | Val macro-F1 |
|---|---|---:|---:|---:|
| A0  Original pipeline (legacy 374-D, no aug, 40 ep) | BiLSTM_Attention | 74.10 ± 1.80 | 0.7047 ± 0.0278 | 0.7057 |
| A0  Original pipeline (legacy 374-D, no aug, 40 ep) | CNN_BiLSTM_Attention | 83.05 ± 0.32 | 0.8082 ± 0.0018 | 0.8142 |
| A1  + corrected v2 features | BiLSTM_Attention | 94.00 ± 0.17 | 0.9383 ± 0.0023 | 0.9304 |
| A1  + corrected v2 features | CNN_BiLSTM_Attention | 92.20 ± 0.06 | 0.9137 ± 0.0023 | 0.9168 |
| A2  + training augmentation | BiLSTM_Attention | 93.46 ± 0.35 | 0.9327 ± 0.0006 | 0.9205 |
| A2  + training augmentation | CNN_BiLSTM_Attention | 92.69 ± 0.64 | 0.9219 ± 0.0113 | 0.9137 |
| A3  + longer schedule & F1 selection (final) | BiLSTM_Attention | 93.71 ± 0.65 | 0.9375 ± 0.0067 | 0.9371 |
| A3  + longer schedule & F1 selection (final) | CNN_BiLSTM_Attention | 93.18 ± 0.32 | 0.9278 ± 0.0071 | 0.9379 |

## 4. Error analysis (final ensemble)

Accuracy by semantic category (lowest first):

| Category | Accuracy % | Test videos |
|---|---:|---:|
| Home | 84.0 | 81 |
| Clothes | 85.0 | 40 |
| Seasons | 94.4 | 18 |
| Means_of_Transportation | 94.4 | 36 |
| Greetings | 95.1 | 41 |
| Colours | 95.5 | 44 |
| Adjectives | 95.9 | 148 |
| Pronouns | 96.9 | 32 |
| People | 97.0 | 101 |
| Society | 97.1 | 69 |
| Animals | 100.0 | 32 |
| Electronics | 100.0 | 30 |
| Days_and_Time | 100.0 | 22 |
| Jobs | 100.0 | 48 |
| Places | 100.0 | 74 |

Most frequent confusions:

| True sign | Predicted as | Count |
|---|---|---:|
| 38. Dress | 46. Clothing | 2 |
| 25. Chair | 63. Winter | 2 |
| 81. Friend | 24. low | 2 |
| 53. Good evening | 51. Good Morning | 2 |
| 15. Boat | 13. Bicycle | 1 |
| 13. Attack | 41. you | 1 |
| 31. Kitchen | 32. Bathroom | 1 |
| 33. Pencil | 32. Bathroom | 1 |
| 23. God | 48. Hello | 1 |
| 19. male | 64. Man | 1 |
