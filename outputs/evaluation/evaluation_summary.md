# Road Guardian — Test Set Evaluation Summary

- **Checkpoint:** `baseline_cv.pt`
- **Architecture:** `resnet18`
- **Test Samples:** 1500

## Overall Metrics
- **Accuracy:** 0.8387
- **Macro Precision:** 0.7539
- **Macro Recall:** 0.6908
- **Macro F1-Score:** 0.7133
- **Weighted F1-Score:** 0.8273

## Safety-Critical Focus: `Collision` Class (Label = 1)
- **Collision Recall (Sensitivity):** 0.4448
- **Collision Precision:** 0.6364
- **Collision F1-Score:** 0.5236
- **Missed Collisions (False Negatives):** 166
- **False Alarms (False Positives):** 76

## Per-Class Summary
| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `No_Collision` (0) | 0.8714 | 0.9367 | 0.9029 | 1201 |
| `Collision` (1) | 0.6364 | 0.4448 | 0.5236 | 299 |

## Confusion Matrix (rows = true, cols = predicted)
- `[[TN=1125, FP=76], [FN=166, TP=133]]`

## Classification Report
```text
precision    recall  f1-score   support

No_Collision     0.8714    0.9367    0.9029      1201
   Collision     0.6364    0.4448    0.5236       299

    accuracy                         0.8387      1500
   macro avg     0.7539    0.6908    0.7133      1500
weighted avg     0.8246    0.8387    0.8273      1500
```
