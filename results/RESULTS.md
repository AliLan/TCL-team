# RARE reproduction on DAD — results (local RTX 5070, batch 2, 20 epochs, epoch chosen on validation)

| Run | Epochs | Best val epoch | Val AP | Val mTTA | **Test AP** | **Test mTTA** | TTA@R80 | Test AP w/o dark | Paper AP / mTTA | min/epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| RARE baseline (ours) | 20/20 | 14 | 0.701 | 2.11 | 0.622 | 2.34 | 2.43 | 0.626 | 62.2 / 2.51 | 56.7 |
| Track A: + focal loss | 20/20 | 19 | 0.699 | 1.82 | 0.607 | 2.33 | 2.99 | 0.604 | — | 56.7 |
| Track B: learned self-attn, no L_R | 20/20 | 18 | 0.535 | 3.33 | 0.424 | 3.58 | 3.91 | 0.426 | — | 58.7 |
| A + B | 20/20 | 11 | 0.478 | 3.72 | 0.464 | 3.54 | 3.71 | 0.469 | — | 58.5 |
| Table 3 (b) w/o L_R | 20/20 | 19 | 0.503 | 2.92 | 0.471 | 3.32 | 3.57 | 0.464 | 56.3 / 2.53 | 56.6 |
| Table 3 (c) w/o F_backbone | 20/20 | 17 | 0.617 | 2.07 | 0.585 | 2.58 | 3.01 | 0.586 | 54.0 / 2.58 | 54.9 |
| Table 3 (d) w/o F_neck | 20/20 | 17 | 0.690 | 1.98 | 0.586 | 2.58 | 3.07 | 0.589 | 56.0 / 2.52 | 50.9 |
| RARE baseline, seed 1 | 20/20 | 17 | 0.680 | 2.56 | 0.555 | 3.12 | 3.16 | 0.561 | 62.2 / 2.51 | 56.8 |

## Speed (batch 1, 100-frame clips, after warm-up)

| Run | GPU | FP32 ms/frame | FP16 ms/frame | YOLOv10x alone ms/frame | Paper |
|---|---|---|---|---|---|
| RARE baseline (ours) | NVIDIA GeForce RTX 5070 | 20.7 | 22.77 | 15.6 | 13.6 ms (RTX 6000 Ada) |
| Track B: learned self-attn, no L_R | NVIDIA GeForce RTX 5070 | 21.29 | 22.56 | 15.51 | 13.6 ms (RTX 6000 Ada) |

Test numbers are from one evaluation of the validation-selected checkpoint (466 test clips; 17 dark clips per Phase 3 EDA).
