# Official pooled metrics (from stored eval summaries)

Time computed: 2026-11-20 Asia/Shanghai (after ACL grant to cheerhin).
Source: `official_split_compare/results/paper_split_eval/summary.json`, fields `protocols.single_scale.pooled_overall_mIoU` and `pooled_per_class_IoU`.
These were written by `eval_paper_split.py` from summed confusion matrices over Moon_3/5/7. No new test inference was run.
This is **not** a same-pipeline official SegFormer baseline comparison; 89.96 is the published Table V number.

## Baseline 20k (ROW+BLV, last.pth), single-scale

- Scene-mean mIoU: 0.938323 (93.83)
- **Official pooled mIoU: 0.934812 (93.48)**
- vs published SegFormer 89.96: +3.52 pt

| Class | Pooled IoU | Official Table V | Delta (pt) |
|---|---:|---:|---:|
| regolith | 99.32 | (not tabulated here) | — |
| rock | 88.42 | 81.69 | +6.73 |
| crater | 84.39 | 80.37 | +4.02 |
| mountain | 95.47 | 89.16 | +6.31 |
| sky | 99.81 | (not tabulated here) | — |

SIR fine-tune pooled numbers are documented below as a completed negative ablation, not for selection.

| Run | Scene-mean | Pooled mIoU | Pooled crater | Pooled rock |
|---|---:|---:|---:|---:|
| paper_ft_sir01_s101_eval | 93.41 | 92.99 | 81.82 | 88.44 |
| paper_ft_sir01_s102_eval | 93.65 | 93.31 | 83.48 | 88.48 |
| paper_ft_sir02_s101_eval | 93.11 | 92.69 | 80.72 | 88.36 |
| paper_ft_sir02_s102_eval | 93.44 | 93.13 | 82.57 | 88.50 |
