| LLM         | method          |   n | quality   |   wasted_acts |   total_steps |   compensation |   tokens (k) |
|:------------|:----------------|----:|:----------|--------------:|--------------:|---------------:|-------------:|
| DeepSeek-V3 | Oracle          | 144 | 3.79±0.98 |          0    |          18   |           0    |         77.1 |
| DeepSeek-V3 | Absorber (ours) | 144 | 3.07±0.86 |          0.78 |          27.6 |           0.78 |        136.8 |
| DeepSeek-V3 | Full Restart    | 144 | 3.17±0.85 |         11.41 |          30.2 |           3.44 |        116.6 |
| DeepSeek-V3 | Ignore          | 144 | 1.99±1.27 |          0    |          22.9 |           0    |        110   |
| GPT-4o-mini | Oracle          |  41 | 3.20±1.82 |          0    |          14.4 |           0    |         33.7 |
| GPT-4o-mini | Absorber (ours) |  32 | 1.47±0.95 |          1    |          19.8 |           1    |         49.8 |
| GPT-4o-mini | Full Restart    |  33 | 1.67±1.08 |         10.76 |          25.1 |           4.73 |         53.1 |
| GPT-4o-mini | Ignore          |  31 | 1.23±0.62 |          0    |          14.4 |           0    |         33.9 |
| Qwen-Turbo  | Oracle          |  60 | 3.42±1.74 |          0    |          13.2 |           0    |         38.9 |
| Qwen-Turbo  | Absorber (ours) |  60 | 2.73±1.67 |          0.85 |          13.2 |           0.85 |         36.4 |
| Qwen-Turbo  | Full Restart    |  60 | 3.18±1.53 |          9.18 |          18.2 |           4.3  |         46.4 |
| Qwen-Turbo  | Ignore          |  60 | 2.57±1.73 |          0    |          14   |           0    |         39.7 |
