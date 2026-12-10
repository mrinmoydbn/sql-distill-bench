# Benchmark comparison

## Overall metrics

| Run | Execution accuracy | Valid SQL rate | Schema errors | Syntax errors | Wrong results | p50 latency (ms) | p95 latency (ms) | Avg output tokens | Cost per 1M queries (USD) | Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini_35_flash_lite | 83.75% | 99.25% | 3 | 0 | 62 | 4,003.18 | 6,592.64 | 37.60 | $303.01 | 1.00× |
| qwen35_2b_q4 | 48.25% | 80.25% | 73 | 5 | 128 | 680.75 | 1,319.62 | 44.64 | N/A | 5.88× |

Speedup uses the highest positive p50 latency as the reference (gemini_35_flash_lite). N/A indicates unavailable data.

## Execution accuracy by SQL complexity

| SQL complexity | Examples | gemini_35_flash_lite | qwen35_2b_q4 |
| --- | --- | --- | --- |
| simple_select | 140 | 92.86% | 70.00% |
| join | 63 | 82.54% | 46.03% |
| group_by_having | 96 | 71.88% | 39.58% |
| nested_or_set_op | 68 | 75.00% | 23.53% |
| order_limit | 33 | 100.00% | 36.36% |

## Execution accuracy by Database

| Database | Examples | gemini_35_flash_lite | qwen35_2b_q4 |
| --- | --- | --- | --- |
| battle_death | 7 | 100.00% | 42.86% |
| car_1 | 45 | 73.33% | 15.56% |
| concert_singer | 17 | 94.12% | 47.06% |
| course_teach | 17 | 100.00% | 76.47% |
| cre_Doc_Template_Mgt | 33 | 96.97% | 60.61% |
| dog_kennels | 37 | 67.57% | 40.54% |
| flight_2 | 32 | 68.75% | 78.12% |
| museum_visit | 6 | 100.00% | 83.33% |
| network_1 | 28 | 71.43% | 50.00% |
| orchestra | 16 | 100.00% | 62.50% |
| pets_1 | 18 | 94.44% | 66.67% |
| poker_player | 15 | 100.00% | 46.67% |
| real_estate_properties | 4 | 75.00% | 25.00% |
| singer | 16 | 100.00% | 68.75% |
| student_transcripts_tracking | 27 | 77.78% | 48.15% |
| tvshow | 31 | 93.55% | 48.39% |
| voter_1 | 4 | 100.00% | 100.00% |
| world_1 | 47 | 76.60% | 21.28% |

## Paired comparisons

| From | To | Fixed | Regressed | Both failed | Both passed | Exact McNemar p-value |
| --- | --- | --- | --- | --- | --- | --- |
| gemini_35_flash_lite | qwen35_2b_q4 | 12 | 154 | 53 | 181 | 1.40908e-32 |
