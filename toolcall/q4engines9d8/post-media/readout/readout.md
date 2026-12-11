# 9d8-qwen4-engines readout

## Speed sweep (64K ctx, PLE in RAM, temp=0, thinking off)

| arm | load s | srv tok/s | wall tok/s | draft acc | pp16k tok/s | pp32k tok/s | peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basalt-base | 16.0 | 355.49 | 351.0 | - | 39125.24 | 36772.39 | 20986 |
| basalt-dflash2 | 14.0 | 760.25 | 739.93 | 73.6% | 39010.67 | 36617.78 | 21642 |
| basalt-mtp | 14.0 | 673.05 | 656.85 | 70.3% | 38337.1 | 33193.58 | 21524 |
| llamacpp-base | 12.0 | 198.83 | 196.36 | - | 9768.14 | 8795.05 | 23802 |
| llamacpp-mtp | 2.0 | 282.96 | 277.72 | 66.7% | 9103.68 | 8125.62 | 24972 |
| strata-base | 13.0 | 254.36 | 248.29 | - | 8581.88 | 8571.02 | 31194 |
| strata-mtp | 10.0 | 367.62 | 361.65 | 40.9% | 8846.04 | 8596.91 | 31314 |

## Paired BFCL v4 single-turn tool calling (899 frozen items, OpenAI /v1/chat/completions)

- **llamacpp-mtp**: 777/899 (86.43%) | http_err=0 | srv_tok/s=287.74 | outcomes={'correct': 777, 'wrong_call': 90, 'malformed_structure': 6, 'false_call': 26}
- **strata-mtp**: 794/899 (88.32%) | http_err=0 | srv_tok/s=397.09 | outcomes={'correct': 794, 'wrong_call': 76, 'malformed_structure': 4, 'false_call': 25}
- **basalt-dflash2**: 787/899 (87.54%) | http_err=0 | srv_tok/s=713.56 | outcomes={'correct': 787, 'wrong_call': 81, 'malformed_structure': 4, 'false_call': 27}
- **strata-mtp_vs_llamacpp-mtp**: diff=+1.89 pp (95% CI [+0.54, +3.25] pp, a_only=11, b_only=28, McNemar p=0.009475) -> **HOLDS**
- **basalt-dflash2_vs_llamacpp-mtp**: diff=+1.11 pp (95% CI [-0.26, +2.49] pp, a_only=15, b_only=25, McNemar p=0.15386) -> **HOLDS**
- **basalt-dflash2_vs_strata-mtp**: diff=-0.78 pp (95% CI [-2.07, +0.51] pp, a_only=21, b_only=14, McNemar p=0.310505) -> **-**

## Real Hermes Agent fix-shopcart race

- **llamacpp-mtp**: 2/2 gate PASS | median pass wall=37.53 s
- **strata-mtp**: 2/2 gate PASS | median pass wall=35.26 s
- **basalt-dflash2**: 2/2 gate PASS | median pass wall=29.07 s
