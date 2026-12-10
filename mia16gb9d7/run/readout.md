# 9d7 readout (measured)

**verdict:** REPRODUCED ON 32 GB, NOT UNDER 16 GB

- reason: startup, short_text, tool_call and all ctx legs passed
- cap: NOT a 16 GB reproduction: measured peak 17872 MiB exceeds 16384 MiB, reported as a 32 GB run

| leg | status | phase | failure_class |
|---|---|---|---|
| ctx_131072 | pass | generate | none |
| ctx_262144 | pass | generate | none |
| ctx_32768 | pass | generate | none |
| ctx_65536 | pass | generate | none |
| ctx_8192 | pass | generate | none |
| short_text | pass | generate | none |
| startup | pass | load | none |
| tool_call | pass | generate | none |

legs recorded: 8 (pass 8, fail 0)

