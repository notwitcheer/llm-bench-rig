#!/bin/bash
# writes FROZEN.sha256 in the nb dir (relative paths from there; absolute for the toolcall manifest and the agenttest FROZEN)
cd /home/witcheer/voxel-stage/q4full/nb || exit 1
sha256sum PREREG.md q4_fit.py q4_speed.py q4_cell.py q4_plan.py q4_readout.py rows-q4.json \
  ../tc/driver.py ../tc/qwen38_xml.py ../tc/bfcl_items.py ../tc/roundtrip_test.py ../tc/q4/roundtrip_q4.py ../tc/q4/special_parity.py ../tc/q4/s5_history_parity.py rows-cmp.json \
  ../tok/tokenizer.json ../tok/tokenizer_config.json ../tok/chat_template.jinja ../tok/vocab.json ../tok/merges.txt ../tok/config.json ../tok/generation_config.json \
  ../proof/render/prompts_toolcall-v1.jsonl.gz ../proof/render/prompt_index.json ../proof/render/prompt_stats.json ../proof/gguf-meta.json ../proof/gguf-embedded-template.jinja ../proof/sha256-gguf.txt \
  ../at/run_agent.py ../at/row_info.py ../at/aggregate.py ../at/parse_server_log.py \
  /home/witcheer/toolcall-v1/frozen/toolcall-v1/manifest.json > FROZEN.sha256
wc -l FROZEN.sha256
