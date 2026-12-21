"""Check the pinned server's own startup and generation evidence, not the requested flags."""
import re
import sys


def check(path, slots, ctx=32768, unified=False):
    layout = f"initializing, n_slots = {slots}, n_ctx_slot = {ctx}, kv_unified = '{str(unified).lower()}'"
    init = configured = False
    generated = 0
    with open(path, errors='replace') as stream:
        for line in stream:
            if 'speculative decoding not supported' in line or 'failed to initialize speculative decoding' in line:
                raise ValueError('speculative decoding disabled')
            if 'common_speculative_init_result: creating MTP draft context against the target model' in line:
                init = True
            if 'load_model:' in line and 'initializing, n_slots =' in line:
                if layout not in line:
                    raise ValueError('unexpected slot count, context or KV layout')
                configured = True
            if init and configured and 'slot print_timing:' in line:
                match = re.search(r'draft acceptance = [0-9.]+\s+\(\s*\d+ accepted /\s*(\d+) generated\)', line)
                if match:
                    generated += int(match[1])
    if not generated:
        raise ValueError('no MTP initialisation plus positive draft count for the planned slot layout')
    return generated


if __name__ == '__main__':
    print('MTP draft tokens in server log:', check(sys.argv[1], int(sys.argv[2])))
