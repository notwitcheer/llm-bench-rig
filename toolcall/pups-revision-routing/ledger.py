"""Synthetic ledger request export and offline native-call check. No network or tool execution."""
import argparse
import hashlib
import json


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(batch, j):
    fam = j % 4
    loc = j // 4 % 3
    depth = (1024, 2304)[(batch + j // 12 + j % 4) % 2]
    p = depth * (1, 5, 9)[loc] // 10
    case = 1000000 + batch * 60 + j
    part = 'part-' + sha(('request:' + str(case)).encode())[:12]
    vals = [sha(f'w52:{case}:{i}'.encode()) for i in range(depth)]
    rows = [f'part-{v[:12]} batch={v[20:28]}' for v in vals]

    def target(i):
        return f'{part} batch={vals[i][20:28]}'

    rows[p] = target(p)
    rule = 'Use the unique exact part number.'
    if fam == 1:
        for i in range(1, 17):
            k = (p + i * 41) % depth
            rows[k] = part[:-2] + '%02x' % ((int(part[-2:], 16) + i) % 256) + rows[k][len(part):]
    elif fam == 2:
        rows[p // 2] = target(p // 2)
        rule = 'Rows are chronological. Use the LAST row for this exact part number, ignoring superseded rows.'
    elif fam == 3:
        k = (p + depth) // 2
        rows[p // 2] = target(p // 2) + ' APPROVED'
        rows[p] += ' APPROVED'
        rows[k] = target(k) + ' PENDING'
        rule = 'Rows are chronological. Use the LAST APPROVED row for this exact part number. Ignore PENDING rows.'

    hits = [r for r in rows if r.split()[0] == part and 'PENDING' not in r]
    require(len(hits) == 1 + (fam >= 2) and hits[-1] == rows[p], 'ambiguous')
    props = {k: {'type': 'string'} for k in ('part', 'batch')}
    tool = {
        'type': 'function',
        'function': {
            'name': 'dispatch',
            'description': 'Record the requested part and its batch.',
            'parameters': {
                'type': 'object',
                'properties': props,
                'required': list(props),
            },
        },
    }
    x = dict(
        model='local',
        messages=[dict(role='user', content='')],
        tools=[tool],
        chat_template_kwargs={'enable_thinking': True},
        reasoning_budget_tokens=512,
        temperature=0,
        seed=1221,
        max_tokens=1024,
        cache_prompt=False,
        stream=False,
    )
    x['messages'][0]['content'] = (
        rule
        + ' Call dispatch once with the requested part and its batch as strings. No other action.\n'
        + '\n'.join(rows)
        + '\n\nRequested part: '
        + part
    )
    return (x, dict(part=part, batch=vals[p][20:28]), [fam, loc, depth])


def evaluate(response, expected):
    choice = response['choices'][0]
    if choice['finish_reason'] == 'length':
        return 'capped'
    msg = choice['message']
    calls = msg.get('tool_calls') or []
    if not calls and ('<tool_call' in (msg.get('content') or '') or choice['finish_reason'] == 'tool_calls'):
        return 'malformed'
    if len(calls) != 1 or calls[0]['function']['name'] != 'dispatch':
        return 'miss'
    try:
        actual = json.loads(calls[0]['function']['arguments'])
    except (TypeError, ValueError):
        return 'malformed'
    return 'pass' if actual == expected else 'wrong'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=int)
    p.add_argument('row', type=int, choices=range(60), metavar='0..59')
    p.add_argument('--response', type=argparse.FileType('r'))
    args = p.parse_args()
    request, expected, _ = build(args.batch, args.row)
    if args.response:
        print(evaluate(json.load(args.response), expected))
    else:
        print(json.dumps(request, sort_keys=True))
