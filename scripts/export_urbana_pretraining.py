"""Export simulated observations from a completed Urbana pilot for pretraining."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.pilot / 'protocol.json').read_text())
    splits = {'train': manifest['train'], 'validation': [manifest['validation']]}
    years = splits['train'] + splits['validation'] + [manifest['test']]
    if len(set(years)) != len(years):
        parser.error('Expected disjoint season years')
    exports = {}
    for split, split_years in splits.items():
        rows = []
        for year in split_years:
            traces = args.pilot / str(year) / 'planner_traces.jsonl'
            for line in traces.read_text().splitlines():
                obs = json.loads(line)['observation']
                if not obs['date'].startswith(f'{year}-'):
                    parser.error(f'Observation year mismatch in {traces}')
                text = 'AquaCrop maize simulation observation:\n' + json.dumps(obs, sort_keys=True, allow_nan=False)
                rows.append(json.dumps({'group': f'urbana_us:{year}-maize', 'text': text}, allow_nan=False))
        if not rows:
            parser.error(f'No observations for {split}')
        exports[split] = '\n'.join(rows) + '\n'
    args.output.mkdir(parents=True, exist_ok=False)
    for split, content in exports.items():
        (args.output / f'{split}.jsonl').write_text(content, encoding='utf-8')


if __name__ == '__main__':
    main()
