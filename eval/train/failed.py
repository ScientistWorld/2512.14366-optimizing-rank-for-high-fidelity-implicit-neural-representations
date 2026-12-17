"""Write a failed-run score file for the visible train slice (stdlib only).

Used by eval/train/evaluate.py when the run fails as a whole, and by
scripts/evaluate_train.sh as a last resort when the evaluator process dies
before it could write anything.  Every required row of every experiment gets
the worst value of every scored metric, so a failed run can never tie the
reference by leaving an empty entry.
"""
import argparse
import json
import os

PROTOCOL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protocol.json')


def load_protocol():
    with open(PROTOCOL_PATH) as f:
        return json.load(f)


def worst_row(protocol):
    return {name: spec['worst'] for name, spec in protocol['metrics'].items()}


def failed_scores(reason, protocol=None):
    protocol = protocol or load_protocol()
    scores = {'slice': protocol['slice'], 'status': 'failed', 'failure': str(reason)[:2000],
              'experiments': {}}
    for exp_name, exp in protocol['experiments'].items():
        scores['experiments'][exp_name] = {
            'results': {row: worst_row(protocol) for row in exp['required_rows']},
        }
    return scores


def write_failed(output, reason):
    scores = failed_scores(reason)
    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    tmp = output + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    os.replace(tmp, output)


def main():
    parser = argparse.ArgumentParser(description='Write a worst-value train score file')
    parser.add_argument('--output', default='scoring/scores_train.json')
    parser.add_argument('--reason', default='evaluator did not produce a score file')
    args = parser.parse_args()
    write_failed(args.output, args.reason)
    print(f'failed-run scores written to {args.output}: {args.reason}')


if __name__ == '__main__':
    main()
