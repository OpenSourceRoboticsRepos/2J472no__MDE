"""Summarise the xNet-I-0 vs xNet-I-22k runs from the mmcv .log.json files and
compare the Abs Rel reduction with the paper (Table 1: 0.104 -> 0.096, -7.69%)."""
import glob
import json
import os
import sys


def last_val(work_dir):
    files = sorted(glob.glob(os.path.join(work_dir, '*.log.json')))
    if not files:
        return None
    vals = []
    train_iter = 0
    with open(files[-1]) as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get('mode') == 'train':
                train_iter = rec.get('iter', train_iter)
            elif rec.get('mode') == 'val' and 'abs_rel' in rec:
                rec['train_iter'] = train_iter
                vals.append(rec)
    return vals[-1] if vals else None


def main(root):
    res = {}
    for tag in ('0', '22k'):
        rec = last_val(os.path.join(root, f'xnet_i_{tag}'))
        if rec:
            res[tag] = rec
            print(f'[ablation] xNet-I-{tag:>3}: iter {rec["train_iter"]} a1={rec["a1"]:.4f} '
                  f'abs_rel={rec["abs_rel"]:.4f} rmse={rec["rmse"]:.4f}')
    if len(res) == 2:
        red = 100.0 * (res['0']['abs_rel'] - res['22k']['abs_rel']) / res['0']['abs_rel']
        print(f'[ablation] Abs Rel reduction from 22k decoder pre-training: {red:.2f}% '
              f'(paper: 7.69%)')
        print(f'[demo] RESULT: {"PASS" if red > 0 else "FAIL"} '
              '(pre-trained decoder better than random decoder)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else '/data/work_dirs'))
