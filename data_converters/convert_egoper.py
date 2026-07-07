"""Convert an EgoPER task to the HAT annotation / feature format.

EgoPER (CVPR 2024, https://github.com/robert80203/EgoPER_official) ships:

    <egoper_root>/annotation.json               time stamps + step labels
    <egoper_root>/<task>/training.txt           split files (one video id
    <egoper_root>/<task>/validation.txt          per line)
    <egoper_root>/<task>/test.txt
    <egoper_root>/<task>/features_10fps/        per-video I3D .npy (T, 2048)

This script writes into ``--out_dir`` (default ``./data/egoper``):

    egoper_annotations_<task>.json        HAT ActivityNet-style annotations
    egoper_annotations_<task>_meta.json   num_of_class / label names
    features_<task>/<video_id>.npy        (optionally strided) features

Example::

    python data_converters/convert_egoper.py \
        --egoper_root /path/to/EgoPER --task coffee --feature_stride 4

Then train with ``python main.py --dataset=egoper --split=coffee``.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_hat_annotations, summarize

SPLIT_FILES = [('training.txt', 'train'),
               ('validation.txt', 'validation'),
               ('test.txt', 'test')]


def load_step_names(path):
    """Optional 'id name...' per line mapping file."""
    names = {}
    with open(path) as fp:
        for line in fp:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                names[int(parts[0])] = parts[1].strip().replace(',', ' ')
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--egoper_root', required=True,
                        help='EgoPER dataset root (contains annotation.json and the task folders)')
    parser.add_argument('--task', default='coffee',
                        choices=['coffee', 'tea', 'pinwheels', 'oatmeal', 'quesadilla'])
    parser.add_argument('--out_dir', default='./data/egoper')
    parser.add_argument('--fps', type=float, default=10.0,
                        help='fps of the pre-extracted features (features_10fps -> 10)')
    parser.add_argument('--feature_stride', type=int, default=4,
                        help='temporal stride applied when copying features; larger values '
                             'shorten the sequences so the default HAT anchors fit the long '
                             'procedure steps (1 = keep all feature frames)')
    parser.add_argument('--features_subdir', default='features_10fps',
                        help='feature folder name inside the task folder')
    parser.add_argument('--background_ids', default='0',
                        help='comma-separated step ids treated as background and skipped')
    parser.add_argument('--step_names', default=None,
                        help="optional text file mapping 'id step-name' per line")
    args = parser.parse_args()

    anno_path = os.path.join(args.egoper_root, 'annotation.json')
    with open(anno_path) as fp:
        all_annot = json.load(fp)
    if args.task not in all_annot:
        raise SystemExit('Task %r not found in %s (tasks: %s)'
                         % (args.task, anno_path, ', '.join(all_annot)))
    segments = all_annot[args.task]['segments']

    background_ids = {int(x) for x in args.background_ids.split(',') if x.strip() != ''}
    step_names = load_step_names(args.step_names) if args.step_names else {}

    def label_of(step_id):
        return step_names.get(step_id, 'step_%02d' % step_id)

    # video id -> subset
    subset_of = {}
    for fname, subset in SPLIT_FILES:
        split_path = os.path.join(args.egoper_root, args.task, fname)
        if not os.path.exists(split_path):
            print('[warn] split file missing, skipped: %s' % split_path)
            continue
        with open(split_path) as fp:
            for line in fp:
                vid = line.strip()
                if vid:
                    subset_of[vid] = subset
    if not subset_of:
        raise SystemExit('No split files found under %s'
                         % os.path.join(args.egoper_root, args.task))

    feat_src = os.path.join(args.egoper_root, args.task, args.features_subdir)
    feat_dst = os.path.join(args.out_dir, 'features_%s' % args.task)
    os.makedirs(feat_dst, exist_ok=True)

    database = {}
    label_names = set()
    feat_dim = None
    skipped = []

    for entry in segments:
        vid = entry['video_id']
        if vid not in subset_of:
            continue
        labels = entry['labels']
        time_stamps = np.asarray(labels['time_stamp'], dtype=np.float64)  # (N, 2) seconds
        actions = [int(a) for a in labels['action']]

        src_npy = os.path.join(feat_src, vid + '.npy')
        if not os.path.exists(src_npy):
            skipped.append(vid)
            continue
        feats = np.load(src_npy)
        duration = len(feats) / args.fps
        feats = np.ascontiguousarray(feats[::args.feature_stride]).astype(np.float32)
        feat_dim = feats.shape[1]
        np.save(os.path.join(feat_dst, vid + '.npy'), feats)

        annotations = []
        for (st, ed), action in zip(time_stamps, actions):
            if action in background_ids:
                continue
            st = float(max(0.0, st))
            ed = float(min(duration, ed))
            if ed <= st:
                continue
            label = label_of(action)
            label_names.add(label)
            annotations.append({'segment': [st, ed], 'label': label})

        database[vid] = {
            'subset': subset_of[vid],
            'duration': round(float(duration), 3),
            'annotations': annotations,
        }

    if skipped:
        print('[warn] %d videos skipped (no feature file): %s'
              % (len(skipped), ', '.join(skipped[:10]) + ('...' if len(skipped) > 10 else '')))
    if not database:
        raise SystemExit('No videos converted - check --egoper_root / --task / features.')

    out_path = os.path.join(args.out_dir, 'egoper_annotations_%s.json' % args.task)
    meta_path = write_hat_annotations(
        out_path, database, label_names, feat_dim=feat_dim,
        extra_meta={'task': args.task, 'feature_fps': args.fps / args.feature_stride,
                    'feature_stride': args.feature_stride})
    summarize(database, label_names, out_path, meta_path)
    print('  features: %s' % feat_dst)


if __name__ == '__main__':
    main()
