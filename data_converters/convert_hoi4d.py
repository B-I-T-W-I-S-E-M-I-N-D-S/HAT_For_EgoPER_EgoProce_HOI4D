"""Convert the HOI4D action-segmentation data to the HAT format.

HOI4D (https://github.com/leolyliu/HOI4D_ActionSeg) provides 150-frame point
cloud clips (15 fps) with frame-wise action labels in HDF5 files::

    <hoi4d_root>/train1.h5 ... train4.h5     datasets: pcd (N,150,2048,3),
    <hoi4d_root>/test1.h5, test2.h5          center (N,150,3), label (N,150)

This script

  1. merges consecutive frames with the same label into temporal action
     segments (HAT-style annotations), and
  2. encodes every frame's point cloud into a compact geometric feature
     vector (centroid/std/min/max statistics + a deterministic sample of
     ``--num_points`` centroid-normalized points sorted by distance), giving
     a per-clip feature matrix of shape (150, num_points*3 + 12).

The lightweight geometric encoding makes the pipeline run end-to-end; for
stronger results replace the ``features/*.npy`` files with per-frame
embeddings from a point-cloud backbone (e.g. P4Transformer/PPTr) — feat_dim
is picked up automatically from the ``*_meta.json``.

Output (into ``--out_dir``, default ``./data/hoi4d``):

    hoi4d_annotations.json / hoi4d_annotations_meta.json
    features/<clip_name>.npy

Example::

    python data_converters/convert_hoi4d.py --hoi4d_root /path/to/AS_data_base_h5

Then train with ``python main.py --dataset=hoi4d``.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_hat_annotations, summarize

TRAIN_FILES = ['train1.h5', 'train2.h5', 'train3.h5', 'train4.h5']
TEST_FILES = ['test1.h5', 'test2.h5']


def load_mapping(path):
    """Official mapping file format: '<id> <action name>' per line."""
    names = {}
    with open(path) as fp:
        for line in fp:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                names[int(parts[0])] = parts[1].strip().replace(',', ' ')
    return names


def labels_to_segments(labels, fps):
    """Merge consecutive equal frame labels into (start_s, end_s, label) runs."""
    segments = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            segments.append((start / fps, i / fps, int(labels[start])))
            start = i
    return segments


def encode_frame(points, num_points, rng_seed):
    """Compact geometric descriptor of one frame's point cloud."""
    points = points.astype(np.float32)
    centroid = points.mean(axis=0)
    centered = points - centroid
    stats = np.concatenate([centroid, centered.std(axis=0),
                            centered.min(axis=0), centered.max(axis=0)])
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(len(points), size=num_points, replace=len(points) < num_points)
    sample = centered[idx]
    order = np.argsort(np.linalg.norm(sample, axis=1))
    return np.concatenate([stats, sample[order].reshape(-1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hoi4d_root', required=True,
                        help='folder containing train1..4.h5 and test1..2.h5')
    parser.add_argument('--out_dir', default='./data/hoi4d')
    parser.add_argument('--fps', type=float, default=15.0,
                        help='frame rate of the 150-frame clips')
    parser.add_argument('--num_points', type=int, default=128,
                        help='points sampled per frame for the geometric features')
    parser.add_argument('--background_ids', default='',
                        help='comma-separated label ids treated as background (excluded '
                             'from the action segments), e.g. --background_ids=0')
    parser.add_argument('--mapping', default=None,
                        help="optional mapping file with '<id> <action name>' per line")
    parser.add_argument('--max_clips_per_file', type=int, default=None,
                        help='cap clips per h5 file (for quick experiments)')
    args = parser.parse_args()

    try:
        import h5py
    except ImportError:
        raise SystemExit('This converter needs h5py: pip install h5py')

    background_ids = {int(x) for x in args.background_ids.split(',') if x.strip() != ''}
    names = load_mapping(args.mapping) if args.mapping else {}

    def label_of(action_id):
        return names.get(action_id, 'action_%02d' % action_id)

    feat_dir = os.path.join(args.out_dir, 'features')
    os.makedirs(feat_dir, exist_ok=True)

    database = {}
    label_names = set()
    feat_dim = None

    for subset, files in (('train', TRAIN_FILES), ('test', TEST_FILES)):
        for fname in files:
            path = os.path.join(args.hoi4d_root, fname)
            if not os.path.exists(path):
                print('[warn] missing file skipped: %s' % path)
                continue
            stem = os.path.splitext(fname)[0]
            with h5py.File(path, 'r') as f:
                n_clips = f['label'].shape[0]
                if args.max_clips_per_file is not None:
                    n_clips = min(n_clips, args.max_clips_per_file)
                print('%s: %d clips' % (fname, n_clips))
                for i in range(n_clips):
                    clip_name = '%s_%04d' % (stem, i)
                    labels = np.asarray(f['label'][i]).astype(np.int64)
                    pcd = np.asarray(f['pcd'][i])  # (150, 2048, 3)

                    feats = np.stack(
                        [encode_frame(pcd[t], args.num_points, rng_seed=t)
                         for t in range(pcd.shape[0])]).astype(np.float32)
                    feat_dim = feats.shape[1]
                    np.save(os.path.join(feat_dir, clip_name + '.npy'), feats)

                    annotations = []
                    for st, ed, action in labels_to_segments(labels, args.fps):
                        if action in background_ids:
                            continue
                        label = label_of(action)
                        label_names.add(label)
                        annotations.append({'segment': [round(st, 3), round(ed, 3)],
                                            'label': label})

                    database[clip_name] = {
                        'subset': subset,
                        'duration': round(len(labels) / args.fps, 3),
                        'annotations': annotations,
                    }

    if not database:
        raise SystemExit('No clips converted - check --hoi4d_root.')

    out_path = os.path.join(args.out_dir, 'hoi4d_annotations.json')
    meta_path = write_hat_annotations(
        out_path, database, label_names, feat_dim=feat_dim,
        extra_meta={'fps': args.fps, 'num_points': args.num_points})
    summarize(database, label_names, out_path, meta_path)
    print('  features: %s' % feat_dir)


if __name__ == '__main__':
    main()
