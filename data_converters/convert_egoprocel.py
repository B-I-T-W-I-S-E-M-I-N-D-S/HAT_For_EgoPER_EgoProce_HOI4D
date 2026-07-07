"""Convert one EgoProceL category to the HAT annotation format.

EgoProceL (https://github.com/Sid2697/EgoProceL-egocentric-procedure-learning)
provides per-video key-step annotation CSVs (no header)::

    <start seconds>,<end seconds>,<keystep id>[. optional description]

organised as ``<annotations_root>/<category>/<video_name>.csv`` for the
categories of CMU-Kitchens, EGTEA-GazeP (BaconAndEggs, Cheeseburger, ...),
MECCANO, EPIC-Tents, PC Assembly / Disassembly, etc.

This script writes into ``--out_dir`` (default ``./data/egoprocel``):

    egoprocel_annotations_<category>.json        HAT-style annotations
    egoprocel_annotations_<category>_meta.json   num_of_class / label names

Video durations are read from the videos (``--videos_dir``, needs OpenCV),
from already-extracted features (``--features_dir`` + ``--feature_fps``), or
fall back to the last key-step end time.

EgoProceL has no official train/test split; videos are assigned
deterministically (every ``--test_every``-th video of the sorted list goes to
the test subset) unless ``--test_list`` is given.

Example::

    python data_converters/convert_egoprocel.py \
        --annotations_dir /path/to/EgoProceL/annotations/EGTEA_GazeP/BaconAndEggs \
        --category BaconAndEggs --videos_dir /path/to/videos/BaconAndEggs

Then extract I3D features for the same videos with ``feature_extractor.py``
into ``./data/egoprocel/I3D/`` and train with
``python main.py --dataset=egoprocel --split=BaconAndEggs``.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_hat_annotations, summarize

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI')


def parse_keystep_csv(path):
    """Yield (start, end, keystep_id) tuples from an EgoProceL annotation CSV."""
    rows = []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',', 2)
            if len(parts) < 3:
                continue
            start, end = float(parts[0]), float(parts[1])
            # label field looks like '3', '3.', or '3. crack the eggs'
            token = parts[2].strip().split()[0].rstrip('.')
            rows.append((start, end, int(token)))
    return rows


def probe_video_duration(videos_dir, stem):
    try:
        import cv2
    except ImportError:
        raise SystemExit('--videos_dir needs OpenCV: pip install opencv-python')
    for ext in VIDEO_EXTS:
        path = os.path.join(videos_dir, stem + ext)
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps > 0 and n_frames > 0:
                return n_frames / fps
    return None


def feature_duration(features_dir, stem, feature_fps):
    import numpy as np
    for ext, key in (('.npz', 'rgb'), ('.npz', 'feats'), ('.npy', None)):
        path = os.path.join(features_dir, stem + ext)
        if os.path.exists(path):
            data = np.load(path)
            arr = data if key is None else (data[key] if key in getattr(data, 'files', []) else None)
            if arr is not None:
                return len(arr) / feature_fps
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--annotations_dir', required=True,
                        help='folder with the key-step CSV files of one category')
    parser.add_argument('--category', required=True,
                        help='category name, becomes the --split value for main.py')
    parser.add_argument('--out_dir', default='./data/egoprocel')
    parser.add_argument('--videos_dir', default=None,
                        help='folder with the raw videos (used to probe durations)')
    parser.add_argument('--features_dir', default=None,
                        help='folder with extracted features (alternative duration source)')
    parser.add_argument('--feature_fps', type=float, default=2.0,
                        help='feature vectors per second in --features_dir '
                             '(feature_extractor.py default: 24fps / step 12 = 2.0)')
    parser.add_argument('--test_every', type=int, default=4,
                        help='every N-th video (sorted) goes to the test subset')
    parser.add_argument('--test_list', default=None,
                        help='optional file with one test video name per line (overrides --test_every)')
    args = parser.parse_args()

    csv_files = sorted(glob.glob(os.path.join(args.annotations_dir, '*.csv')))
    if not csv_files:
        raise SystemExit('No CSV annotations found in %s' % args.annotations_dir)

    test_set = None
    if args.test_list:
        with open(args.test_list) as fp:
            test_set = {line.strip() for line in fp if line.strip()}

    database = {}
    label_names = set()

    for idx, csv_path in enumerate(csv_files):
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        rows = parse_keystep_csv(csv_path)
        if not rows:
            print('[warn] empty annotation skipped: %s' % csv_path)
            continue

        duration = None
        if args.videos_dir:
            duration = probe_video_duration(args.videos_dir, stem)
        if duration is None and args.features_dir:
            duration = feature_duration(args.features_dir, stem, args.feature_fps)
        if duration is None:
            duration = max(end for _, end, _ in rows) * 1.02  # fallback: last key-step

        annotations = []
        for start, end, keystep in rows:
            start = max(0.0, start)
            end = min(float(duration), end)
            if end <= start:
                continue
            label = 'keystep_%02d' % keystep
            label_names.add(label)
            annotations.append({'segment': [round(start, 3), round(end, 3)], 'label': label})

        if test_set is not None:
            subset = 'test' if stem in test_set else 'train'
        else:
            subset = 'test' if (idx % args.test_every) == args.test_every - 1 else 'train'

        database[stem] = {
            'subset': subset,
            'duration': round(float(duration), 3),
            'annotations': annotations,
        }

    out_path = os.path.join(args.out_dir, 'egoprocel_annotations_%s.json' % args.category)
    meta_path = write_hat_annotations(out_path, database, label_names,
                                      extra_meta={'category': args.category})
    summarize(database, label_names, out_path, meta_path)
    print('  reminder: extract I3D features for these videos into ./data/egoprocel/I3D/ '
          '(see feature_extractor.py)')


if __name__ == '__main__':
    main()
