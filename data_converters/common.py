"""Shared helpers for the dataset -> HAT annotation converters.

HAT consumes ActivityNet-style annotation files::

    {
      "version": "VERSION 1.3",
      "database": {
        "<video_name>": {
          "subset": "train" | "validation" | "test",
          "duration": <seconds>,
          "annotations": [
            {"segment": [<start s>, <end s>], "label": "<class name>"},
            ...
          ]
        },
        ...
      }
    }

Next to each annotation file the converters also write a ``*_meta.json``
(num_of_class, label names, optionally feat_dim) which ``opts.py`` reads to
configure the model automatically.
"""

import json
import os


def write_hat_annotations(out_path, database, label_names, feat_dim=None, extra_meta=None):
    """Write the HAT annotation JSON and its sibling ``*_meta.json``."""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    with open(out_path, 'w') as fp:
        json.dump({'version': 'VERSION 1.3', 'database': database}, fp, indent=2)

    meta = {
        'num_of_class': len(label_names) + 1,  # + background class used by HAT
        'label_names': sorted(label_names),
        'num_videos': len(database),
    }
    if feat_dim is not None:
        meta['feat_dim'] = int(feat_dim)
    if extra_meta:
        meta.update(extra_meta)

    meta_path = os.path.splitext(out_path)[0] + '_meta.json'
    with open(meta_path, 'w') as fp:
        json.dump(meta, fp, indent=2)

    return meta_path


def summarize(database, label_names, out_path, meta_path):
    subsets = {}
    n_segments = 0
    for info in database.values():
        subsets[info['subset']] = subsets.get(info['subset'], 0) + 1
        n_segments += len(info['annotations'])
    print('Wrote %s' % out_path)
    print('  meta: %s' % meta_path)
    print('  videos per subset: %s' % ', '.join('%s=%d' % kv for kv in sorted(subsets.items())))
    print('  segments: %d, action classes: %d (+1 background -> num_of_class=%d)'
          % (n_segments, len(label_names), len(label_names) + 1))
