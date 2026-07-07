"""Dataset-aware option dispatcher.

Selects the per-dataset option module based on a ``--dataset`` command line
flag (default: ``egtea``) and delegates the remaining arguments to it, so the
training / testing entry points stay dataset agnostic:

    python main.py --dataset=egtea  --mode=train ...
    python main.py --dataset=egoper --split=coffee --mode=train ...

Supported datasets: egtea, egoper, egoprocel, hoi4d, thumos, epic, muses.

If the (formatted) annotation file has a sibling ``*_meta.json`` file written
by one of the ``data_converters`` scripts, ``num_of_class`` / ``feat_dim``
are filled in from it automatically unless they were given explicitly on the
command line.
"""

import argparse
import json
import os
import sys

import opts_egtea
import opts_egoper
import opts_egoprocel
import opts_hoi4d

_DATASET_MODULES = {
    'egtea': opts_egtea,
    'egoper': opts_egoper,
    'egoprocel': opts_egoprocel,
    'hoi4d': opts_hoi4d,
}

# Optional configs shipped with the original repo (kept for convenience).
for _name, _module in (('thumos', 'opts_thumos'), ('epic', 'opts_epic'), ('muses', 'opts_muses')):
    try:
        _DATASET_MODULES[_name] = __import__(_module)
    except ImportError:
        pass


def _pop_dataset_arg(argv):
    """Remove --dataset[=value] from argv and return (dataset, remaining)."""
    dataset = 'egtea'
    remaining = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == '--dataset':
            if i + 1 >= len(argv):
                raise SystemExit('--dataset requires a value')
            dataset = argv[i + 1]
            i += 2
            continue
        if arg.startswith('--dataset='):
            dataset = arg.split('=', 1)[1]
            i += 1
            continue
        remaining.append(arg)
        i += 1
    return dataset, remaining


def _apply_meta(args, argv):
    """Fill num_of_class / feat_dim from the converter meta file, if any."""
    try:
        anno_path = args.video_anno.format(args.split)
    except (AttributeError, KeyError, IndexError):
        return
    meta_path = os.path.splitext(anno_path)[0] + '_meta.json'
    if not os.path.exists(meta_path):
        return
    with open(meta_path) as fp:
        meta = json.load(fp)

    def user_gave(flag):
        return any(a == flag or a.startswith(flag + '=') for a in argv)

    if 'num_of_class' in meta and not user_gave('--num_of_class'):
        args.num_of_class = int(meta['num_of_class'])
        print('[opts] num_of_class=%d (from %s)' % (args.num_of_class, meta_path))
    if 'feat_dim' in meta and not user_gave('--feat_dim'):
        args.feat_dim = int(meta['feat_dim'])
        print('[opts] feat_dim=%d (from %s)' % (args.feat_dim, meta_path))


def parse_opt():
    dataset, remaining = _pop_dataset_arg(sys.argv[1:])
    if dataset not in _DATASET_MODULES:
        raise SystemExit("Unknown --dataset '%s'. Available: %s"
                         % (dataset, ', '.join(sorted(_DATASET_MODULES))))

    module = _DATASET_MODULES[dataset]
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]] + remaining
        args = module.parse_opt()
    finally:
        sys.argv = original_argv

    args.dataset = dataset
    if not hasattr(args, 'split'):
        args.split = '1'  # some legacy opts modules (e.g. thumos) define no --split
    _apply_meta(args, remaining)

    # Give every non-EGTEA dataset its own intermediate-file namespace so the
    # cached video-length / proposal-label / suppress files never collide with
    # the original EGTEA ones (or with another dataset / split / task).
    if dataset != 'egtea' and getattr(args, 'setup', '') == '':
        args.setup = '%s_%s' % (dataset, getattr(args, 'split', '0'))
    return args
