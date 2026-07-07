"""Options for the EgoProceL egocentric procedure-learning benchmark
(key-step annotations for CMU-Kitchens, EGTEA-GazeP, MECCANO, EPIC-Tents,
PC Assembly / Disassembly, ...).

Prepare the data first with ``data_converters/convert_egoprocel.py`` — it
converts the per-video key-step CSV annotations of one category into the
HAT-style annotation JSON plus a ``*_meta.json`` (num_of_class is picked up
from it automatically). Extract I3D features for the videos with
``feature_extractor.py`` (rgb+flow ``.npz``, 2048-D).

``--split`` selects the category name used during conversion, e.g.::

    python main.py --dataset=egoprocel --split=BaconAndEggs --mode=train
"""

import opts_base


def parse_opt():
    parser = opts_base.build_parser(
        # '{}' is replaced by the category name given via --split
        split='BaconAndEggs',
        video_anno='./data/egoprocel/egoprocel_annotations_{}.json',
        video_feature_all_train='./data/egoprocel/I3D/',
        video_feature_all_test='./data/egoprocel/I3D/',
        data_format='npz_i3d',
        feat_dim=2048,           # I3D rgb(1024) + flow(1024)
        num_of_class=12,         # BaconAndEggs: 11 key-steps + background (auto-set from meta)
        out_dim=12,
        anchors='4,8,16,32,48,64',
        checkpoint_path='./checkpoint/egoprocel',
        result_file='./output/egoprocel_result_proposal{}.json',
        frame_result_file='./output/egoprocel_frame_result{}.h5',
        suppress_result_file='./output/egoprocel_suppress_result{}.h5',
    )
    return parser.parse_args()
