"""Options for the HOI4D action-segmentation benchmark (CVPR 2022).

HOI4D clips are 150-frame point-cloud sequences (15 fps) with frame-wise
action labels. Prepare the data first with
``data_converters/convert_hoi4d.py`` — it converts the frame-wise labels of
the official ``train*.h5`` / ``test*.h5`` files into HAT-style temporal
action segments and encodes each frame's point cloud into a per-clip feature
``.npy`` (feat_dim / num_of_class are picked up from the ``*_meta.json``
automatically)::

    python main.py --dataset=hoi4d --mode=train
"""

import opts_base


def parse_opt():
    parser = opts_base.build_parser(
        split='0',               # HOI4D has a single train/test split
        video_anno='./data/hoi4d/hoi4d_annotations.json',
        video_feature_all_train='./data/hoi4d/features/',
        video_feature_all_test='./data/hoi4d/features/',
        data_format='npy',
        feat_dim=396,            # geometric point-cloud encoding (auto-set from meta)
        num_of_class=20,         # 19 action classes + background (auto-set from meta)
        out_dim=20,
        anchors='2,4,8,16,32,64',
        checkpoint_path='./checkpoint/hoi4d',
        result_file='./output/hoi4d_result_proposal{}.json',
        frame_result_file='./output/hoi4d_frame_result{}.h5',
        suppress_result_file='./output/hoi4d_suppress_result{}.h5',
    )
    return parser.parse_args()
