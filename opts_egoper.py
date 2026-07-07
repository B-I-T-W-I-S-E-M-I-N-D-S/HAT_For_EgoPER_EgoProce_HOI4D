"""Options for the EgoPER dataset (CVPR 2024, "Error Detection in Egocentric
Procedural Task Videos").

Prepare the data first with ``data_converters/convert_egoper.py`` — it writes
the HAT-style annotation JSON, a ``*_meta.json`` (num_of_class is picked up
from it automatically) and the per-video ``.npy`` I3D features.

``--split`` selects the EgoPER task: coffee, tea, pinwheels, oatmeal or
quesadilla, e.g.::

    python main.py --dataset=egoper --split=coffee --mode=train
"""

import opts_base


def parse_opt():
    parser = opts_base.build_parser(
        # '{}' is replaced by the task name given via --split
        split='coffee',
        video_anno='./data/egoper/egoper_annotations_{}.json',
        video_feature_all_train='./data/egoper/features_{}/',
        video_feature_all_test='./data/egoper/features_{}/',
        data_format='npy',
        feat_dim=2048,           # I3D features shipped with EgoPER
        num_of_class=16,         # coffee: 15 steps + background (auto-set from meta)
        out_dim=16,
        anchors='4,8,16,32,48,64',
        checkpoint_path='./checkpoint/egoper',
        result_file='./output/egoper_result_proposal{}.json',
        frame_result_file='./output/egoper_frame_result{}.h5',
        suppress_result_file='./output/egoper_suppress_result{}.h5',
    )
    return parser.parse_args()
