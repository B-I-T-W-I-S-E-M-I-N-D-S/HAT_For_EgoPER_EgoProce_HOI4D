"""Shared command-line options for all HAT datasets.

Each ``opts_<dataset>.py`` module only overrides the defaults that differ for
its dataset (paths, class counts, anchors, ...) and delegates the argument
definitions to :func:`build_parser`. The original ``opts_egtea.py`` /
``opts_thumos.py`` / ``opts_epic.py`` / ``opts_muses.py`` files predate this
helper and keep their own full copies.
"""

import argparse


def build_parser(**overrides):
    """Create the standard HAT argument parser.

    Keyword arguments override the default value of the argument with the
    same name (e.g. ``build_parser(num_of_class=16, anchors='4,8,16')``).
    """
    defaults = dict(
        # Overall settings
        mode='train',
        checkpoint_path='./checkpoint',
        segment_size=64,
        anchors='2,4,6,8,12,16',
        seed=7,
        # Dataset settings
        num_of_class=23,
        data_format='npz_i3d',
        predefined_fps=None,
        video_anno='./data/egtea_annotations_split{}.json',
        video_feature_all_train='./data/I3D/',
        video_feature_all_test='./data/I3D/',
        setup='',
        exp='01',
        split='1',
        # Network
        feat_dim=2048,
        hidden_dim=1024,
        out_dim=23,
        enc_layer=3,
        enc_head=8,
        dec_layer=5,
        dec_head=4,
        diou_weight=1.0,
        glh_gaussians=8,
        glh_kl_weight=1e-4,
        # Training settings
        batch_size=128,
        lr=1e-4,
        weight_decay=1e-4,
        epoch=5,
        lr_step=3,
        # Post processing
        alpha=1.0,
        beta=1.0,
        gamma=0.2,
        pptype='net',
        pos_threshold=0.5,
        sup_threshold=0.1,
        threshold=0.1,
        inference_subset='test',
        soft_nms=0.3,
        video_len_file='./output/video_len_{}.json',
        proposal_label_file='./output/proposal_label_{}.h5',
        suppress_label_file='./output/suppress_label_{}.h5',
        suppress_result_file='./output/suppress_result{}.h5',
        frame_result_file='./output/frame_result{}.h5',
        result_file='./output/result_proposal{}.json',
    )
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError('Unknown option override(s): %s' % ', '.join(sorted(unknown)))
    defaults.update(overrides)

    parser = argparse.ArgumentParser()
    # Overall settings
    parser.add_argument('--mode', type=str, default=defaults['mode'])
    parser.add_argument('--checkpoint_path', type=str, default=defaults['checkpoint_path'])
    parser.add_argument('--segment_size', type=int, default=defaults['segment_size'])
    parser.add_argument('--anchors', type=str, default=defaults['anchors'])
    parser.add_argument('--seed', type=int, default=defaults['seed'],
                        help='random seed for reproducibility')

    # Dataset settings
    parser.add_argument('--num_of_class', type=int, default=defaults['num_of_class'])
    parser.add_argument('--data_format', type=str, default=defaults['data_format'])
    parser.add_argument('--data_rescale', default=False, action='store_true')
    parser.add_argument('--predefined_fps', type=float, default=defaults['predefined_fps'])
    parser.add_argument('--rgb_only', default=False, action='store_true')
    parser.add_argument('--video_anno', type=str, default=defaults['video_anno'])
    parser.add_argument('--video_feature_all_train', type=str, default=defaults['video_feature_all_train'])
    parser.add_argument('--video_feature_all_test', type=str, default=defaults['video_feature_all_test'])
    parser.add_argument('--setup', type=str, default=defaults['setup'])
    parser.add_argument('--exp', type=str, default=defaults['exp'])
    parser.add_argument('--split', type=str, default=defaults['split'])

    # Network
    parser.add_argument('--feat_dim', type=int, default=defaults['feat_dim'])
    parser.add_argument('--hidden_dim', type=int, default=defaults['hidden_dim'])
    parser.add_argument('--out_dim', type=int, default=defaults['out_dim'])
    parser.add_argument('--enc_layer', type=int, default=defaults['enc_layer'])
    parser.add_argument('--enc_head', type=int, default=defaults['enc_head'])
    parser.add_argument('--dec_layer', type=int, default=defaults['dec_layer'])
    parser.add_argument('--dec_head', type=int, default=defaults['dec_head'])
    parser.add_argument('--DSE', default=False, action='store_true',
                        help='Enable Dual-Scale Temporal Encoder. When omitted, MyNet runs as the baseline without DSE.')
    parser.add_argument('--diou', default=False, action='store_true',
                        help='Add DIoU loss on the regressed (start, end) intervals as instance-level supervision.')
    parser.add_argument('--diou_weight', type=float, default=defaults['diou_weight'],
                        help='Coefficient for the DIoU loss when --diou is enabled.')
    parser.add_argument('--GLH', default=False, action='store_true',
                        help='Enable Gaussian Latent History cross-attention after the encoder.')
    parser.add_argument('--glh_gaussians', type=int, default=defaults['glh_gaussians'],
                        help='Number of Gaussian primitives K in the GLH bank.')
    parser.add_argument('--glh_kl_weight', type=float, default=defaults['glh_kl_weight'],
                        help='Weight for the GLH KL regularization term.')

    # Training settings
    parser.add_argument('--batch_size', type=int, default=defaults['batch_size'])
    parser.add_argument('--lr', type=float, default=defaults['lr'])
    parser.add_argument('--weight_decay', type=float, default=defaults['weight_decay'])
    parser.add_argument('--epoch', type=int, default=defaults['epoch'])
    parser.add_argument('--lr_step', type=int, default=defaults['lr_step'])

    # Post processing
    parser.add_argument('--alpha', type=float, default=defaults['alpha'])
    parser.add_argument('--beta', type=float, default=defaults['beta'])
    parser.add_argument('--gamma', type=float, default=defaults['gamma'])
    parser.add_argument('--pptype', type=str, default=defaults['pptype'])
    parser.add_argument('--pos_threshold', type=float, default=defaults['pos_threshold'])
    parser.add_argument('--sup_threshold', type=float, default=defaults['sup_threshold'])
    parser.add_argument('--threshold', type=float, default=defaults['threshold'])
    parser.add_argument('--inference_subset', type=str, default=defaults['inference_subset'])
    parser.add_argument('--soft_nms', type=float, default=defaults['soft_nms'])
    parser.add_argument('--video_len_file', type=str, default=defaults['video_len_file'])
    parser.add_argument('--proposal_label_file', type=str, default=defaults['proposal_label_file'])
    parser.add_argument('--suppress_label_file', type=str, default=defaults['suppress_label_file'])
    parser.add_argument('--suppress_result_file', type=str, default=defaults['suppress_result_file'])
    parser.add_argument('--frame_result_file', type=str, default=defaults['frame_result_file'])
    parser.add_argument('--result_file', type=str, default=defaults['result_file'])
    parser.add_argument('--wterm', type=bool, default=False)

    return parser
