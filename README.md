
# HAT: History-Augmented Anchor Transformer for Online Temporal Action Localization (ECCV 2024) 
### Sakib Reza, Yuexi Zhang, Mohsen Moghaddam, Octavia Camps
#### Northeastern University, Boston, United States
{reza.s,zhang.yuex,mohsen,o.camps}@northeastern.edu

## [Arxiv Preprint](https://arxiv.org/abs/2408.06437) 


## Updates
- Multi-dataset support added: EgoPER, EgoProceL and HOI4D can now be trained/evaluated next to EGTEA (see [Datasets](#datasets))
- Aug 22, 2024 - EGTEA pre-extracted features and config files for other datasets added
- Aug 14, 2024 - Arxiv preprint added
- July 7, 2024 - initial code release 

## Installation

### Prerequisites
- Ubuntu 20.04 
- Python 3.10.9 
- CUDA 12.0  

### Requirements
- pytorch==2.0.0
- numpy==1.23.5
- h5py==3.9.0
- ...

To install all required libraries, execute the pip command below.
```
pip install -r requirement.txt
```

## Training

### Input Features
The Kinetics I3D pre-trained feature of EGTEA dataset can be downloaded from [GDrive link](https://drive.google.com/drive/folders/1Zj1B2UZnjPgLrylhKOfu7m_9rkQFa14T?usp=sharing).   
Files should be located in 'data/'.  
You can get other features from the following links -  
- [EPIC-Kitchen 100](https://github.com/happyharrycn/actionformer_release)
- [THUMOS'14](https://github.com/YHKimGithub/OAT-OSN/)
- [MUSES](https://songbai.site/muses/)

### Config Files
The configuration files for EGTEA are already provided in the repository. For other datasets, they can be downloaded from [GDrive link](https://drive.google.com/drive/folders/19__GnM2HZCCDshED9kadsLNAI9XBvrFd?usp=sharing).

## Datasets

The entry points are dataset agnostic: `--dataset` (default: `egtea`) selects
a per-dataset config (`opts_<dataset>.py`) and `--split` selects the
split/task/category within it. The scripts in [`data_converters/`](data_converters/README.md)
convert the supported third-party datasets into HAT's ActivityNet-style
annotation format under `./data/<dataset>/` and write a `*_meta.json` from
which `num_of_class` / `feat_dim` are configured automatically.

| `--dataset` | `--split` values | data preparation |
|---|---|---|
| `egtea` (default) | `1`–`4` | pre-extracted I3D features (see above), works as before |
| `egoper` | `coffee`, `tea`, `pinwheels`, `oatmeal`, `quesadilla` | `data_converters/convert_egoper.py` (official I3D `.npy` features) |
| `egoprocel` | any converted category, e.g. `BaconAndEggs` | `data_converters/convert_egoprocel.py` + I3D extraction (`feature_extractor.py`) |
| `hoi4d` | `0` (single split) | `data_converters/convert_hoi4d.py` (generates point-cloud features) |

Example (EgoPER coffee task):
```
python data_converters/convert_egoper.py --egoper_root /path/to/EgoPER --task coffee
python main.py --dataset=egoper --split=coffee --mode=train
python main.py --dataset=egoper --split=coffee --mode=test --pptype=nms
```
Checkpoints and result files are namespaced per dataset
(`checkpoint/<dataset>/`, `output/<dataset>_*`), so the original EGTEA
workflow and artifacts are unaffected. See
[`data_converters/README.md`](data_converters/README.md) for all converter
options and the notebook `SOTA-24.00-EGTEA_DATASET.ipynb` for an end-to-end
walkthrough.

### Training Model 
To train the main HAT model, execute the command below.
```
python main.py --mode=train --split=[split #]*

```
```
!python main.py --mode=train --batch_size=256 --epoch=1
```
*If the dataset has any splits (e.g., EGTEA has 4 splits)

To train the post-processing network (OSN), execute the commands below.
```
python supnet.py --mode=make --inference_subset=train --split=[split #]
python supnet.py --mode=make --inference_subset=test --split=[split #]
python supnet.py --mode=train --split=[split #]
```


## Testing
To test HAT, execute the command below.
```
python main.py --mode=test --split=[split #]
```

```
!python main.py --mode=test --batch_size=256 --epoch=1

```

## Citing HAT
Please cite our paper in your publications if it helps your research:

```BibTeX
@inproceedings{reza2022history,
  title={HAT: History-Augmented Anchor Transformer for Online Temporal Action Localization},
  author={Reza, Sakib and Zhang, Yuexi and Moghaddam, Mohsen and Camps, Octavia},
  booktitle={European Conference on Computer Vision},
  pages={XXX--XXX},
  year={2024},
  organization={Springer}
}
```

## Acknowledgment
This repository is created based on the repository of the baseline work [OAT-OSN](https://github.com/YHKimGithub/OAT-OSN/).
