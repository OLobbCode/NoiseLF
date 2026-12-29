# Learning from Pixel-Level Noisy Label: A New Perspective for Light Field Saliency Detection

PyTorch code for our CVPR 2022 paper. [[arXiv]](https://arxiv.org/abs/2204.13456)

## Requirements

Python 3, PyTorch and torchvision (>= 0.13), and

```
pip install numpy scipy pillow matplotlib opencv-python yacs
```

## Data

Put the data next to the code folder:

```
├── NoiseLF
├── parameters
│   ├── train.txt           # training image names
│   └── test.txt            # test image names
├── Light-Field_dataset
│   ├── train_data
│   │   ├── train_images    # all-focus images, .jpg
│   │   └── train_focal     # focal stacks, .mat
│   └── test_data
│       ├── train_images
│       └── train_focal
└── train_data/noisy/RBD    # noisy labels, .png
```

The txt files contain one image name per line, without extension. Each `.mat` file stores 12 focal slices as an `h x w x 36` array named `img`.

Paths and hyper-parameters are set in `config.py`.

## Training

```
python train.py
```

Snapshots are saved to `../snapshot`.

## Testing

Set `c.SYSTEM.ITERATION` in `config.py` to the snapshot you want to use, then run

```
python test.py
python evaluate.py --pred ../Test/Out/exp_noiself_30 --gt path/to/gt
```

## Citation

```
@inproceedings{feng2022learning,
  title={Learning from Pixel-Level Noisy Label: A New Perspective for Light Field Saliency Detection},
  author={Feng, Mingtao and Liu, Kendong and Zhang, Liang and Yu, Hongshan and Wang, Yaonan and Mian, Ajmal},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={1746--1756},
  year={2022}
}
```
