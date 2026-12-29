import os
import numpy as np
import scipy.io as sio
import torch
from PIL import Image
from torch.utils import data
from config import cfg

MEAN = np.array([0.447, 0.407, 0.386])
STD = np.array([0.244, 0.250, 0.253])


class MyData(data.Dataset):
    def __init__(self, data_root, data_list, noisy_root):
        super(MyData, self).__init__()
        self.root = data_root
        self.noisy_path = noisy_root
        self.list = read_list(data_list)

    def __len__(self):
        return len(self.list)

    def __getitem__(self, index):
        img_name = self.list[index]
        img = load_image(os.path.join(self.root, 'train_images', img_name + '.jpg'))
        focal = load_focal(os.path.join(self.root, 'train_focal', img_name + '.mat'))
        noisy_lbl = [torch.Tensor(load_noisy_label(os.path.join(path, img_name + '.png')))
                     for path in self.noisy_path]

        sample = {'image': normalize(img), 'focal': normalize(focal), 'noisy_label': torch.stack(noisy_lbl),
                  'img_name': img_name, 'idx': index}
        if cfg.SOLVER.AUX_LOSS:
            sample['depth'] = load_depthlab(os.path.join(self.root, 'train_depth', img_name + '.png'))
            sample['lab'] = load_depthlab(os.path.join(self.root, 'train_lab', img_name + '.png'))
        return sample


class MyTestData(data.Dataset):
    def __init__(self, data_root, data_list):
        super(MyTestData, self).__init__()
        self.root = data_root
        self.list = read_list(data_list)

    def __len__(self):
        return len(self.list)

    def __getitem__(self, index):
        img_name = self.list[index]
        img = load_image(os.path.join(self.root, 'train_images', img_name + '.jpg'))
        focal = load_focal(os.path.join(self.root, 'train_focal', img_name + '.mat'))
        return {'image': normalize(img), 'focal': normalize(focal), 'img_name': img_name, 'idx': index}


def get_loader(config, mode):
    if config.SOLVER.BATCH_SIZE != 1:
        raise ValueError('only batch size 1 is supported')
    if mode == 'train':
        dataset = MyData(config.DATA.TRAIN.ROOT, config.DATA.TRAIN.LIST, config.DATA.TRAIN.NOISE_ROOT)
        if config.SOLVER.ALPHA and (len(dataset) < 4 or len(set(dataset.list)) != len(dataset)):
            raise ValueError('the cross-scene loss needs at least 4 different scenes')
    else:
        dataset = MyTestData(config.DATA.TEST.ROOT, config.DATA.TEST.LIST)
    return data.DataLoader(dataset, batch_size=config.SOLVER.BATCH_SIZE, shuffle=(mode == 'train'),
                           num_workers=config.SYSTEM.NUM_WORKERS)


def read_list(path):
    with open(path, 'r') as f:
        return [x.strip() for x in f if x.strip()]


def normalize(img):
    k = img.shape[2] // 3
    img = (img.astype(np.float64) / 255.0 - np.tile(MEAN, k)) / np.tile(STD, k)
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def load_image(path):
    img = Image.open(path).resize((256, 256))
    return np.array(img, dtype=np.int32)


def load_focal(path):
    focal = sio.loadmat(path)['img']
    slices = [Image.fromarray(np.uint8(s)).resize((256, 256)) for s in np.array_split(focal, 12, axis=2)]
    return np.concatenate([np.array(s, dtype=np.int32) for s in slices], axis=2)


def load_depthlab(path):
    img = np.array(Image.open(path).resize((256, 256)), dtype=np.uint8)
    if len(img.shape) == 3:
        img = img[:, :, 0]
    return torch.from_numpy(img[np.newaxis, ...].astype(np.float64) / 255.0).float()


def load_noisy_label(path):
    label = np.array(Image.open(path).resize((256, 256)), dtype=np.int32)
    if len(label.shape) == 3:
        label = label[:, :, 0]
    label = label / 255.
    label = label * 10
    return label.astype(np.int32).astype(np.float32)
