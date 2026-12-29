import argparse
import os
import cv2
import numpy as np

EPS = 2.2204e-16


def im2double(im):
    return cv2.normalize(im.astype('float'), None, 0.0, 1.0, cv2.NORM_MINMAX)


def load_pair(pred_path, gt_path):
    pred = im2double(cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE))
    gt = im2double(cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)) >= 0.5
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
    return pred, gt


def pr_count(pred, gt, thresholds):
    hit = np.array([np.sum(gt & (pred >= th)) for th in thresholds], np.float64)
    alg = np.array([np.sum(pred >= th) for th in thresholds], np.float64)
    return hit / (alg + EPS), hit / gt.sum()


def evaluate(pred_dir, gt_dir):
    thresholds = np.linspace(0, 1, 100)
    names = [x for x in sorted(os.listdir(gt_dir)) if os.path.exists(os.path.join(pred_dir, x))]
    mae, prec, recall = [], [], []
    for name in names:
        pred, gt = load_pair(os.path.join(pred_dir, name), os.path.join(gt_dir, name))
        mae.append(np.mean(np.abs(pred - gt)))
        if gt.any():
            p, r = pr_count(pred, gt, thresholds)
            prec.append(p)
            recall.append(r)
    prec, recall = np.mean(prec, 0), np.mean(recall, 0)
    f_score = 1.3 * prec * recall / (0.3 * prec + recall + EPS)
    return len(names), f_score.max(), np.mean(mae)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True, help='folder of predicted saliency maps')
    parser.add_argument('--gt', required=True, help='folder of ground truth')
    args = parser.parse_args()

    num, max_f, mae = evaluate(args.pred, args.gt)
    print('images: %d  max F: %.3f  MAE: %.3f' % (num, max_f, mae))
