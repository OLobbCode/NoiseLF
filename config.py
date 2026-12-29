from yacs.config import CfgNode as CN

c = CN()

c.SYSTEM = CN()
c.SYSTEM.EXP_NAME = 'exp_noiself'
c.SYSTEM.ITERATION = 30
c.SYSTEM.CHKPT_FREQ = 2
c.SYSTEM.LOG_FREQ = 2
c.SYSTEM.NUM_WORKERS = 0
c.SYSTEM.DEVICE = 'cuda:0'
c.SYSTEM.SEED = 43

c.SOLVER = CN()
c.SOLVER.EPOCHS = 10
c.SOLVER.LR = [1e-5, 5e-6, 1e-7]
c.SOLVER.BATCH_SIZE = 1
c.SOLVER.NCLASS = 2
c.SOLVER.IMG_SIZE = (256, 256)
c.SOLVER.WEIGHT_DECAY = 0.0005
c.SOLVER.BETAS = (0.9, 0.99)

c.SOLVER.FORGET = True
c.SOLVER.DELTA = 0.3
c.SOLVER.A = 0.04
c.SOLVER.G_STEP = 5
c.SOLVER.UNLEARNED = 2
c.SOLVER.SIDE_LOSS = 0.5

c.SOLVER.FOCAL_ATT = True
c.SOLVER.ALPHA = 0.2

c.SOLVER.AUG = False
c.SOLVER.CROP_MIN = 0.8

c.SOLVER.AUX_LOSS = False
c.SOLVER.DISC = 0.23

c.DATA = CN()
c.DATA.TRAIN = CN()
c.DATA.TRAIN.LIST = '../parameters/train.txt'
c.DATA.TRAIN.ROOT = '../Light-Field_dataset/train_data'
c.DATA.TRAIN.NOISE_ROOT = ['../train_data/noisy/RBD']
c.DATA.TEST = CN()
c.DATA.TEST.LIST = '../parameters/test.txt'
c.DATA.TEST.ROOT = '../Light-Field_dataset/test_data'

c.SAVE_ROOT = '../snapshot'
c.VISUAL_ROOT = '../visual_out'
c.MAP_ROOT = '../Test/Out/' + c.SYSTEM.EXP_NAME + '_' + str(c.SYSTEM.ITERATION)

cfg = c
