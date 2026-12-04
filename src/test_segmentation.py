import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np,cv2
from segmentation import *
def test_hand(): assert hand_worked_otsu_example()["passed"]
def test_global(): assert np.array_equal(global_threshold_numpy(np.array([[0,127,128,255]],np.uint8)),[[0,0,1,1]])
def test_otsu_cv():
 a=np.random.default_rng(9).integers(0,256,(40,40),dtype=np.uint8)
 t=otsu_threshold_numpy(a);tc,_=cv2.threshold(a,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU);assert t==int(tc)
def test_binary_edges():
 a=np.zeros((32,32),np.uint8);a[:,16:]=255
 assert set(np.unique(edge_mask(a,"sobel"))).issubset({0,1})
