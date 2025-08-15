#!/usr/bin/env python
# coding: utf-8

# In[428]:


# packages for projection
import h5py

# packages for detection
import time
import numpy as np
print(f'numpy: {np.__version__}')
import zarr
print(f'zarr: {zarr.__version__}')
import torch
from torch.nn import functional as F
print(f'torch: {torch.__version__}')
import PIL
print(f'PIL: {PIL.__version__}')

from matplotlib import pyplot as plt
#get_ipython().run_line_magic('matplotlib', 'inline')

from modules.multi_scale_representation import get_gauss_filter, get_gabor_bank, MSR

# packages for training pipeline
import os
from os import path as osp
import random
import math
import numpy as np
import statistics
#import utils_MegaDepth as utils
from PIL import Image, ImageDraw

import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch import nn
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import resnet18

import datetime
import argparse

# argparse
# Parsing arguments
parser = argparse.ArgumentParser(description='train_feature_descriptor')

parser.add_argument('num_triplets', metavar='num_triplets', type=int, help='enter num_triplets/batch_size')
parser.add_argument('num_image_pairs_per_scene', metavar='num_image_pairs_per_scene', type=int, help='enter num_image_pairs_per_scene')
parser.add_argument('patch_window', metavar='patch_window', type=int, help='enter patch_window')
parser.add_argument('num_epochs', metavar='num_epochs', type=int, help='enter num_epochs')
parser.add_argument('margin', metavar='margin', type=int, help='enter margin for triplet loss')
parser.add_argument('save_checkpoints', metavar='save_checkpoints', type=bool, help='enter boolean if save model.parameters')
parser.add_argument('log_tensorboard', metavar='log_tensorboard', type=bool, help='enter boolean if save to tensorboard')

args = parser.parse_args()

# In[429]:

# slurm
SLURM_JOB_ID = os.environ['SLURM_JOB_ID']

# paths
working_directory = "/home/griesshaber/Bachelorarbeit"
path_to_data = f'/scratch/{SLURM_JOB_ID}/MegaDepth' 

scene_info_path = osp.join(path_to_data, "scene_info")
scene_info_additional_path = osp.join(path_to_data, "scene_info_additional")

# tensorboard 
tensorboard_file = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/tensorboard/full_pipeline_50_fixed_final'

# tracking training progress in external file
track_file = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/tracking_live/full_pipeline_50_fixed_final/tracking_live_file.txt'

# listing file names in scenes_info folder. List all npz-file-names in array.
scenes_file_names = sorted(os.listdir(scene_info_path))


# In[430]:


# Track beginning of code
main_code_start = f'Main code start at: {datetime.datetime.now()}'
open_track_file = open(track_file, "w")
open_track_file.write(f'{main_code_start}\n')
open_track_file.close()
print(main_code_start)


# In[431]:


# remove invalid scenes
if len(scenes_file_names) == 192:
    del scenes_file_names[75]
    del scenes_file_names[11]
print(f'There are {len(scenes_file_names)} valid scenes.')


# In[432]:


# utils_MegaDepth

# load npz scene
def load_scene(scene_info_path, scene_file_name):
    return np.load(osp.join(scene_info_path, scene_file_name), allow_pickle = True)

# load npz scene additional
def load_scene_additional(scene_info_additional_path, scene_file_name): 
    return np.load(osp.join(scene_info_additional_path, scene_file_name), allow_pickle = True)

# get scene key in scene file name
def get_scene_key(scene_file_name):
    _, scene_name = osp.split(scene_file_name)
    return scene_name[:4]

# load depth map of an image
def get_depth_map(depth_path):
    with h5py.File(depth_path, 'r') as hdf: 
        ls = list(hdf.keys())
        data = hdf.get('depth')
        depth_map = np.array(data)
    return depth_map

# project anchor points to positive points
def project_anchor_points_to_positive_points(anchor_points, anchor_points_depth, anchor_idx, 
                                             positive_idx, num_pairs, current_loaded_scene):
    
    # Convert anchor_points to homogeneous representation
    anchor_points_homogeneous = np.vstack([anchor_points, np.ones(num_pairs)])

    # Create projection matrices for anchor image
    anchor_intrinsics = current_loaded_scene['intrinsics'][anchor_idx]
    anchor_extrinsics = current_loaded_scene['poses'][anchor_idx]
    
    # Create projection matrices for positive image
    positive_intrinsics = current_loaded_scene['intrinsics'][positive_idx]
    positive_extrinsics = current_loaded_scene['poses'][positive_idx]

    # Homogeneous coordinates to input camera
    input_camera = np.dot(np.linalg.inv(anchor_intrinsics), anchor_points_homogeneous)

    # Adjust input camera with depth and convert to 4D homogeneous coordinates for world coordinates
    input_camera_depth = np.vstack([input_camera * anchor_points_depth, np.ones(num_pairs)])

    # Convert input camera coordinates with depth to world coordinates and then to output camera coordinates
    output_camera_depth = np.dot(np.dot(positive_extrinsics, np.linalg.inv(anchor_extrinsics)), input_camera_depth)

    # Save projected output camera with depth coordinates for occlusion check later
    output_camera_depth_positive = output_camera_depth

    # Dividing by depth to get position on image plane
    output_camera = np.empty([3, num_pairs])
    output_camera[0] = output_camera_depth[0]/output_camera_depth[2]
    output_camera[1] = output_camera_depth[1]/output_camera_depth[2]
    output_camera[2] = output_camera_depth[2]/output_camera_depth[2]

    # Camera coordinates to pixel coordinates of output camera
    output_pixels_homogeneous = np.dot(positive_intrinsics, output_camera)
    positive_points = output_pixels_homogeneous[:-1] 
    
    # Round all pixels
    positive_points = np.rint(positive_points).astype(int)
    
    # Return positive_points
    return positive_points, positive_intrinsics, output_camera_depth_positive

# project anchor feature points to positive feature points
def get_positive_feature_points(path_to_data, anchor_idx, positive_idx, current_loaded_scene, anchor_feature_points):

    # get depth map of anchor
    anchor_depth_path = osp.join(path_to_data, current_loaded_scene['depth_paths'][anchor_idx])
    anchor_depth_map = get_depth_map(anchor_depth_path)

    # get depth map of positive
    positive_depth_path = osp.join(path_to_data, current_loaded_scene['depth_paths'][positive_idx])
    positive_depth_map = get_depth_map(positive_depth_path)

    # get anchor points and their depths
    anchor_us = anchor_feature_points[:, 1]
    anchor_vs = anchor_feature_points[:, 0] 
    anchor_feature_points_depth = anchor_depth_map[anchor_vs, anchor_us]
    
    # reshape anchor feature points to 2 x N
    anchor_feature_points = np.stack((anchor_us, anchor_vs)) # 2 X N

    # num_pair brauche ich nicht, schickt hier alle punkte durch!!!
    num_pairs = anchor_feature_points.shape[1]

    # project anchor_points to positive_points (already rounded)
    positive_feature_points, positive_intrinsics, output_camera_depth_positive = project_anchor_points_to_positive_points(anchor_feature_points, anchor_feature_points_depth, anchor_idx, 
                                                                                                                          positive_idx, num_pairs, current_loaded_scene) 
    # occlusion check

    # real depths of all positive_points
    positive_points_depth = np.zeros(num_pairs)

    # get positive points
    us = positive_feature_points[0]
    vs = positive_feature_points[1]
    h, w = positive_depth_map.shape

    # boolean if point lies in image
    in_image = (0 <= us) & (us < w) & (0 <= vs) & (vs < h)

    # get depths if point lies in image
    positive_points_depth[in_image] = positive_depth_map[vs[in_image], us[in_image]]

    # convert positive point to homogeneous pixels
    positive_points_homogeneous = np.vstack([positive_feature_points, np.ones(num_pairs)])

    # homogeneous coordinates to positive camera
    positive_camera = np.dot(np.linalg.inv(positive_intrinsics), positive_points_homogeneous)

    # adjust positive camera with depth and convert to 4D homogeneous coordinates for world coordinates
    positive_camera_depth = positive_camera * positive_points_depth
    output_camera_depth_positive = output_camera_depth_positive[:-1,:] 

    # compute euclidean distance of positive_camera_depth
    real_depths = np.sqrt(np.square(positive_camera_depth).sum(axis=0))
    
    # check with projected depths
    projected_depths = np.sqrt(np.square(output_camera_depth_positive).sum(axis=0))

    # occlusions? --> generate boolean mask to get points
    thresholds = abs(real_depths - projected_depths) / projected_depths
    valid_points_indices = np.where(thresholds < 0.02)[0]

    # valid anchor points
    valid_anchor_points = np.transpose(anchor_feature_points[:, valid_points_indices])
    valid_positive_points = np.transpose(positive_feature_points[:, valid_points_indices])

    return valid_anchor_points, valid_positive_points, valid_points_indices

# sample negative feature point
def sample_negative_feature_point(possible_negatives, scale, scale_space, h_p, w_p, padding, K=6):
    
    # number of possible negatives at given scale
    number_of_possible_negatives = possible_negatives.shape[0]

    if number_of_possible_negatives == 0:
        return sample_negative_random_point(scale, scale_space, h_p, w_p, padding)
    
    # get random idx to select single possible negative
    random_negative_idx = torch.randint(0, number_of_possible_negatives, (1,))

    # get sampled negative feature point with correct scale
    negative_feature_point = possible_negatives[random_negative_idx, :]
    
    h_n = negative_feature_point[0, 0]
    w_n = negative_feature_point[0, 1]
    
    # check if negative feature point lies in square local neighborhood K
    if abs(h_p - h_n) < K and abs(w_p - w_n) < K:
        index = random_negative_idx
        possible_negatives = torch.cat([possible_negatives[0:index, :], possible_negatives[index+1:, :]], axis=0)
        return sample_negative_feature_point(possible_negatives, scale, scale_space, h_p, w_p, padding)
    else:
        return h_n, w_n 

# sample negative random point
def sample_negative_random_point(scale, scale_space, h_p, w_p, padding, K=6):
    
    # get shape of scale space
    _, _, _, h, w = scale_space.shape 

    # sample random pixel location in scale space
    h_n = torch.randint(0 + padding, h - padding, (1,))
    w_n = torch.randint(0 + padding, w - padding, (1,))
    
    # check if negative feature point lies in square local neighborhood K 
    if abs(h_p - h_n) < K and abs(w_p - w_n) < K:
        return sample_negative_random_point(scale, scale_space, h_p, w_p, padding)
    else:
        return h_n, w_n


# In[433]:


# utils_detection

# load image from image path
def load_img(img_path):
    with PIL.Image.open(img_path) as img_file:
        img = np.array(img_file)
    h, w = img.shape[:2]
    return img.reshape(h, w, -1)

# convert image to tensor
def to_torch(img):
    return torch.tensor(
        img/255.,
        dtype=torch.float32,
    ).mean(dim=-1, keepdim=True).permute(2,0,1).unsqueeze(0)

# show torch image
def show_torch(img_torch, figsize=None):
    plt.figure(figsize=figsize)
    plt.imshow(img_torch.numpy()[0,0], cmap='gray')
    plt.axis('off')
    plt.show()

def show_gabor_bank(gabor_bank):
    num_directions = gabor_bank.shape[0]//2
    h,w = gabor_bank.shape[-2:]
    gabor_bank_numpy = gabor_bank.view(2,num_directions,h,w).numpy()
    vmin = gabor_bank.min()
    vmax = gabor_bank.max()
    scale = 4
    plt.figure(figsize=(scale*num_directions,scale*2))
    for i in range(2):
        for j in range(num_directions):
            plt.subplot(2, num_directions, i*num_directions+j+1)
            plt.axis('off')
            plt.imshow(gabor_bank_numpy[i,j], cmap='gray', vmin=vmin, vmax=vmax)


# In[434]:


# SIFT detection 

def pad_image_reflect(img, k):
    return torch.nn.functional.pad(
        img,
        pad=[k,k,k,k],
        mode='reflect',
    )

def get_scalespace_with_gabor(
    image,
    num_levels,
    k_gauss=4,
    k_gabor=4,
    sigma_gauss=np.sqrt(2),
    sigma_gabor=np.sqrt(2),
):    
    gauss_filter = get_gauss_filter(k=k_gauss, sigma=sigma_gauss)
    gabor_bank = get_gabor_bank(k=k_gabor, sigma=sigma_gabor)
    laplace = []
    gabor = []
    h, w = image.shape[-2:]
    gauss_in = image.view(-1, 1, h, w)
    dilations = 2**np.arange(num_levels)
    for dilation in dilations:
        
        gauss_out = torch.conv2d(
            pad_image_reflect(gauss_in, k_gauss*dilation),
            weight=gauss_filter,
            dilation=dilation,
        )
        laplace.append(gauss_in - gauss_out)
        gabor.append(torch.conv2d(
                gauss_in,
                weight=gabor_bank,
                padding=k_gabor*dilation,
                dilation=dilation,
            )
        )
        #show_torch(torch.cat([gauss_in, torch.abs(laplace[-1])], dim=-1), figsize=(16,9))
        gauss_in = gauss_out
    return torch.stack(laplace, dim=-3), torch.stack(gabor, dim=-3)

def detect_blobs_gabor(laplace, gabor, threshold=0., edge_threshold=0.):
    responses = torch.abs(laplace)
    edge_responses = torch.abs(gabor[:,:8]).min(dim=1, keepdim=True)[0]
    winners = responses[:, :, :, 1:-1, 1:-1].argmax(dim=2, keepdim=True)   
    n, c, _, h, w = responses.shape
    candidates_list = []
    pictures = []
    tuples = [(i,j) for i in range(3) for j in range(3) if i!=1 or j!=1]
    center = responses[:, :, :, 1:-1, 1:-1]
    center_edge = edge_responses[:, :, :, 1:-1, 1:-1]
    num_levels = responses.shape[2]
    levels = torch.arange(num_levels).view(1, 1, -1, 1, 1)
    candidates = (winners==levels) & (center > threshold) & (center_edge > edge_threshold)
    for i, j in tuples:
        candidates &= center > responses[:, :, :, i:h-2+i, j:w-2+j]
    candidates = torch.argwhere(candidates).view(-1,5)
    return candidates

def get_derivatives(scale_space):

    N, C, L, H, W = scale_space.shape
    conv1 = lambda v: torch.conv1d(v, torch.tensor([[[-0.5, 0., 0.5]]]), padding=1)
    conv2 = lambda v: torch.conv1d(v, torch.tensor([[[1., -2., 1.]]]), padding=1)
    
    # first order
    get_dv_dx = lambda v: conv1(v.reshape(-1, 1, W)).view(N, C, L, H, W)
    get_dv_dy = lambda v: conv1(v.swapaxes(3,4).reshape(-1, 1, H)).view(N, C, L, W, H).swapaxes(3,4)
    get_dv_ds = lambda v: conv1(v.swapaxes(2,4).reshape(-1, 1, L)).view(N, C, W, H, L).swapaxes(2,4)
    
    dv_dx = get_dv_dx(scale_space)
    dv_dy = get_dv_dy(scale_space)
    dv_ds = get_dv_ds(scale_space)
    
    jacobian = torch.stack([dv_dx, dv_dy, dv_ds], dim=0).permute(1,2,3,4,5,0).view(N, C, L, H, W, 3, 1)
    
    # second order
    get_dv_dxx = lambda v: conv2(v.reshape(-1, 1, W)).view(N, C, L, H, W)
    get_dv_dyy = lambda v: conv2(v.swapaxes(3,4).reshape(-1, 1, H)).view(N, C, L, W, H).swapaxes(3,4)
    get_dv_dss = lambda v: conv2(v.swapaxes(2,4).reshape(-1, 1, L)).view(N, C, W, H, L).swapaxes(2,4)
    
    dv_dxx = get_dv_dxx(scale_space)
    dv_dyy = get_dv_dyy(scale_space)
    dv_dss = get_dv_dss(scale_space)
    
    dv_dxy = get_dv_dx(dv_dy)
    dv_dxs = get_dv_dx(dv_ds)
    dv_dys = get_dv_dy(dv_ds)
    
    hessian = torch.stack([
        dv_dxx, dv_dxy, dv_dxs,
        dv_dxy, dv_dyy, dv_dys,
        dv_dxs, dv_dys, dv_dss,
    ], dim=0).permute(1,2,3,4,5,0).view(N, C, L, H, W, 3, 3)
    
    return jacobian, hessian

def select_elements(x, idx):
    return x.__getitem__([idx[...,i] for i in range(idx.shape[-1])])

def detection(img, num_levels=6, threshold_contrast=0.03, threshold_curvature=10):
    # build scale_space
    scalespace, gabor = get_scalespace_with_gabor(img, num_levels=num_levels)
    
    # extract candidates
    candidates = detect_blobs_gabor(scalespace, gabor, threshold=0., edge_threshold=0.)
    
    # compute derivatives required for quadratic taylor polynom
    jacobian, hessian = get_derivatives(scalespace)
    
    # select candidates
    jacobian = select_elements(jacobian, candidates)
    hessian = select_elements(hessian, candidates)

    # invert Hessian to get extrema of the second order polynom
    hessian_inv, hessian_info = torch.linalg.inv_ex(hessian)
    hessian_not_singular = (hessian_info == 0)

    # discard points with singular Hessian
    jacobian = jacobian[hessian_not_singular]
    hessian = hessian[hessian_not_singular]
    hessian_inv = hessian_inv[hessian_not_singular]
    candidates = candidates[hessian_not_singular]

    # compute critcal points where they exist
    critical_points = -hessian_inv @ jacobian
    
    # discard point which belong to other pixels.
    within_pixel = torch.abs(critical_points).max(dim=1)[0].view(-1) < 0.5
    critical_points = critical_points[within_pixel]
    jacobian = jacobian[within_pixel]
    hessian = hessian[within_pixel]
    candidates = candidates[within_pixel]

    # evaluate the taylor polynomial at the critical point to discard low-contrast points
    d_0 = select_elements(scalespace, candidates).view(-1,1,1)
    critical_responses = d_0 + jacobian.mT @ critical_points + critical_points.mT @ hessian @ critical_points
    valid_contrast = torch.abs(critical_responses.view(-1)) >= threshold_contrast
    candidates = candidates[valid_contrast]
    
    if threshold_curvature > 0:
        # compute hessian eigenvalues
        hessian = hessian[valid_contrast]
        trace = lambda x: x.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1)
        R = trace(hessian[:,:2,:2])**2 / torch.det(hessian[:,:2,:2])
        valid_curvature = R < (threshold_curvature + 1)**2 / threshold_curvature
        candidates = candidates[valid_curvature]
    
    return candidates, scalespace


# In[435]:


# custom class
class MegaDepth(Dataset):
    
    def __init__(self, path_to_data, scenes_file_names, num_triplets, num_image_pairs_per_scene, 
                 patch_window, transform=None):
        
        # load arguments
        self.path_to_data = path_to_data
        self.scenes_file_names = scenes_file_names
        self.num_triplets = num_triplets
        self.num_image_pairs_per_scene = num_image_pairs_per_scene
        self.patch_window = patch_window
        self.transform = transform
        
        # create paths
        self.scene_info_path = osp.join(self.path_to_data, 'scene_info')
        self.scene_info_additional_path = osp.join(self.path_to_data, 'scene_info_additional')
        
        # load all scene_info npz files
        self.dict_all_loaded_scenes = {get_scene_key(scene_file_name): load_scene(self.scene_info_path, scene_file_name) for scene_file_name in self.scenes_file_names}
        
        # load all scene_info_additional npz files
        self.additional_info = {get_scene_key(scene_file_name): load_scene_additional(self.scene_info_additional_path, scene_file_name) for scene_file_name in self.scenes_file_names}       

        # compute length of data set depending on num_image_pairs_per_scene
        self.length = len(scenes_file_names) * self.num_image_pairs_per_scene
        
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        
        # compute scene idx
        scene_idx = idx // self.num_image_pairs_per_scene
        
        # get information of current scene
        current_scene_file_name = self.scenes_file_names[scene_idx] 
        current_scene_key = get_scene_key(current_scene_file_name)
        current_loaded_scene = self.dict_all_loaded_scenes[current_scene_key]
        
        # sample anchor idx
        anchor_idx = np.random.choice(self.additional_info[current_scene_key]['valid_indices'])
        
        # sample positive_idx
        overlap_idx = self.additional_info[current_scene_key]['overlap'].tolist()[anchor_idx]
        positive_idx = np.random.choice(overlap_idx)

        # get anchor image
        anchor_image_path = osp.join(self.path_to_data, current_loaded_scene['image_paths'][anchor_idx])
        anchor_image = load_img(anchor_image_path)
        anchor_image_as_torch = to_torch(anchor_image) # h x w
        
        # get positive image
        positive_image_path = osp.join(self.path_to_data, current_loaded_scene['image_paths'][positive_idx])
        positive_image = load_img(positive_image_path)
        positive_image_as_torch = to_torch(positive_image) # h x w
        
        #######################################

        # time stamp 1
        time_stamp = f'START ANCHOR DETECTION: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()

        # detection of anchor points
        anchor_detection, anchor_scale_space = detection(anchor_image_as_torch)
        anchor_scales = anchor_detection[:, 2]
        anchor_feature_points = anchor_detection[:, -2:]

        # time stamp 2
        time_stamp = f'END ANCHOR DETECTION: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()
        
        # check if not enough anchor feature points were detected
        if anchor_feature_points.shape[0] < self.num_triplets:
            return None
        
        # vectors are returned as w x h 
        anchor_feature_points, positive_feature_points, valid_indices = get_positive_feature_points(path_to_data, anchor_idx, positive_idx, 
                                                                                                    current_loaded_scene, anchor_feature_points)
       
        # check if found enough valid feature points
        if len(valid_indices) < self.num_triplets:
            return None
        
        # get valid anchor scales 
        anchor_scales = anchor_scales[valid_indices]
        
        # get num_triplets feature point pairs
        random_valid_indices = np.random.permutation(len(valid_indices))
        random_valid_indices = random_valid_indices[:self.num_triplets]
        
        anchor_feature_points = anchor_feature_points[random_valid_indices, :]
        positive_feature_points = positive_feature_points[random_valid_indices, :]
        
        # get num_triplets valid anchor scales
        anchor_scales = anchor_scales[random_valid_indices]
             
        #######################################
        
        # detection on positive image for negative feature points
        #positive_detection, positive_scale_space = detection(positive_image_as_torch)
        positive_scale_space, _ = get_scalespace_with_gabor(positive_image_as_torch, num_levels=6, k_gauss=4, 
                                                            k_gabor=4, sigma_gauss=np.sqrt(2), sigma_gabor=np.sqrt(2),)
        
        
        # get positive scales of projected positive feature points
        ws = positive_feature_points[:, 0]  
        hs = positive_feature_points[:, 1] 
        
        positive_scales = torch.argmax(torch.abs(positive_scale_space.squeeze()[:, hs, ws]), dim=0)
        
        ######################

        # create parameters for padding and to crop images
        k = math.floor(self.patch_window / 2)
        l = math.ceil(self.patch_window / 2) 
        
        # add padding shift
        padding = l
        
        anchor_feature_points = anchor_feature_points + padding
        positive_feature_points = positive_feature_points + padding
        
        # create padding for scale spaces
        anchor_scale_space = F.pad(anchor_scale_space, (padding, padding, padding, padding), "constant", 0)
        positive_scale_space = F.pad(positive_scale_space, (padding, padding, padding, padding), "constant", 0)

        # create crops
        anchor_crops = torch.stack([anchor_scale_space.squeeze()[scale, h-k:h+l, w-k:w+l] for (w, h), scale in zip(anchor_feature_points, anchor_scales)]).unsqueeze(1)
        positive_crops = torch.stack([positive_scale_space.squeeze()[scale, h-k:h+l, w-k:w+l] for (w, h), scale in zip(positive_feature_points, positive_scales)]).unsqueeze(1)

        # time stamp 3
        time_stamp = f' START NEGATIVE MINING: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()

        # get negative_feature_points from anchor_feature_points
        negative_feature_points = anchor_detection[:, -3:] 
        possible_negatives_by_scale = []

        for scale in range(6):
            negative_boolean_mask = np.where(negative_feature_points[:, 0] == scale)[0]
            possible_negatives_by_scale.append(negative_feature_points[negative_boolean_mask, -2:] + padding)

        # get negative crops
        negative_crops = []
        
        for (w_p, h_p), scale in zip(anchor_feature_points, anchor_scales):

            # get possible negatives
            possible_negatives = possible_negatives_by_scale[scale]
    
            # sample negative feature point from possible negatives in same scale
            h_n, w_n = sample_negative_feature_point(possible_negatives, scale, anchor_scale_space, h_p, w_p, padding)
            
            # crop around a negative feature point and append
            negative_crops.append(anchor_scale_space.squeeze()[scale, h_n-k:h_n+l, w_n-k:w_n+l])
    
        negative_crops = torch.stack(negative_crops).unsqueeze(1)

        # time stamp 4
        time_stamp = f'END NEGATIVE MINING: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()
        
        # return inputs for CNN
        return anchor_crops, positive_crops, negative_crops  #negative_feature_points, positive_scale_space, positive_feature_points, positive_scales


# In[436]:


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(1, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward(self, x):
        return self._forward_impl(x)

def _resnet(arch, block, layers, pretrained, progress, **kwargs):
    model = ResNet(block, layers, **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model

def resnet18(pretrained=False, progress=True, **kwargs):
    r"""ResNet-18 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet18', BasicBlock, [2, 2, 2, 2], pretrained, progress,
                   **kwargs)


# In[437]:


# importing resnet and bringing down dimension from 1000 to 128
class FeatureDescriptor(torch.nn.Module):
    def __init__(self, backbone, out_features=128):
        super(FeatureDescriptor, self).__init__()
        self.backbone = backbone
        backbone_out_features = list(backbone.modules())[-1].out_features
        self.final_layer = torch.nn.Linear(in_features=backbone_out_features, out_features=out_features)
        
    def forward(self, x):
        return self.final_layer(self.backbone(x))


# In[438]:


model = FeatureDescriptor(resnet18())


# In[439]:


# get cpu or gpu device for training
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")


# In[440]:


# put model on GPU if possible
model = model.to(device)


# In[441]:


# Hyperparameters control center

# For dataset
num_triplets = args.num_triplets
num_image_pairs_per_scene = args.num_image_pairs_per_scene
patch_window = args.patch_window

# For training 
num_epochs = args.num_epochs
margin = args.margin
learning_rate = 0.001
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# For saving
save_checkpoints = args.save_checkpoints
log_tensorboard = args.log_tensorboard


# In[442]:


# generate train, validation and test set

# get random_seed
with open("/home/griesshaber/Bachelorarbeit/data/random_seed.txt", "r") as text_file:
    list_random_idx = [int(line) for line in text_file]
    random_idx = np.asarray(list_random_idx)

train_idx = random_idx[:150] # 150
val_idx = random_idx[150:160] # 150:170
test_idx = random_idx[160:]

num_image_pairs_per_scene_val_set = 5

# create scenes
train_scenes = sorted(np.array(scenes_file_names)[train_idx])
val_scenes = sorted(np.array(scenes_file_names)[val_idx])
test_scenes = sorted(np.array(scenes_file_names)[test_idx])

# create sets
train_set = MegaDepth(path_to_data=path_to_data,
                      scenes_file_names=train_scenes,
                      num_triplets=num_triplets,
                      num_image_pairs_per_scene=num_image_pairs_per_scene,
                      patch_window=patch_window,
                      transform=transforms.ToTensor())

val_set = MegaDepth(path_to_data=path_to_data,
                    scenes_file_names=val_scenes,
                    num_triplets=num_triplets,
                    num_image_pairs_per_scene=num_image_pairs_per_scene_val_set,
                    patch_window=patch_window,
                    transform=transforms.ToTensor())

test_set = MegaDepth(path_to_data=path_to_data,
                    scenes_file_names=test_scenes,
                    num_triplets=num_triplets,
                    num_image_pairs_per_scene=num_image_pairs_per_scene,
                    patch_window=patch_window,
                    transform=transforms.ToTensor())


# In[443]:


# generate data loaders
train_loader = DataLoader(dataset=train_set, batch_size=None, shuffle=True)
val_loader = DataLoader(dataset=val_set, batch_size=None, shuffle=False)
test_loader = DataLoader(dataset=test_set, batch_size=None, shuffle=False)


# In[444]:


# Defining triplet loss
def squared_euclid_dist(u, v):
    return ((u - v)**2).sum(dim=-1)

def triplet_loss(f_a, f_p, f_n, margin):
    threshold = margin + squared_euclid_dist(f_a, f_p) - squared_euclid_dist(f_a, f_n)
    return torch.relu(threshold).mean(dim=0)


# In[445]:


# create files for tensorboard
if log_tensorboard == True:
    writer = SummaryWriter(tensorboard_file)


# In[446]:


def train(train_loader, val_loader, model, loss_fn, optimizer, margin, num_epochs):
    
    length = len(train_loader)
    average_epoch_loss = []
    
    # set initial step of tensorboard
    train_step = 0
    val_step = 0
    
    for epoch in range(num_epochs):
        
        # initialize list with loss values
        loss_values = []
        
        print(f"Epoch {epoch+1}\n-------------------------------")
        
        # set up for training
        model.train()
    
        for batch_idx, triplet in enumerate(train_loader):
            
            

            # Check for stupid exceptions
            if triplet is None:
                continue
            else:
                triplet = torch.cat(triplet, dim=0)        
                triplet = triplet.to(device)
        
                # Compute feature descriptors
                feature_descriptors = model(triplet)
                n, d = feature_descriptors.shape
        
                f_a, f_p, f_n = feature_descriptors.view(3, n//3, d)

                # normalize vector to unit length 1
                f_a = F.normalize(f_a, p=2.0, dim=1)
                f_p = F.normalize(f_p, p=2.0, dim=1)
                f_n = F.normalize(f_n, p=2.0, dim=1)
        
                # compute loss function
                loss = triplet_loss(f_a, f_p, f_n, margin)

                # Backpropagation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step() # W = W - eta * \Nabla Loss
        
                # Tensorboard
                if log_tensorboard == True:
                    writer.add_scalar('Training Loss', loss, global_step=train_step)
                    train_step +=1
                
                # get loss item
                loss = loss.item()
                loss_values.append(loss)

                # every batch is one image-pair
                if batch_idx % 20 == 0:
                    print(f"loss: {round(loss, 2)}  [{batch_idx+1}/{length}]")
                    time_stamp = f'Time stamp at end of train batch {batch_idx}: {datetime.datetime.now()}'
                    open_track_file = open(track_file, "a")
                    open_track_file.write(f'{time_stamp}\n')
                    open_track_file.close()
                    
        # validation set
        model.eval()
        
        for batch_idx, triplet in enumerate(val_loader):
            
            # Check for stupid exceptions
            if triplet is None:
                continue
            else:
                triplet = torch.cat(triplet, dim=0)        
                triplet = triplet.to(device)
        
                # Compute feature descriptors
                feature_descriptors = model(triplet)
                n, d = feature_descriptors.shape
        
                f_a, f_p, f_n = feature_descriptors.view(3, n//3, d)

                # normalize vector to unit length 1
                f_a = F.normalize(f_a, p=2.0, dim=1)
                f_p = F.normalize(f_p, p=2.0, dim=1)
                f_n = F.normalize(f_n, p=2.0, dim=1)
        
                # compute loss function
                val_loss = triplet_loss(f_a, f_p, f_n, margin)
        
                # Tensorboard
                if log_tensorboard == True:
                    writer.add_scalar('Validation Loss', val_loss, global_step=val_step)
                    val_step +=1
                    
                # every batch is one image-pair
                if batch_idx % 20 == 0:
                    print(f'val_loss = {val_loss}')
                    time_stamp = f'Time stamp at end of val batch {batch_idx}: {datetime.datetime.now()} with current val_loss {val_loss}'
                    open_track_file = open(track_file, "a")
                    open_track_file.write(f'{time_stamp}\n')
                    open_track_file.close()
        ################################
                
        # compute average loss in epoch
        current_average_epoch_loss = statistics.mean(loss_values)
        average_epoch_loss.append(current_average_epoch_loss)
                    
        time_stamp = f'Time stamp at end of epoch {epoch}: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()
        print(time_stamp)

        # Save model parameters after training
        if save_checkpoints == True:
            now = datetime.datetime.now()
            model_checkpoints_file = f'/home/griesshaber/Bachelorarbeit/runs/MegaDepth/checkpoints/full_pipeline_50_fixed_final/{now.hour}.{now.minute}.{now.second}_{now.day}.{now.month}.{now.year}.pth.tar'
            torch.save(model.state_dict(), model_checkpoints_file)
            model_saved_to = f'Model was saved to file: {model_checkpoints_file}'
            open_track_file = open(track_file, "a")
            open_track_file.write(f'{model_saved_to}\n')
            open_track_file.close()
            print(model_saved_to)

            print(f"\n-------------------------------")
    
    return average_epoch_loss
            


# In[447]:


# Train model

# Time of training start
training_code_start = f'Training start at: {datetime.datetime.now()}'
open_track_file = open(track_file, "a")
open_track_file.write(f'{training_code_start}\n')
open_track_file.close()
print(training_code_start)

# Call training
average_epoch_loss = train(train_loader, val_loader, model, triplet_loss, optimizer, margin, num_epochs)
    
# Time of training end
training_code_end = f'Training end at: {datetime.datetime.now()}'
open_track_file = open(track_file, "a")
open_track_file.write(f'{training_code_end}\n')
open_track_file.close()
print(training_code_end)

# End of training
print("Done! Training completed.")


# In[448]:


plt.plot(average_epoch_loss)
plt.savefig('loss.png')


