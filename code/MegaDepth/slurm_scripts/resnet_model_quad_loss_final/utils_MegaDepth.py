#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
from os import path as osp
from matplotlib import pyplot as plt
import numpy as np
import h5py
import random
from PIL import Image, ImageDraw


# In[ ]:

track_file = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/tracking_live/resnet_model_1.0/tracking_live_file.txt'




# In[4]:


# Functions to load npz file in scene_info and scene_info_additional folder


# In[5]:


# Load scene information of a specific scene.
def load_scene(scene_info_path, scene_file_name):
    return np.load(osp.join(scene_info_path, scene_file_name), allow_pickle = True)


# In[6]:


# Load additional scene information of a specific scene.
def load_scene_additional(scene_info_additional_path, scene_file_name): 
    return np.load(osp.join(scene_info_additional_path, scene_file_name), allow_pickle = True)


# In[7]:


# Get scene key XXXX from scene_file_name XXXX.0.npz
def get_scene_key(scene_file_name):
    _, scene_name = osp.split(scene_file_name)
    return scene_name[:4]


# In[ ]:





# In[10]:


# Functions for sampling anchor and positive image and projecting random anchor point to positive point


# In[11]:


def sample_negative_points(negative_image_path, positive_points, num_triplets):
    # get negative image dimensions
    negative_image_width, negative_image_height = get_image_dimensions(negative_image_path)
    
    # intialize negative points
    all_valid_negative_us = np.empty(num_triplets)
    all_valid_negative_vs = np.empty(num_triplets)
    
    # local neighbourhoud
    K = 6
    
    # initialize boolean list if I found a valid negative pixel
    all_valid_indices = np.full(num_triplets, False)
    
    while all_valid_indices.sum() < num_triplets:
        # get positive points
        positive_us = positive_points[:, 0]
        positive_vs = positive_points[:, 1]
        
        # sample negative points
        negative_us = np.random.randint(0, negative_image_width, size=num_triplets)
        negative_vs = np.random.randint(0, negative_image_height, size=num_triplets)
        
        # valid indices
        valid_negative_indices = ((positive_us != negative_us) | (positive_vs != negative_vs)) & ((abs(positive_us - negative_us) > K) | (abs(positive_vs - negative_vs > K)))

        # put valid negative points to all_valids
        all_valid_negative_us[valid_negative_indices] = negative_us[valid_negative_indices]
        all_valid_negative_vs[valid_negative_indices] = negative_vs[valid_negative_indices]

        # add counter
        all_valid_indices = valid_negative_indices | all_valid_indices
        
    # return valid negative_points
    all_valid_negative_points = np.transpose(np.vstack((negative_us, negative_vs)))
    
    return all_valid_negative_points


# In[12]:


# Function to load depth map
def get_depth_map(depth_path):
    with h5py.File(depth_path, 'r') as hdf: 
        ls = list(hdf.keys())
        data = hdf.get('depth')
        depth_map = np.array(data)
    
    return depth_map


# In[13]:


def get_image_dimensions(image_path):
    width, height = Image.open(image_path).size
    return width, height


# In[14]:


def highlight_points_in_image(path_to_data, current_loaded_scene, img_idx, pixels_as_array):
    
    # Draw image
    image_path = osp.join(path_to_data, current_loaded_scene['image_paths'][img_idx])
    image = Image.open(image_path)
    draws = ImageDraw.Draw(image)
    
    for idx in range(pixels_as_array.shape[0]):
        color = 'red'
        u = pixels_as_array[idx][0]
        v = pixels_as_array[idx][1]
        draws.ellipse([(u-10, v-10), (u+10, v+10)], fill=None, outline=color, width=5)
        
    return image


# In[15]:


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


# In[16]:


def sample_corresponding_points(path_to_data, anchor_image_path, anchor_idx, 
                                positive_image_path, positive_idx, num_triplets, current_loaded_scene):
    
    # Get depth map of anchor
    anchor_depth_path = osp.join(path_to_data, current_loaded_scene['depth_paths'][anchor_idx])
    anchor_depth_map = get_depth_map(anchor_depth_path)
    
    # Get depth map of positive
    positive_depth_path = osp.join(path_to_data, current_loaded_scene['depth_paths'][positive_idx])
    positive_depth_map = get_depth_map(positive_depth_path)
    
    # Create boolean mask for valid anchor points, i.e. with depth inside anchor dimensions
    anchor_boolean_mask = np.ma.make_mask(anchor_depth_map)
    anchor_indices_tuple = np.where(anchor_boolean_mask)
    
    #valid_anchor_d_points = anchor_boolean_mask.sum() / (anchor_depth_map.shape[0]*anchor_depth_map.shape[1])
    #print(f'Valid anchor points with depth: {valid_anchor_d_points}')
    
    # Determine expected value of num_pairs to find enough valid projections
        # Valid = projection inside positive image & point has depth & not an occlusion
    current_overlap = current_loaded_scene['overlap_matrix'][anchor_idx][positive_idx]
    depth_points_in_positive = np.ma.make_mask(positive_depth_map).sum() / (positive_depth_map.shape[0]*positive_depth_map.shape[1])
    
    #print(f'Current_overlap: {current_overlap}')
    #print(f'Valid positive points with depth: {depth_points_in_positive}')
    
    num_pairs = round(num_triplets / (2 * current_overlap * depth_points_in_positive))

    # Create empty arrays to store the valid pixels later on
    all_valid_anchor_points = np.array([[], []])
    all_valid_positive_points = np.array([[], []])
    
    # Add counter to check
    counter = 1

    # While-loop: loops while not enough valid pixels are found
    while (all_valid_anchor_points.shape[1] < num_triplets):

        # Sample random anchor_points from anchor_indices
        anchor_indices_sample = np.random.choice(range(len(anchor_indices_tuple[0])), size=num_pairs, replace=False) #True
        # oben nach oben schieben, auf allen meinen Punkten eine Reihenfolge bieten, random.permutation
        
        anchor_us = anchor_indices_tuple[1][anchor_indices_sample]
        anchor_vs = anchor_indices_tuple[0][anchor_indices_sample]
    
        anchor_points_depth = anchor_depth_map[anchor_vs, anchor_us]
        anchor_points = np.stack((anchor_us, anchor_vs)) # 2 X num_pairs

        # Project anchor_points to positive_points (already rounded)
        positive_points, positive_intrinsics, output_camera_depth_positive = project_anchor_points_to_positive_points(anchor_points, anchor_points_depth, anchor_idx, 
                                                                                                                  positive_idx, num_pairs, current_loaded_scene)
        # Get real depths of all positive_points
        positive_points_depth = np.zeros(num_pairs)
        
        # replace second loop
        us = positive_points[0]
        vs = positive_points[1]
        h, w = positive_depth_map.shape
        
        # boolean if point lies in image
        in_image = (0 <= us) & (us < w) & (0 <= vs) & (vs < h)
        
        # get depths if point lies in image
        positive_points_depth[in_image] = positive_depth_map[vs[in_image], us[in_image]]
        
        # Project positive_points back to check for occlusios
        # Convert positive point to homogeneous pixels
        positive_points_homogeneous = np.vstack([positive_points, np.ones(num_pairs)])

        # Homogeneous coordinates to positive camera
        positive_camera = np.dot(np.linalg.inv(positive_intrinsics), positive_points_homogeneous)

        # Adjust positive camera with depth and convert to 4D homogeneous coordinates for world coordinates
        positive_camera_depth = positive_camera * positive_points_depth
        output_camera_depth_positive = output_camera_depth_positive[:-1,:]
        
        # Compute euclidean distance of positive_camera_depth
        real_depths = np.sqrt(np.square(positive_camera_depth).sum(axis=0))
    
        # Check with projected depths
        projected_depths = np.sqrt(np.square(output_camera_depth_positive).sum(axis=0))
        
        # Occlusions? --> Generate boolean mask to get points
        thresholds = abs(real_depths - projected_depths) / projected_depths
        valid_points_indices = np.where(thresholds < 0.02)[0]
        
        # Valid anchor points
        valid_anchor_points = anchor_points[:, valid_points_indices]
        valid_positive_points = positive_points[:, valid_points_indices]
        
        # Append valid anchor and positive pixels
        all_valid_anchor_points = np.concatenate((all_valid_anchor_points, valid_anchor_points), axis=1)
        all_valid_positive_points = np.concatenate((all_valid_positive_points, valid_positive_points), axis=1)

        # error
        #open_track_file = open(track_file, "a")
        #open_track_file.write(f'Counter = {counter}. Anchor shape = {all_valid_anchor_points.shape}. Valid anchor depth points: {anchor_boolean_mask.sum()}. Current overlap: {current_overlap}. Valid depth points in positive: {np.ma.make_mask(positive_depth_map).sum()}. Positive shape: {all_valid_positive_points.shape} \n')
        #open_track_file.close()
        # Print error to file
        if counter > 10:
            open_track_file = open(track_file, "a")
            open_track_file.write(f'Counter = {counter}. Anchor image path {anchor_image_path}. Positive image path {positive_image_path}. \n')
            open_track_file.close()
            break

        counter += 1
        
    # Only output as many pixel as I need
    all_valid_anchor_points = np.transpose(all_valid_anchor_points[:, :num_triplets].astype(int))
    all_valid_positive_points = np.transpose(all_valid_positive_points[:, :num_triplets].astype(int))
    
    # Return the valid pixels
    return all_valid_anchor_points, all_valid_positive_points, counter

