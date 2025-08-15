#!/usr/bin/env python
# coding: utf-8

# In[8]:


import os
from os import path as osp
import numpy as np
from numpy import asarray
from numpy import savez_compressed


# In[9]:


# Slurm information
SLURM_JOB_ID = os.environ['SLURM_JOB_ID']
#SLURM_JOB_ID = "SLURM_JOB_ID" # delete if run in slurm


# In[10]:


working_directory = "/home/griesshaber/Bachelorarbeit"

path_to_actual_data = "/home/griesshaber/Bachelorarbeit/data/MegaDepth/data"
path_to_slurm_data = f'/scratch/{SLURM_JOB_ID}/data'

scene_info_path = osp.join(path_to_slurm_data, "scene_info")
scene_info_additional_path = osp.join(path_to_actual_data, "scene_info_additional")


# In[11]:


print(os.getcwd())
print(working_directory)
print(path_to_actual_data)
print(path_to_slurm_data)
print(scene_info_path)
print(scene_info_additional_path)


# In[12]:


scenes_file_names = os.listdir(scene_info_path)
scenes_file_names = scenes_file_names
print(scenes_file_names)


# In[13]:


def load_scene(scene_info_path, scene_file_name):
    path_to_scene = osp.join(scene_info_path, scene_file_name)
    current_loaded_scene = np.load(path_to_scene, allow_pickle = True)
    return current_loaded_scene


# In[14]:


# Get scene key XXXX from scene_file_name XXXX.0.npz
def get_scene_key(scene_file_name):
    _, scene_name = osp.split(scene_file_name)
    return scene_name[:4]


# In[15]:


# Load additional scene information of a specific scene.
def load_scene_additional(scene_info_path_additional, scene_file_name): 
    return np.load(osp.join(scene_info_path_additional, scene_file_name), allow_pickle = True)


# In[66]:


# Generate dictionary with all loaded scenes
dict_all_loaded_scenes = {get_scene_key(scene_file_name): load_scene(scene_info_path, scene_file_name) for scene_file_name in scenes_file_names}


# In[64]:


# Are there pictures that overlap with themselves?
for scene_key in dict_all_loaded_scenes:
    
    # Load scene and all image paths
    current_loaded_scene = load_scene(scene_info_path, scene_key + '.0.npz')
    #all_image_paths_of_current_scene = current_loaded_scene['image_paths']
    
    # Get valid indices of current scene
    for idx in range(len(current_loaded_scene['image_paths'])):
        
        if current_loaded_scene['overlap_matrix'][idx][idx] > 0:
            print(f'Vital error at scene: {scene_key} and image: {idx}')

print('Everything is fine. There are no images that have overlap with itself.')


# In[65]:


# Compute overlap and valid indices simultaneously

for scene_key in dict_all_loaded_scenes:
    
    # Create empty dictionary for current scene
    overlap_current_scene = {}
    
    # Load scene and all image paths
    current_loaded_scene = load_scene(scene_info_path, scene_key + '.0.npz')
    all_image_paths_of_current_scene = current_loaded_scene['image_paths']
         
    # Get valid indices of current scene. Check if image path not None and overlap with other images
    valid_indices = np.array([idx for idx, img_path in enumerate(all_image_paths_of_current_scene) if (img_path is not None and np.any(current_loaded_scene['overlap_matrix'][idx] >= 0.5))])

    for valid_idx in valid_indices:
        overlap = np.where(current_loaded_scene['overlap_matrix'][valid_idx] >= 0.5)[0] # hier kommen nur valid_indices raus
        overlap_current_scene[valid_idx] = overlap
            
    # Save in following path    
    save_in_file = osp.join(scene_info_additional_path, scene_key + '.0.npz')

    # Create new npz file
    np.savez(save_in_file, valid_indices = valid_indices, overlap = overlap_current_scene) 

print('It seems to work.')