#!/usr/bin/env python
# coding: utf-8

# In[76]:

import statistics
from matplotlib import pyplot as plt

import os
from os import path as osp
import random
import math
import numpy as np
import utils_MegaDepth as utils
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


# In[79]:


# Parsing arguments
parser = argparse.ArgumentParser(description='train_feature_descriptor')

parser.add_argument('num_triplets', metavar='num_triplets', type=int, help='enter num_triplets/batch_size')
parser.add_argument('num_image_pairs_per_scene', metavar='num_image_pairs_per_scene', type=int, help='enter num_image_pairs_per_scene')
parser.add_argument('patch_window', metavar='patch_window', type=int, help='enter patch_window')
parser.add_argument('num_train_scenes', metavar='num_train_scenes', type=int, help='enter num_train_scenes')
parser.add_argument('num_epochs', metavar='num_epochs', type=int, help='enter num_epochs')
parser.add_argument('margin', metavar='margin', type=int, help='enter margin for triplet loss')
parser.add_argument('save_checkpoints', metavar='save_checkpoints', type=bool, help='enter boolean if save model.parameters')
parser.add_argument('log_tensorboard', metavar='log_tensorboard', type=bool, help='enter boolean if save to tensorboard')

args = parser.parse_args()


# In[60]:


# Slurm information
SLURM_JOB_ID = os.environ['SLURM_JOB_ID']
#SLURM_JOB_ID = "SLURM_JOB_ID" # delete if run in slurm


# In[61]:


# Paths
working_directory = "/home/griesshaber/Bachelorarbeit"

path_to_slurm_data = f'/scratch/{SLURM_JOB_ID}/MegaDepth'
path_to_actual_data = path_to_slurm_data

scene_info_path = osp.join(path_to_slurm_data, "scene_info")
scene_info_additional_path = osp.join(path_to_slurm_data, "scene_info_additional")

# Tensorboard
tensorboard_file = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/tensorboard/resnet_model_1.0_hard_triplets'

# Tracking training progress file
track_file = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/tracking_live/resnet_model_1.0_hard_triplets/tracking_live_file.txt'

# Listing file names in scenes_info folder. List all npz-file-names in array.
scenes_file_names = sorted(os.listdir(scene_info_path))


# In[62]:


# Track beginning of code
main_code_start = f'Main code start at: {datetime.datetime.now()}'
open_track_file = open(track_file, "w")
open_track_file.write(f'{main_code_start}\n')
open_track_file.close()
print(main_code_start)


# In[63]:


# Check for scenes with not valid indices
for i, scene_file_name in enumerate(scenes_file_names):
    length = len(np.load(osp.join(scene_info_additional_path, scene_file_name), allow_pickle=True)['valid_indices'])
    if length == 0:
        print(f'The scene with index {i} has no valid indices and therefore no images that can be used.')


# In[64]:


# Remove scenes with no valid indices, i.e. no images
print(f'Currently there are {len(scenes_file_names)} to be considered.')
if len(scenes_file_names) == 192:
    del scenes_file_names[75]
    del scenes_file_names[11]
    print(f'After deleting scene 75 & 11 with no valid images / exception there remain {len(scenes_file_names)} scenes.')


# In[65]:


# importing resnet and bringing down dimension from 1000 to 128
class FeatureDescriptor(torch.nn.Module):
    def __init__(self, backbone, out_features=128):
        super(FeatureDescriptor, self).__init__()
        self.backbone = backbone
        backbone_out_features = list(backbone.modules())[-1].out_features
        self.final_layer = torch.nn.Linear(in_features=backbone_out_features, out_features=out_features)
        
    def forward(self, x):
        return self.final_layer(self.backbone(x))


# In[66]:
# Create model
model = FeatureDescriptor(resnet18())

# Get cpu or gpu device for training
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")


# In[67]:

# Put model on GPU if possible
model = model.to(device)

# pre-trained model
# load trained model
resnet_1 = '/home/griesshaber/Bachelorarbeit/runs/MegaDepth/checkpoints/resnet_model_1.0/22.23.23_16.9.2022.pth.tar'
checkpoint = torch.load(resnet_1)
model.load_state_dict(checkpoint)

# Time of training start
model_loaded_check = f'Trained model was loaded at: {datetime.datetime.now()}'
open_track_file = open(track_file, "a")
open_track_file.write(f'{model_loaded_check}\n')
open_track_file.close()


# In[68]:
def sample_negative_scene_idx(scene_idx, scenes_file_names):
    negative_scene_idx = np.random.choice(len(scenes_file_names))
    if negative_scene_idx == scene_idx:
        return sample_negative_scene_idx(scene_idx, scenes_file_names)
    return negative_scene_idx

def sample_negative_points(negative_image_path):
    # get negative image dimensions
    negative_image_width, negative_image_height = utils.get_image_dimensions(negative_image_path)
    
    # sample negative points
    negative_us = np.random.randint(0, negative_image_width, size=num_triplets)
    negative_vs = np.random.randint(0, negative_image_height, size=num_triplets)
    
    # return valid negative_points
    all_valid_negative_points = np.transpose(np.vstack((negative_us, negative_vs)))
    
    return all_valid_negative_points


# Custom dataset for my data set
class MegaDepth(Dataset):
    
    def __init__(self, working_directory, path_to_data, scenes_file_names, num_triplets, num_image_pairs_per_scene, patch_window, transform=None):
        
        # load arguments
        self.working_directory = working_directory
        self.path_to_data = path_to_data
        self.scenes_file_names = scenes_file_names
        self.num_triplets = num_triplets
        self.num_image_pairs_per_scene = num_image_pairs_per_scene
        self.patch_window = patch_window
        self.transform = transform
        
        # create paths to scene_info and scene_info_additional
        self.scene_info_path = osp.join(self.path_to_data, 'scene_info')
        self.scene_info_additional_path = osp.join(self.path_to_data, 'scene_info_additional')
        
        # load all scene_info npz files
        self.dict_all_loaded_scenes = {utils.get_scene_key(scene_file_name): utils.load_scene(self.scene_info_path, scene_file_name) for scene_file_name in self.scenes_file_names}
        
        # load all scene_info_additional npz files
        self.additional_info = {utils.get_scene_key(scene_file_name): utils.load_scene_additional(self.scene_info_additional_path, scene_file_name) for scene_file_name in self.scenes_file_names}       

        # compute length of data set depending on num_image_pairs_per_scene
        self.length = len(scenes_file_names) * self.num_image_pairs_per_scene

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        
        # idx refers to which scene?
        scene_idx = idx // self.num_image_pairs_per_scene
    
        # get information of current scene
        current_scene_file_name = self.scenes_file_names[scene_idx] 
        current_scene_key = utils.get_scene_key(current_scene_file_name)
        current_loaded_scene = self.dict_all_loaded_scenes[current_scene_key]
        
        # sample anchor_idx
        anchor_idx = np.random.choice(self.additional_info[current_scene_key]['valid_indices'])
        
        # sample positive_idx
        overlap_idx = self.additional_info[current_scene_key]['overlap'].tolist()[anchor_idx]
        positive_idx = np.random.choice(overlap_idx)

        # get anchor image
        anchor_image_path = osp.join(self.path_to_data, current_loaded_scene['image_paths'][anchor_idx])
        anchor_image = Image.open(anchor_image_path)
        
        # get positive image
        positive_image_path = osp.join(self.path_to_data, current_loaded_scene['image_paths'][positive_idx])
        positive_image = Image.open(positive_image_path)
        
        # sample negative image
        negative_scene_idx = sample_negative_scene_idx(scene_idx, self.scenes_file_names)
        negative_scene_file_name = self.scenes_file_names[negative_scene_idx] 
        negative_scene_key = utils.get_scene_key(negative_scene_file_name)
        negative_loaded_scene = self.dict_all_loaded_scenes[negative_scene_key]
        negative_idx = np.random.choice(self.additional_info[negative_scene_key]['valid_indices'])
        
        negative_image_path = osp.join(self.path_to_data, negative_loaded_scene['image_paths'][negative_idx])
        negative_image = Image.open(negative_image_path)
        
        # Transform to tensor, which normalizes images
        if self.transform:
            anchor_image = self.transform(anchor_image)
            positive_image = self.transform(positive_image)
            negative_image = self.transform(negative_image)
        
        # sample anchor_points and positive_points
        anchor_points, positive_points, counter = utils.sample_corresponding_points(self.path_to_data, anchor_image_path, anchor_idx, 
                                                                           positive_image_path, positive_idx, self.num_triplets, current_loaded_scene)
                                                                            
        if counter > 10:
            return None
        
        # sample negative_points
        negative_points = sample_negative_points(negative_image_path)
        
        # create parameters for padding and to crop images
        k = math.floor(self.patch_window / 2)
        l = math.ceil(self.patch_window / 2)
    
        # adding padding shift to anchor_points, positive_points and negative_points
        padding = l

        anchor_points = torch.from_numpy(anchor_points) + padding
        positive_points = torch.from_numpy(positive_points) + padding
        negative_points = torch.from_numpy(negative_points) + padding

        # create padding for images
        anchor_image = F.pad(anchor_image, (padding, padding, padding, padding), "constant", 0)
        positive_image = F.pad(positive_image, (padding, padding, padding, padding), "constant", 0)
        negative_image = F.pad(negative_image, (padding, padding, padding, padding), "constant", 0)

        
        # create crops
        anchor_crops = torch.stack([anchor_image[:, j-k:j+l, i-k:i+l] for i, j in anchor_points], dim=0)
        positive_crops = torch.stack([positive_image[:, j-k:j+l, i-k:i+l] for i, j in positive_points], dim=0)
        negative_crops = torch.stack([negative_image[:, j-k:j+l, i-k:i+l] for i, j in negative_points], dim=0)

        return anchor_crops, positive_crops, negative_crops


# In[ ]:


# Hyperparameters control center

# For dataset
num_triplets = args.num_triplets
num_image_pairs_per_scene = args.num_image_pairs_per_scene
patch_window = args.patch_window
num_train_scenes = args.num_train_scenes #150 # in total there are 191 scenes

# For training 
num_epochs = args.num_epochs
margin = args.margin
learning_rate = 0.0001
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# For saving
save_checkpoints = args.save_checkpoints
log_tensorboard = args.log_tensorboard


# In[70]:

# Generating train and test set
split = num_train_scenes # in total there are 191 scenes

# get random_seed
with open("/home/griesshaber/Bachelorarbeit/data/random_seed.txt", "r") as text_file:
    list_random_idx = [int(line) for line in text_file]
    random_idx = np.asarray(list_random_idx)

train_idx = random_idx[:split]
val_idx = random_idx[split:160] # 150:160
test_idx = random_idx[160:]

train_scenes = sorted(np.array(scenes_file_names)[train_idx])
val_scenes = sorted(np.array(scenes_file_names)[val_idx])
test_scenes = sorted(np.array(scenes_file_names)[test_idx])

train_set = MegaDepth(working_directory=working_directory, 
                      path_to_data=path_to_actual_data, 
                      scenes_file_names=train_scenes, 
                      num_triplets=num_triplets, 
                      num_image_pairs_per_scene=num_image_pairs_per_scene,
                      patch_window=patch_window,
                      transform=transforms.ToTensor())

val_set = MegaDepth(working_directory=working_directory, 
                    path_to_data=path_to_actual_data, 
                    scenes_file_names=val_scenes, 
                    num_triplets=num_triplets, 
                    num_image_pairs_per_scene=num_image_pairs_per_scene,
                    patch_window=patch_window,
                    transform=transforms.ToTensor())

test_set = MegaDepth(working_directory=working_directory, 
                      path_to_data=path_to_actual_data, 
                      scenes_file_names=test_scenes, 
                      num_triplets=num_triplets, 
                      num_image_pairs_per_scene=num_image_pairs_per_scene,
                      patch_window=patch_window,
                      transform=transforms.ToTensor())


# In[71]:


# Generating data loaders
train_loader = DataLoader(dataset=train_set, batch_size=None, shuffle=True)
val_loader = DataLoader(dataset=val_set, batch_size=None, shuffle=False)
test_loader = DataLoader(dataset=test_set, batch_size=None, shuffle=False)


# In[72]:


# Defining triplet loss
def squared_euclid_dist(u, v):
    return ((u - v)**2).sum(dim=-1)

def triplet_loss(f_a, f_p, f_n, margin):
    threshold = margin + squared_euclid_dist(f_a, f_p) - squared_euclid_dist(f_a, f_n)
    return torch.relu(threshold).mean(dim=0)


# In[73]:


# Create files for tensorboard
if log_tensorboard == True:
    writer = SummaryWriter(tensorboard_file)


# In[74]:

def train(train_loader, val_loader, model, loss_fn, optimizer, margin, num_epochs):
    
    length = len(train_loader)
    
    # set initial step of tensorboard
    train_step = 0
    val_step = 0
    
    for epoch in range(num_epochs):
        
        # print epoch start
        print(f"Epoch {epoch+1}\n-------------------------------")
        
        # set up model for training
        model.train()
        
        # train model with train_loader
        for batch_idx, triplet in enumerate(train_loader):
            
            # if triplet is None
            if triplet is None:
                continue
            else:
                # if triplet contains valid patches
                triplet = torch.cat(triplet, dim=0)        
                triplet = triplet.to(device)
        
                # compute feature descriptors with CNN
                feature_descriptors = model(triplet)
                n, d = feature_descriptors.shape
        
                # bring compute feature descriptors in better shape
                f_a, f_p, f_n = feature_descriptors.view(3, n//3, d)

                # normalize vector to unit length 1
                f_a = F.normalize(f_a, p=2.0, dim=1)
                f_p = F.normalize(f_p, p=2.0, dim=1)
                f_n = F.normalize(f_n, p=2.0, dim=1)
                 
                if epoch >= 2:
                    
                    # online hard-negative mining
                    distance_matrix_f_a_to_f_n = torch.cdist(f_a, f_n, p=2.0)
                    min_indices = torch.argmin(distance_matrix_f_a_to_f_n, dim=1)
                    hard_negatives = f_n[min_indices, :]
                    
                    # compute loss function
                    loss = triplet_loss(f_a, f_p, hard_negatives, margin)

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

                    # every batch is one image-pair
                    if batch_idx % 20 == 0:
                        print(f"loss: {round(loss, 2)}  [{batch_idx+1}/{length}]")
                        time_stamp = f'Time stamp at end of train batch {batch_idx}: {datetime.datetime.now()}'
                        open_track_file = open(track_file, "a")
                        open_track_file.write(f'{time_stamp}\n')
                        open_track_file.close()
                else:
                    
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

                    # every batch is one image-pair
                    if batch_idx % 20 == 0:
                        print(f"loss: {round(loss, 2)}  [{batch_idx+1}/{length}]")
                        time_stamp = f'Time stamp at end of train batch {batch_idx}: {datetime.datetime.now()}'
                        open_track_file = open(track_file, "a")
                        open_track_file.write(f'{time_stamp}\n')
                        open_track_file.close()
 
        # set model up for validation set
        model.eval() 
    
        # evaluate model on validation set
        for batch_idx, triplet in enumerate(val_loader): 
        
            # if triplet is None
                if triplet is None:
                    continue
                else:
                    # if triplet contains valid patches
                    triplet = torch.cat(triplet, dim=0)        
                    triplet = triplet.to(device)
        
                    # compute feature descriptors with CNN
                    feature_descriptors = model(triplet)
                    n, d = feature_descriptors.shape
        
                    # bring compute feature descriptors in better shape
                    f_a, f_p, f_n = feature_descriptors.view(3, n//3, d)

                    # normalize vector to unit length 1
                    f_a = F.normalize(f_a, p=2.0, dim=1)
                    f_p = F.normalize(f_p, p=2.0, dim=1)
                    f_n = F.normalize(f_n, p=2.0, dim=1)
                 
                    if epoch >= 2:
                    
                        # online hard-negative mining
                        distance_matrix_f_a_to_f_n = torch.cdist(f_a, f_n, p=2.0)
                        min_indices = torch.argmin(distance_matrix_f_a_to_f_n, dim=1)
                        hard_negatives = f_n[min_indices, :]
                    
                        # compute loss function
                        val_loss = triplet_loss(f_a, f_p, hard_negatives, margin)
                    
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

                    else:
                    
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

        time_stamp = f'Time stamp at end of epoch {epoch}: {datetime.datetime.now()}'
        open_track_file = open(track_file, "a")
        open_track_file.write(f'{time_stamp}\n')
        open_track_file.close()
        print(time_stamp)

        print(f"\n-------------------------------")

        # Save model at end of epoch
        # Save model parameters at the end
        if save_checkpoints == True:
            now = datetime.datetime.now()
            model_checkpoints_file = f'/home/griesshaber/Bachelorarbeit/runs/MegaDepth/checkpoints/resnet_model_1.0_hard_triplets/{now.hour}.{now.minute}.{now.second}_{now.day}.{now.month}.{now.year}.pth.tar'
            torch.save(model.state_dict(), model_checkpoints_file)
            model_saved_to = f'Model was saved to file: {model_checkpoints_file}'
            open_track_file = open(track_file, "a")
            open_track_file.write(f'{model_saved_to}\n')
            open_track_file.close()
            print(model_saved_to)

        print(f"\n-------------------------------")





# In[75]:


# Train model

# Time of training start
training_code_start = f'Training start at: {datetime.datetime.now()}'
open_track_file = open(track_file, "a")
open_track_file.write(f'{training_code_start}\n')
open_track_file.close()
print(training_code_start)

# Training start
train(train_loader, val_loader, model, triplet_loss, optimizer, margin, num_epochs)
    
# Time of training end
training_code_end = f'Training end at: {datetime.datetime.now()}'
open_track_file = open(track_file, "a")
open_track_file.write(f'{training_code_end}\n')
open_track_file.close()
print(training_code_end)

# End of training
print("Done! Training completed.")