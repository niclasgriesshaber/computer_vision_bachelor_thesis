import numpy as np
import zarr

import torch
from torch.nn import functional as F

from matplotlib import pyplot as plt


def get_gauss_filter(sigma=0, k=1):
    """Returns a gaussian filter mask."""
    if sigma == 0:
        mask = torch.ones(shape=(1,1), dtype=np.float32)
    else:
        gauss = lambda x: torch.exp(-0.5 * x / sigma**2)
        w = 2 * k + 1
        coords = torch.arange(-k, k+1).view(w,1)**2
        mask = gauss(coords + coords.T)
        mask = mask / torch.sum(mask)
    return mask.view(1, 1, w, w)

def get_gabor_bank(sigma=2, k=2, num_directions=8, normalize=True):
    w = 2 * k + 1
    coords = torch.arange(-k, k+1)
    grid = torch.cartesian_prod(coords, coords).to(torch.float32)
    bell = torch.exp(-0.5 * (grid**2).sum(dim=-1) / sigma**2).view(1, 1, w**2)
    
    psis = torch.tensor([0, torch.pi/2]).view(2, 1, 1)
    thetas = torch.linspace(0, torch.pi, num_directions+1)[:-1]
    sin_thetas = torch.sin(thetas)
    cos_thetas = torch.cos(thetas)
    rotations = torch.stack([cos_thetas, sin_thetas, -sin_thetas, cos_thetas], dim=1).view(1, num_directions, 2, 2)
    grids = grid @ rotations
    masks = bell * torch.cos(np.pi / sigma * grids[:,:,:,1] + psis)
    masks = (masks - masks.mean(dim=-1, keepdims=True)) / masks.std(dim=-1, keepdims=True)
    return masks.view(2*num_directions, 1, w, w)


class MSR:
    """Multi Scale Representation"""
    def __init__(self, features, orig_h, orig_w, preserve_gauss, patch_size):
        
        self.features = features
        self.orig_h, self.orig_w = orig_h, orig_w
        self.preserve_gauss = preserve_gauss
        
        self._set_idx_chs()
        self.set_patch_size(patch_size)
        
    @classmethod
    def from_image(cls, image, gauss_filter, gabor_bank, num_levels, preserve_gauss=True, patch_size=None, detector=None):
        def get_k(x):
            sh = x.shape
            assert sh[-1] == sh[-2]
            return sh[-1] // 2
        
        def permute(img, dilation=2, dilation_max=2):
            a, b, h, w = img.shape
            # pad img
            mod_h = h % dilation_max
            mod_w = w % dilation_max
            delta_h = dilation_max - mod_h if mod_h > 0 else 0
            delta_w = dilation_max - mod_w if mod_w > 0 else 0
            img = F.pad(img, (0, delta_w, 0, delta_h))
            
            # update shape and permute
            a, b, h, w = img.shape
            img = img.view(a, b, h//dilation, dilation, w//dilation, dilation)
            img = img.permute(0,1,3,2,5,4).reshape(a, b, h, w)
            return img
        
        k_gauss = get_k(gauss_filter)
        k_gabor = get_k(gabor_bank)
        
        filtered_images = []
        h, w = image.shape[-2:]
        gauss_in = image.view(-1, 1, h, w)
        dilations = 2**np.arange(num_levels)
        for dilation in dilations:            
            gabor = torch.conv2d(
                gauss_in,
                weight=gabor_bank,
                padding=k_gabor*dilation,
                dilation=dilation,
            )
            gauss_out = torch.conv2d(
                gauss_in,
                weight=gauss_filter,
                padding=k_gauss*dilation,
                dilation=dilation,
            )
            laplace = gauss_in - gauss_out
            filtered_image = [gabor, laplace]
            
            if preserve_gauss:
                filtered_image.append(gauss_in)
                
            filtered_images.append(
                permute(
                    torch.cat(filtered_image, dim=1),
                    dilation=dilation,
                    dilation_max=dilations[-1],
                )
            )
            gauss_in = gauss_out
        
        return cls(
            features=torch.stack(filtered_images, dim=1),
            orig_h=h,
            orig_w=w,
            preserve_gauss=preserve_gauss,
            patch_size=patch_size,
        )
    
    @classmethod
    def load(cls, filepath, patch_size=None):
        
        with zarr.open(filepath, mode='r') as root:
            features = root['/features']
            msr = cls(
                features = features,
                preserve_gauss=features.attrs['preserve_gauss'],
                orig_h=features.attrs['orig_h'],
                orig_w=features.attrs['orig_w'],
                patch_size=patch_size,
            )
        
        return msr
        
    def save(self, filepath):
        h, w = self.sub_shapes.view(2,-1)[:,-1]
        with zarr.open(filepath, mode='w') as root:
            features = root.zeros(
                'features',
                shape=self.features.shape,
                chunks=(None, 1, None, h, w),
                dtype=np.float32,
                order='F',
            )
            # features[:] = torch.tensor(self.features[:]).cpu().numpy()
            features[:] = self.features[:].clone().detach().cpu().numpy()
            features.attrs['preserve_gauss'] = self.preserve_gauss
            features.attrs['orig_h'] = self.orig_h
            features.attrs['orig_w'] = self.orig_w
    
    def _set_idx_chs(self):
        num_chs_in, num_levels, num_chs_per_level = self.features.shape[:3]
        idx_chs_in = torch.arange(num_chs_in).view(1, num_chs_in, 1, 1, 1, 1)
        idx_levels = torch.arange(num_levels).view(1, 1, num_levels, 1, 1, 1)
        idx_chs_out = torch.arange(num_chs_per_level).view(1, 1, 1, num_chs_per_level, 1, 1)
        self.dilations = 2**idx_levels
        self.sub_shapes = torch.div(
            torch.tensor(self.features.shape[-2:]).view(1, 2, 1, 1, 1, 1),
            self.dilations,
            rounding_mode='floor'
        )
        slicing_func_switch = {
            torch.Tensor: lambda idx_h, idx_w: self.features[
                idx_chs_in, idx_levels, idx_chs_out, idx_h, idx_w
            ],
            zarr.core.Array: lambda idx_h, idx_w: torch.tensor(
                self.features.get_coordinate_selection(
                    (
                        idx_chs_in.numpy(),
                        idx_levels.numpy(),
                        idx_chs_out.numpy(),
                        idx_h.numpy(),
                        idx_w.numpy(),
                    )
                )
            ),
        }
        self._slicing_func = slicing_func_switch[type(self.features)]
    
    def set_patch_size(self, patch_size):
        if patch_size is not None:
            # ensure that patch_size is valid
            shape_hw = torch.tensor(self.features.shape[-2:])
            max_patch_sizes_hw = torch.div(
                shape_hw, 
                self.dilations.view(-1, 1),
                rounding_mode='floor'
            )
            
            max_patch_size = max_patch_sizes_hw.min()
            
            if 1 <= patch_size <= max_patch_size:
                
                # template for idx_h and idx_w
                self.template = torch.arange(patch_size).view(1, 1, 1, 1, patch_size, 1) - patch_size//2
                
            else:
                raise Exception(
                    f'A patch_size of {patch_size} is invalid. '
                    f'Choose a patch_size between 1 and {max_patch_size}.'
                )
        self.patch_size = patch_size
        
    def crop_patch(self, positions):
        """
        (chs_in, num_levls, chs_out_per_lvl, h, w) x (n, 2)
        -> (n, chs_in, num_levls, chs_out_per_lvl, p, p) x (n, 1, num_levels, 1, p, p)
        """
        if self.patch_size is not None:
            # TODO: ensure that all positions are valid
            num_patches = positions.shape[0]

            positions = positions.view(num_patches, 2, 1, 1, 1, 1)
              
            grid = self.dilations * self.template
            grid_h = positions[:,0,None] + grid
            grid_w = positions[:,1,None] + grid.permute(0,1,2,3,5,4)
            
            h, w = self.features.shape[-2:]
            mask = torch.logical_and(
                torch.logical_and(0 <= grid_h, 0 <= grid_w),
                torch.logical_and(grid_h <= self.orig_h, grid_w <= self.orig_w)
            )
            
            
            positions = self.sub_shapes * (positions % self.dilations) + torch.div(
                positions,
                self.dilations,
                rounding_mode='floor'
            )
            pos_h, pos_w = positions[:,0,None], positions[:,1,None]
            idx_h = self.template + pos_h
            idx_w = self.template.permute(0,1,2,3,5,4) + pos_w
            
            patch = torch.where(
                mask,
                self._slicing_func(idx_h, idx_w),
                torch.zeros(1,dtype=torch.float32)
            
            )
            return patch, mask
            
        else:
            raise Exception(
                (
                    "No patch_size set: "
                    "Call the set_patch_size method with a valid patch_size before using crop_patch."
                )
            )
        
    
    def visualize_gabor_patch(self, patch, fig_scale=4):
        num_chs_in, num_levels, num_chs_per_level = self.features.shape[:3]
        k = self.patch_size
        num_gabor_kernels = num_chs_per_level - 1 - self.preserve_gauss
        gabor_patch = patch.view(
            num_levels,
            num_chs_per_level,
            k,k
        )[:,:num_gabor_kernels].reshape(-1,k,k)
        
        h = 2 * num_levels
        w = num_gabor_kernels // 2
        vmin = gabor_patch.min()
        vmax = gabor_patch.max()
        plt.figure(figsize=(1+fig_scale*w, fig_scale*h))
        for i in range(h):
            for j in range(w):
                plt.subplot(h, w, i*w+j+1)
                plt.axis('off')
                plt.imshow(gabor_patch[i*w+j], cmap='gray', vmin=vmin, vmax=vmax)
        plt.show()
        
    def visualize_laplace_patch(self, patch, fig_scale=4):
        num_chs_in, num_levels, num_chs_per_level = self.features.shape[:3]
        k = patch.shape[-1]
        num_gabor_kernels = num_chs_per_level - 1 - self.preserve_gauss
        
        patch_shape = (num_levels, num_chs_per_level, k,k)
        laplace_patch = patch.view(patch_shape)[:,num_gabor_kernels].reshape(-1,k,k)
        
        vmin = laplace_patch.min()
        vmax = laplace_patch.max()
        h = 1 + self.preserve_gauss
        w = num_levels
        plt.figure(figsize=(fig_scale*w, fig_scale*h))
        for i in range(num_levels):
            plt.subplot(h, w, i+1)
            plt.axis('off')
            plt.imshow(laplace_patch[i], cmap='gray', vmin=vmin, vmax=vmax)
        if self.preserve_gauss:
            gauss_patch = patch.view(patch_shape)[:,-1].reshape(-1,k,k)
            vmin = gauss_patch.min()
            vmax = gauss_patch.max()
            for i in range(num_levels):
                plt.subplot(h, w, w+i+1)
                plt.axis('off')
                plt.imshow(gauss_patch[i], cmap='gray', vmin=vmin, vmax=vmax)
            plt.show()
