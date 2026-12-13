import matplotlib
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import math
import skimage
import skimage.transform
import cv2

import torch
import torch.utils
import torch.utils.data

from utils_image import Crop, Pad, random_blur_local_region, blur_image, RandomTransform, RandomHorizontalFlip, RandomVerticalFlip

def normalize(image, inverse=False):
    if not inverse:
        image = image/255.
    else:
        image = np.clip(image*255, 0, 255).astype(np.uint8)
    return image

def random_fade_local_region(image):
    masks = {'max_shapes': 10, 'min_shapes': 3, 'min_size': 96, 'max_size': 256, 'rng': None}
    h = image.shape[0]
    w = image.shape[1]
    if isinstance(masks, dict):
        masks, labels = skimage.draw.random_shapes((h, w), **masks)
        masks, = RandomTransform(size=(h, w), rotation=45, translate=(int(h/10), int(w/10)), 
                                 scale=(0.2, 0.3), shear=20, projection=(0.0006, 0.0006), 
                                 order=0, p=0.7)([masks])
        masks, = RandomHorizontalFlip(0.5)([masks])
        masks, = RandomVerticalFlip(0.5)([masks])
        masks = np.mean(masks, axis=-1) < 255
    
    ## Assign fading in mask region
    res = np.copy(image)
    for idx, prop in enumerate(skimage.measure.regionprops(skimage.measure.label(masks))):
        x0, y0 = prop.coords[:,0], prop.coords[:,1]
        res[x0, y0, ...] = res[x0, y0, ...] * np.random.uniform(0.8, 1.2)  # was 0.1, 1.2
        
    return res

def line_trans(image, line):
    img_temp = image.copy()
    img_new = np.zeros_like(img_temp)
    ymin = 0
    ymax = img_temp.shape[0]
    for n_col in range(img_new.shape[1]):
        _trans = line[n_col]
        if _trans >= 0:
            start = ymin
            end = int(ymax - _trans)
            new_start = _trans
            new_end = ymax
        else:
            start = int(-_trans)
            end = ymax
            new_start = ymin
            new_end = int(ymax + _trans)

        img_new[new_start:new_end, n_col] = img_temp[start:end, n_col]
    return img_new

def pepper_and_salt(image, sigma=0.01):
    noise = np.random.randn(image.shape[0] * image.shape[1] * image.shape[2]).reshape(image.shape) * sigma
    return image + noise

def blur(image, opt):
    # Color aug
    # 1) global shifting color
    image = image + np.random.randn(1)[0] * 0.01

    # 2) add a shifting & variance for each channel
    n_channels = image.shape[2]
    for ch in range(n_channels):
        image[:, :, ch] = np.clip(image[:, :, ch] * np.clip(np.random.randn(1)[0] * 0.01 + 1, 0.95, 1.05) \
                                  + np.random.randn(1)[0] * 0.1, 0, 1)  
        # 3) Increase color aug
        if np.random.uniform(0, 1) < 0.9:
            image[:, :, ch] = np.clip(image[:, :, ch] * np.random.uniform(0.9, 1.2), 0, 1)  # was (0.5, 2)
    
    _rand = np.random.uniform(0, 1)
    if _rand < 0.01:  # was 0.2
        # Fade whole image
        image = image.copy() * np.random.uniform(0.7, 1.2)
    elif _rand < 0.1:  # was 0.4
        # Fade part image
        image = random_fade_local_region(image)
    
    _rand = np.random.uniform(0, 1)
    if _rand < 0.15:
        # Blur whole image
        image = blur_image(image, method='gaussian', out_dtype='image', sigma=np.random.uniform(1, 4*opt['scale']))
    elif _rand < 0.2:
        # Blur regional image
        image = random_blur_local_region(image, size_low=2, size_high=4*opt['scale'], sigma_low=1, sigma_high=4*opt['scale'])
    elif _rand < 0.25: 
        # Motion blur
        size = np.random.randint(3, 20)
        
        # generating the kernel
        kernel_motion_blur = np.zeros((size, size))
        kernel_motion_blur[int((size-1)/2), :] = np.ones(size)
        kernel_motion_blur = kernel_motion_blur / size
        
        # Rotate
        angle = np.random.uniform(-90, 90)
        kernel_motion_blur = skimage.transform.rotate(kernel_motion_blur, angle)

        # applying the kernel to the input image
        if len(image.shape) == 2:
            output = cv2.filter2D(image, -1, kernel_motion_blur)
            image = output[..., np.newaxis]
        else:
            image = cv2.filter2D(image, -1, kernel_motion_blur)
    
    _rand = np.random.uniform(0, 1)
    if _rand < 0.25:
        # Random noise
        image = pepper_and_salt(image, sigma=np.random.uniform(0, 0.01*opt['scale']))  # was 0.1
        
    return image

def hsv_augmentation(image, hue_shift_limit=(-10, 10), sat_mult_limit=(0.9, 1.1), val_mult_limit=(0.9, 1.1)):
    """
    对输入的 RGB 图像执行 HSV 增强。输入图像必须是 float 类型，值在 [0, 1] 范围。
    """

    # 转换到 HSV
    hsv = matplotlib.colors.rgb_to_hsv(image)

    # HSV 变化
    h_shift = np.random.uniform(hue_shift_limit[0], hue_shift_limit[1]) / 360.0  # OpenCV 是 0-180，matplotlib 是 0-1
    s_mult = np.random.uniform(sat_mult_limit[0], sat_mult_limit[1])
    v_mult = np.random.uniform(val_mult_limit[0], val_mult_limit[1])

    hsv[..., 0] = (hsv[..., 0] + h_shift) % 1.0  # hue wrap around
    hsv[..., 1] = np.clip(hsv[..., 1] * s_mult, 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * v_mult, 0.0, 1.0)

    # 转回 RGB
    image_aug = matplotlib.colors.hsv_to_rgb(hsv)
    return image_aug

def augmentor(image, opt, label=None):
    """Do image shape and color augmentation.
    
    Args:
        image: [h, w, c], float
    """
    n_channels = image.shape[2]
    
    # Random log transform
    if np.random.uniform(0, 1) < 0:
        image = np.log(image + 0.000001)
        image = np.clip((image - np.quantile(image, 0.2))/(np.max(image) - np.quantile(image, 0.2)), 0, 1)
    
    # Shape augmentation
    if np.random.uniform(0, 1) < 0.3:
        # Do vertical distortion
        deg = np.random.randint(2, 5)
        xs = np.linspace(10, opt['img_w'] - 10, deg+1) 
        ys = np.random.randint(-25, 25, deg+1)  # was -50, 50
        fit = np.poly1d(np.polyfit(xs, ys, deg))
        trans_ys = fit(np.arange(0, opt['img_w'])).astype(int)
        image = line_trans(image, trans_ys)
        
        if label is not None:
            label = line_trans(label, trans_ys)
    
    if np.random.uniform(0, 1) < 0.8:
        # Projective transform
        scale = np.random.uniform(0.9, 1.1)
        aspect_ratio = np.random.uniform(0.85, 1.15)
        rotation = np.random.uniform(-0.1, 0.1)
        translationX = np.random.uniform(-10, 10)
        translationY = np.random.uniform(-10, 10)
        g = np.random.uniform(-0.001, 0.001)
        h = np.random.uniform(-0.001, 0.001)

        matrix = np.array([[math.cos(rotation) * scale * aspect_ratio, -math.sin(rotation), translationX],
                          [math.sin(rotation), math.cos(rotation) * scale / aspect_ratio, translationY],
                          [g, h, 1]])
        tform = skimage.transform.ProjectiveTransform(matrix=matrix)
        image_aug = np.zeros_like(image, dtype=float)
        for ch in range(n_channels):
            image_aug[..., ch] = skimage.transform.warp(image[..., ch], tform, preserve_range=True)
        
        image = image_aug
        
        if label is not None:
            label_aug = skimage.transform.warp(label, tform, preserve_range=True, order=0, cval=255)
            label = label_aug
    if np.random.uniform(0, 1) < 0.5:
        # Do 50% vertical flipping
        image = image[::-1, :, :]
        
        if label is not None:
            label = label[::-1, :, ...]
    if np.random.uniform(0, 1) < 0.5:
        # Do 50% horizontal flipping
        image = image[:, ::-1, :]
        
        if label is not None:
            label = label[:, ::-1, ...]

    # Color augmentation
    # 1) add a global shifting for all channels
    image = image + np.random.randn(1)[0] * 0.01

    # 2) HSV augmentation
    if np.random.uniform(0, 1) < 0.5:
        image = hsv_augmentation(image)

    # 3) add a shifting & variance for each channel
    for ch in range(n_channels):
        image[:, :, ch] = np.clip(image[:, :, ch] * np.clip(np.random.randn(1)[0] * 0.01 + 1, 0.95, 1.05) \
                                  + np.random.randn(1)[0] * 0.1, 0, 1)
        
        # 4) Increase color aug
        if np.random.uniform(0, 1) < 0.7:
            image[:, :, ch] = np.clip(image[:, :, ch] * np.random.uniform(0.8, 1.2), 0, 1)
        
    return image, label

def process_label(label, ignore_index=255):
    """ 
    Args:
        label: [h, w], 0~255; 1: region; 2: center
    Returns:
        segmentation_label: [h, w, n_segmentations], ignore: 255
    """
    h, w = label.shape[0], label.shape[1]
    segmentation_label = np.zeros((h, w, 2))
    segmentation_label[(label == 1) | (label == 2), 0] = 1
    segmentation_label[label == 255, 0] = 255
    segmentation_label[label == 2, 1] = 1
    segmentation_label[label == 255, 1] = 255
    return segmentation_label.astype(np.int)

class Dataset(torch.utils.data.Dataset):
    __initialized = False
    def __init__(self, indexes_A, indexes_B, image_dict, opt,
                 augmentation=False, reference_h=3072, reference_w=3900):
        """
        Args:
            indexes_A: labeled image; if indexes_A is a list of list, each list represent a group
            indexes_B: no_scare_image
            image_dict: dictionary
            
        Generates:
            image_A: image of labeled, blurred and augmented
            label_A: label of image_A
        """
        self.indexes_A = indexes_A
        self.indexes_B = indexes_B
        self.image_dict = image_dict
        self.opt = opt
        self.augmentation = augmentation
        self.crop_size_h = opt['img_h']
        self.crop_size_w = opt['img_w']
        self.reference_h = reference_h
        self.reference_w = reference_w
        self.__initialized = True

    def __len__(self):
        """Denotes the number of samples/sample groups"""
        return len(self.indexes_A)
    
    def __getitem__(self, index):
        """Generate one batch of data.
        
        Returns: 
            data: dictionary
        """
        # Generate indexes of the batch
        data_index_A = self.indexes_A[index]
        np.random.seed()
        
        # Generate data
        image_A, label_A = self.__data_generation(data_index_A)
        
        # Generate negative controls
        if np.random.uniform(0, 1) < 0.2:
            image_B, label_B = self.__data_generation_B()
        else:
            image_B = None
            label_B = None
        
        data = dict()
        data['A'] = image_A
        data['label_A'] = label_A
        data['B'] = image_B
        data['label_B'] = label_B

        return data
    
    def __data_generation(self, index):
        """Generates image containing batch_size samples.
        
        Returns:
            image: [b, ch, h, w]
        """
        if index in self.image_dict.keys():
            image = self.image_dict[index]['image']
            label = process_label(self.image_dict[index]['label'], ignore_index=255)  # label = self.image_dict[index]['label']
            
        # Random crop
        # Note the comma here
        image, label = Crop(size=(self.crop_size_h, self.crop_size_w), pos='random')([image, label])
        image, label = Pad(size=(self.crop_size_h, self.crop_size_w), mode='constant')([image, label])
        
        # Augmentation
        if self.augmentation:
            if np.random.uniform(0, 1) < 0.7:
                image, label = augmentor(image/255., self.opt, label=label)
            else:
                image = image/255.
        else:
            image = image/255.
        
        # Blur
        if np.random.uniform(0, 1) < 0.4:
            image_blurred = blur(image, opt=self.opt)
        else:
            image_blurred = image.copy()

        # To tensor
        image = torch.tensor(np.transpose(image, (2, 0, 1))).float()
        image_blurred = torch.tensor(np.transpose(image_blurred, (2, 0, 1))).float()
        if label is not None:
            label = label.copy()  # I don't know why but delete this will cause a bug
            label = torch.tensor(np.transpose(label, (2, 0, 1))).float()
        
        return image_blurred, label
        
    def __data_generation_B(self):
        """Generates image containing batch_size samples.
        
        Returns:
            image: [b, ch, h, w]
        """
        np.random.seed()
        image = skimage.transform.resize(skimage.io.imread(np.random.choice(self.indexes_B)), (self.reference_h, self.reference_w), preserve_range=True)
        label = None
            
        # Random crop
        # Note the comma here
        image, label = Crop(size=(self.crop_size_h, self.crop_size_w), pos='random')([image, label])
        image, label = Pad(size=(self.crop_size_h, self.crop_size_w), mode='constant')([image, label])
        
        # Augmentation
        if self.augmentation:
            if np.random.uniform(0, 1) < 0.7:
                image, label = augmentor(image/255., self.opt, label=label)
            else:
                image = image/255.
        else:
            image = image/255.
        
        # Blur
        if np.random.uniform(0, 1) < 0.4:
            image_blurred = blur(image, opt=self.opt)
        else:
            image_blurred = image.copy()

        # To tensor
        image = torch.tensor(np.transpose(image, (2, 0, 1))).float()
        image_blurred = torch.tensor(np.transpose(image_blurred, (2, 0, 1))).float()
        label = torch.tensor(np.zeros((2, self.crop_size_h, self.crop_size_w))).float()
        
        return image_blurred, label
            
def collate_fn(batch):
    return list(batch)