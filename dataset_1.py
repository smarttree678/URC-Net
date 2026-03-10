import torch.utils.data as data
from PIL import Image
import collections.abc
import torch
import os
import numpy as np
from torchvision import transforms
from pathlib import Path
def _is_numpy_image(img):
    return isinstance(img, np.ndarray) and (img.ndim in {2, 3})
class EnhancedCompose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            if isinstance(t, collections.abc.Sequence):
                assert isinstance(img, collections.abc.Sequence) and len(img) == len(t), "size of image group and transform group does not fit"
                tmp_ = []
                for i, im_ in enumerate(img):
                    if callable(t[i]):
                        tmp_.append(t[i](im_))
                    else:
                        tmp_.append(im_)
                img = tmp_
            elif callable(t):
                img = t(img)
            elif t is None:
                continue
            else:
                raise Exception('unexpected type')
        return img
class ArrayToTensorNumpy(object):
    """Converts a list of numpy.ndarray (H x W x C) to torch.FloatTensor of shape (C x H x W) """

    def __call__(self, images):
        tensors = []
        for im in images:
            # check non-existent file
            if _is_numpy_image(im) is False:
                tensors.append(im)
                continue
            # put it from HWC to CHW format
            im = im.transpose((2, 0, 1))
            # handle numpy array
            tensors.append(torch.from_numpy(im))
        return tensors

class Transformer(object):
    def __init__(self):
        self.test_transform = EnhancedCompose([
            ArrayToTensorNumpy(),
            [transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), transforms.Normalize(mean=[0], std=[1])]
        ])
        self.label_transform=EnhancedCompose([
            ArrayToTensorNumpy()
        ])

    def __call__(self, images, train=True):
        if train:
            return self.test_transform(images)
        else:
            return self.label_transform(images)
class Mydataset(data.Dataset):
    def __init__(self,model_out_root):
        self.depth_scale=1000.0
        self.height=480
        self.width=640
        self.model_out_root=model_out_root
        self.image_pairs=self._get_image_pairs()
        self.sample_transformer=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        ])
        self.label_transformer = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.depth_transformer=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0],std=[1])
        ])
    def _get_image_pairs(self):
        image_pairs=[]
        for i, input_folder in enumerate(os.listdir(self.model_out_root)):
            # if i>=1:
            #     break
            input_folder_model_out = os.path.join(self.model_out_root, input_folder)
            input_folder_model_out = Path(input_folder_model_out)
            for model_rgb_path in input_folder_model_out.glob("rgb_dense_*.png"):
                image_number=model_rgb_path.stem.split("_")[-1].split(".")[0]
                model_out_rgb_path=input_folder_model_out /f"rgb_dense_{image_number}.png"
                model_out_depth_path =input_folder_model_out /f"sync_depth_dense_{image_number}.png"
                image_pairs.append({
                                    'model_out_rgb_path':model_out_rgb_path,'model_out_depth_path':model_out_depth_path})
        return  image_pairs
    def __len__(self):
        return len(self.image_pairs)
    def __getitem__(self, idx):
        model_out_rgb_path = self.image_pairs[idx]['model_out_rgb_path']
        model_out_depth_path=self.image_pairs[idx]['model_out_depth_path']
        try:
            model_out_rgb = Image.open(model_out_rgb_path)
            model_out_rgb = np.asarray(model_out_rgb, dtype=np.float32) / 255.0
            model_out_rgb = self.sample_transformer(model_out_rgb)
            model_out_depth = Image.open(model_out_depth_path)
            model_out_depth = (np.asarray(model_out_depth, dtype=np.float32)) /500.0
            model_out_depth = np.expand_dims(model_out_depth, axis=0)
            model_out_depth = np.clip(model_out_depth, 0, 1)
            return model_out_rgb,model_out_depth
        except Exception as e:
            return None
