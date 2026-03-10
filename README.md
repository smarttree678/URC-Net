# URC-Net
This repository contains the official code and dataset for the manuscript "Correcting Underwater Refraction Distortions: A Deep Learning Approach Based on Optical Principles", which is currently under review for publication in The Visual Computer.

## Requirements

* Python >= 3.7
* Pytorch >= 1.6.0
* Ubuntu 16.04
* CUDA 9.2
* cuDNN (if CUDA available)

some other packages: geffnet, path, IPython, blessings, progressbar

## Pretrained models
You can download pre-trained model: https://pan.baidu.com/s/1C1rFlTtWvuyDlH3aD9f3bg?pwd=yxeq 提取码: yxeq 
## Demo
You can directly specify your image path in the file, run the following code, and the model will output and save the intermediate images as well as the final result image.
```bash
    $ python demo.py
```
### NYU Depth V2
**1. Training set**  
* Constructing training data using following steps :
    * Download Raw NYU Depth V2 dataset (450GB) from this **[Link](http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_raw.zip).**  
    * Extract the raw dataset into '`./datasets/NYU_Depth_V2`'  
    (It should make **'`./datasets/NYU_Depth_V2/raw/....`'**).  
    * Run './datasets/sync_project_frames_multi_threads.m' to get synchronized data. (need Matlab)  
    (It shoud make **'`./datasets/NYU_Depth_V2/sync/....`'**).  
* Or, you can directly download whole 'sync' folder from Minsoo Song's Google drive **[Link](https://drive.google.com/file/d/106oW6C7dfLHQYCNXZw9pn9q61ewNIZV1/view?usp=sharing)** into **'`./datasets/NYU_Depth_V2/`'**
** Thank the author for the great work

**2. Testing set**  
    Download official nyu_depth_v2_labeled.mat and extract image files from the mat file.
```bash
    $ cd ./datasets
    ## Download official labled NYU_Depth_V2 mat file
    $ wget http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
    ## Extract image files from the mat file
    $ python extract_official_train_test_set_from_mat.py nyu_depth_v2_labeled.mat splits.mat ./NYU_Depth_V2/official_splits/
```
**2. Dataset Generation** 
After downloading the dataset, you can use the following command to generate a dataset with refraction and the corresponding labels.
```bash
    $ python NYUdataset.py
    $ python NYUdataset_2.py
```
## Train
After properly handling the dataset, run the code to train the network in the first phase.
```bash
    $ python train_step_1.py
```
After using the trained first-stage model for initial correction of the dataset, run the command to train the second-stage network.
```bash
    $ python train_step_2.py
```
