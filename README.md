# Saliency Map Prediction with Deep + Shallow Networks

This repository implements the paper:  
**Pan et al., "Shallow and Deep Convolutional Networks for Saliency Prediction", CVPR 2016**  
[Paper link](https://arxiv.org/abs/1603.00845)

The model combines **shallow** and **deep** convolutional networks to predict visual saliency maps from natural images.


## Features
- PyTorch implementation of Shallow + Deep saliency networks  
- MIT Saliency Benchmark dataset support  
- Modular code structure (data, model, training, utils)  
- Configurable training via command line (`argparse`)  
- Visualization utilities for predictions and training curves  


## Project Structure

````
saliency-map-prediction/
│── data.py     # Dataloader utils
│── model.py    # Network structure
│── train.py    # Training loop and configs
│── utils.py    # Plotting and visualization
│── main.py     # Entrypoint
└── README.md
````

## Setup

1. Clone the repository:

    ```bash
    git clone https://github.com/m4hyarm/saliency-map-prediction.git
    cd saliency-map-prediction
    ```

2. Download and extract MIT Saliency Benchmark dataset before training:


    ```bash
    wget http://saliency.mit.edu/trainSet.zip
    unzip trainSet.zip -d trainSet
    ```

## Training

Run training with default settings:

```bash
python main.py --data-dir ./trainSet/Stimuli --epochs 20 --batch-size 4 --lr 1e-4
```
Available arguments:

- --data-dir        Path to training images (default: ./trainSet/Stimuli)
- --batch-size      Training batch size (default: 4)
- --epochs          Number of training epochs (default: 20)
- --lr              Learning rate (default: 1e-4)
