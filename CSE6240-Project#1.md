# Generative Adversarial Networks
*This blog introduce the background and the mechanism of Generative Adversarial Networks (GANs). The first part gives a brief introduction of GANs background and its state-of -the-art. The machanism behind this algorithm are also introduced. The sceond part is an Python application of GANs on a small dataset.*
## Background
Generative Model is a type of model which can create new data similar with what we feed it. These model has gain large interest in recent years. In 2014, Ian Goodfellow published a paper introducing the world to a stuning Generative Model: Generative Adversial Networks or in short as GANs.The innovation behind this model is we have two deep learning netwokrs fighting with each other and aftert the the two network reach a equilibrium point (Nash Equilibrium), we can have two mature networks.


## Part 2: Application on letter generation
Now it's time to implement DCGANs on a toy model. Here we use the [notMNIST](http://yaroslavvb.blogspot.com/2011/09/notmnist-dataset.html) dataset. There are 10 classes, with letters A-J taken from different fonts. We first use skimage package to lodd the image as numpy matrix and convert the dimension to (28,28,1), which is similiar with MNIST data dimension.

```Python
from skimage import io
import numpy as np
from skimage.transform import resize
import matplotlib.pyplot as plt 
image_coll = ['A', 'B', 'C','D','E','F','G','H','I','J'] 
X_train = []
for collections in image_coll:
    print('loading images: ' + collections)
    coll = io.ImageCollection('./notMNIST_small/' + collections + '/*.png')
    for img in coll:
        X_train.append(resize(img,(28,28,1)))
# convet to numpy array
X_train = np.array(X_train)
```
And print some samples images:

```Python
index = np.random.choice(X_train.shape[0],9)
samples = X_train[index,:,:,:]
plt.figure(figsize=(7,7))
for i in range(samples.shape[0]):
    plt.subplot(3,3,i+1)
    img = samples[i,:,:,0]
    plt.imshow(img)
    plt.axis('off')
plt.tight_layout()
plt.show()
```

[[https://github.com/ekss1121/gans-tutorial/Screen Shot 2017-04-06 at 10.41.20 AM.png]]