import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras import optimizers
from tensorflow.keras import losses
from tensorflow.keras import callbacks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# %% [markdown]
# ## Load Data

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T04:54:24.634366Z","iopub.execute_input":"2021-10-23T04:54:24.634852Z","iopub.status.idle":"2021-10-23T04:54:24.641378Z","shell.execute_reply.started":"2021-10-23T04:54:24.634814Z","shell.execute_reply":"2021-10-23T04:54:24.638726Z"}}
# Define Constants
TRAIN_PATH = 'data/Patches'
TEST_PATH = 'data/TestSet'

BATCH_SIZE = 8
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
NUM_CLASSES = 2
EPOCHS = 10

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:48.206558Z","iopub.execute_input":"2021-10-23T05:14:48.206834Z","iopub.status.idle":"2021-10-23T05:14:48.456765Z","shell.execute_reply.started":"2021-10-23T05:14:48.206802Z","shell.execute_reply":"2021-10-23T05:14:48.456016Z"}}
# Load the Training and Validation Dataset
train_ds = image_dataset_from_directory(
    TRAIN_PATH,
    labels = 'inferred',
    validation_split = 0.2,
    batch_size = BATCH_SIZE,
    image_size = (IMAGE_WIDTH, IMAGE_HEIGHT),
    subset = 'training',
    seed = 0
)

validation_ds = image_dataset_from_directory(
    TRAIN_PATH,
    labels = 'inferred',
    validation_split = 0.2,
    batch_size = BATCH_SIZE,
    image_size = (IMAGE_WIDTH, IMAGE_HEIGHT),
    subset = 'validation',
    seed = 0
)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:27:39.410834Z","iopub.execute_input":"2021-10-23T05:27:39.411315Z","iopub.status.idle":"2021-10-23T05:27:39.600763Z","shell.execute_reply.started":"2021-10-23T05:27:39.411273Z","shell.execute_reply":"2021-10-23T05:27:39.599945Z"}}
# Load Test Dataset
def decode_img(img):
  # Convert the compressed string to a 3D uint8 tensor
  img = tf.io.decode_jpeg(img, channels=3)
  # Resize the image to the desired size
  return tf.image.resize(img, [IMAGE_HEIGHT, IMAGE_WIDTH])

def process_path(file_path):
  # Load the raw data from the file as a string
  img = tf.io.read_file(file_path)
  img = decode_img(img)
  return img

test_ds = tf.data.Dataset.list_files(str(TEST_PATH + '/*'), shuffle=False)
# test_ds = test_ds.shuffle(len(os.listdir(TEST_PATH)), reshuffle_each_iteration=False)
test_ds = test_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:49.142113Z","iopub.execute_input":"2021-10-23T05:14:49.142408Z","iopub.status.idle":"2021-10-23T05:14:49.149412Z","shell.execute_reply.started":"2021-10-23T05:14:49.142378Z","shell.execute_reply":"2021-10-23T05:14:49.148657Z"}}
# Get the class names
class_names = train_ds.class_names
print(class_names)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:50.435232Z","iopub.execute_input":"2021-10-23T05:14:50.435709Z","iopub.status.idle":"2021-10-23T05:14:51.900465Z","shell.execute_reply.started":"2021-10-23T05:14:50.43567Z","shell.execute_reply":"2021-10-23T05:14:51.89979Z"}}
# Visualize the training dataset
plt.figure(figsize = (10, 10))
for images, labels in train_ds.take(1):
    for i in range(min(9, len(images))):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[labels[i]])
        plt.axis("off")

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:51.902033Z","iopub.execute_input":"2021-10-23T05:14:51.902779Z","iopub.status.idle":"2021-10-23T05:14:53.283332Z","shell.execute_reply.started":"2021-10-23T05:14:51.902739Z","shell.execute_reply":"2021-10-23T05:14:53.282579Z"}}
# Visualize the testing dataset
plt.figure(figsize = (10, 10))

i = 0
for images in test_ds.take(6):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(images.numpy().astype("uint8"))
    plt.axis("off")
    i += 1

# %% [markdown]
# ## Data Augmentation

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:53.285195Z","iopub.execute_input":"2021-10-23T05:14:53.285642Z","iopub.status.idle":"2021-10-23T05:14:53.304428Z","shell.execute_reply.started":"2021-10-23T05:14:53.285606Z","shell.execute_reply":"2021-10-23T05:14:53.303737Z"}}
# Layers of Augmentation
img_augmentation = Sequential(
    [
        layers.RandomRotation(factor = 0.15),
        layers.RandomTranslation(height_factor = 0.1, width_factor = 0.1),
        layers.RandomFlip(),
        layers.GaussianNoise(stddev = 0.09),
        layers.RandomContrast(factor = 0.1),
    ],
    name = "img_augmentation"
)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:55.424635Z","iopub.execute_input":"2021-10-23T05:14:55.42518Z","iopub.status.idle":"2021-10-23T05:14:57.22747Z","shell.execute_reply.started":"2021-10-23T05:14:55.425141Z","shell.execute_reply":"2021-10-23T05:14:57.226839Z"}}
# View the augmentations
plt.figure(figsize = (10, 10))
for image, labels in train_ds.take(1):
    for i in range(min(9, len(images))):
        ax = plt.subplot(3, 3, i + 1)
        aug_img = img_augmentation(tf.expand_dims(image[0], axis = 0))
        plt.imshow(aug_img[0].numpy().astype("uint8"))
        plt.title(class_names[labels[0]])
        plt.axis("off")

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:57.229176Z","iopub.execute_input":"2021-10-23T05:14:57.229598Z","iopub.status.idle":"2021-10-23T05:14:57.236692Z","shell.execute_reply.started":"2021-10-23T05:14:57.229562Z","shell.execute_reply":"2021-10-23T05:14:57.236056Z"}}
# Caching and Prefetching (Optimization)
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(buffer_size = AUTOTUNE)
validation_ds = validation_ds.cache().prefetch(buffer_size = AUTOTUNE)

# %% [markdown]
# ## Model

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:14:59.066214Z","iopub.execute_input":"2021-10-23T05:14:59.066956Z","iopub.status.idle":"2021-10-23T05:14:59.071652Z","shell.execute_reply.started":"2021-10-23T05:14:59.066916Z","shell.execute_reply":"2021-10-23T05:14:59.070662Z"}}
# Define Callbacks
lr_callback = callbacks.ReduceLROnPlateau(monitor = 'val_accuracy', factor = 0.1, patience = 5)
stop_callback = callbacks.EarlyStopping(monitor = 'val_accuracy', patience = 8)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:15:06.548674Z","iopub.execute_input":"2021-10-23T05:15:06.548985Z","iopub.status.idle":"2021-10-23T05:15:06.557082Z","shell.execute_reply.started":"2021-10-23T05:15:06.548935Z","shell.execute_reply":"2021-10-23T05:15:06.556012Z"}}
# Initialize Model
def build_model():
    inputs = layers.Input(shape = (IMAGE_WIDTH, IMAGE_HEIGHT, 3))
    x = img_augmentation(inputs)

    model = EfficientNetB0(include_top = False, weights = 'imagenet', input_tensor = x)

    # Rebuild top
    x = layers.GlobalAveragePooling2D(name="avg_pool")(model.output)
    x = layers.BatchNormalization()(x)

    top_dropout_rate = 0.4
    x = layers.Dropout(top_dropout_rate, name="top_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation = "sigmoid", name = "pred")(x)

    # Compile
    model = tf.keras.Model(inputs, outputs, name="EfficientNet")
    optimizer = optimizers.Adam(learning_rate=1e-3)
    loss = losses.SparseCategoricalCrossentropy()
    model.compile(
        optimizer=optimizer, loss=loss, metrics=["accuracy"]
    )

    model.summary()

    return model

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:15:07.447265Z","iopub.execute_input":"2021-10-23T05:15:07.447707Z","iopub.status.idle":"2021-10-23T05:15:09.538138Z","shell.execute_reply.started":"2021-10-23T05:15:07.447663Z","shell.execute_reply":"2021-10-23T05:15:09.537391Z"}}
model = build_model()

# %% [markdown]
# ## Training

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:15:12.167433Z","iopub.execute_input":"2021-10-23T05:15:12.167719Z","iopub.status.idle":"2021-10-23T05:18:08.623795Z","shell.execute_reply.started":"2021-10-23T05:15:12.167686Z","shell.execute_reply":"2021-10-23T05:18:08.623096Z"}}
history = model.fit(train_ds, validation_data = validation_ds,
                    callbacks = [lr_callback, stop_callback],
                    epochs = EPOCHS, verbose = 1)

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:18:16.095623Z","iopub.execute_input":"2021-10-23T05:18:16.096095Z","iopub.status.idle":"2021-10-23T05:18:16.401066Z","shell.execute_reply.started":"2021-10-23T05:18:16.096047Z","shell.execute_reply":"2021-10-23T05:18:16.400387Z"}}
# Plot curves
def plot_hist(hist):
    plt.plot(hist.history["accuracy"])
    plt.plot(hist.history["val_accuracy"])
    plt.title("model accuracy")
    plt.ylabel("accuracy")
    plt.xlabel("epoch")
    plt.legend(["train", "validation"], loc="upper left")
    plt.show()


plot_hist(history)

# %% [markdown]
# ## Prediction

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:18:22.258451Z","iopub.execute_input":"2021-10-23T05:18:22.258713Z","iopub.status.idle":"2021-10-23T05:18:25.368308Z","shell.execute_reply.started":"2021-10-23T05:18:22.258682Z","shell.execute_reply":"2021-10-23T05:18:25.361901Z"}}
# Testing on Training Set
plt.figure(figsize = (10, 10))
for images, labels in train_ds.take(1):
    for i in range(min(9, len(images))):
        ax = plt.subplot(3, 3, i + 1)
        prediction = np.argmax(model.predict(np.array([images[i]])), axis = 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[prediction[0]])
        plt.axis("off")

# %% [code] {"execution":{"iopub.status.busy":"2021-10-23T05:29:34.70621Z","iopub.execute_input":"2021-10-23T05:29:34.706942Z","iopub.status.idle":"2021-10-23T05:29:39.7567Z","shell.execute_reply.started":"2021-10-23T05:29:34.706902Z","shell.execute_reply":"2021-10-23T05:29:39.755763Z"}}
# Testing on Test Set
plt.figure(figsize = (30, 30))
plt.tight_layout()

i = 0
for images in test_ds.take(25):
    ax = plt.subplot(5, 5, i + 1)
    prediction = np.argmax(model.predict(np.array([images])), axis = 1)
    plt.imshow(images.numpy().astype("uint8"))
    plt.title(class_names[prediction[0]])
    plt.axis("off")

    i += 1
model.save("dfu_model.keras")
# %% [code]