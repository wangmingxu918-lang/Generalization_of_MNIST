import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Import your original elastic deformation implementation.
from augmentations.elastic import ElasticDeformation

# --------------------------------------------------
# 1. Load the MNIST training image
# --------------------------------------------------

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# Normalize pixel values from [0, 255] to [0, 1].
x_train = x_train.astype("float32") / 255.0

# Add the channel dimension.
# Shape changes from (60000, 28, 28)
# to (60000, 28, 28, 1).
x_train = np.expand_dims(x_train, axis=-1)

# Select one original image.
original = x_train[0]

# Add batch dimension.
image_batch = tf.expand_dims(original, axis=0)

print("Training images shape:", x_train.shape)
print("Selected image label:", y_train[0])


# --------------------------------------------------
# 2. Define augmentation layers
# --------------------------------------------------

augmentations = {
    "Original": None,

    "Rotation": tf.keras.layers.RandomRotation(
        factor=10 / 360,
        fill_mode="constant",
        fill_value=0
    ),

    "Translation": tf.keras.layers.RandomTranslation(
        height_factor=0.10,
        width_factor=0.10,
        fill_mode="constant",
        fill_value=0
    ),

    "Cropping": tf.keras.Sequential([
        tf.keras.layers.RandomCrop(24, 24),
        tf.keras.layers.Resizing(28, 28)
    ]),

    "Flipping": tf.keras.layers.RandomFlip(
        mode="horizontal"
    ),

    "Elastic": ElasticDeformation(
        max_displacement=1.5,
        grid_size=4
    ),

    "Gaussian Noise": tf.keras.layers.GaussianNoise(
        stddev=0.10
    )
}


# --------------------------------------------------
# 3. Apply augmentations
# --------------------------------------------------

augmented_images = {}

for name, layer in augmentations.items():

    if layer is None:
        augmented_images[name] = original.squeeze()
        continue

    # Apply the augmentation in training mode so
    # random transformations are actually generated.
    transformed = layer(image_batch, training=True)

    # Gaussian noise may produce values outside [0, 1].
    if name == "Gaussian Noise":
        transformed = tf.clip_by_value(
            transformed, 0.0, 1.0
        )

    augmented_images[name] = (
        transformed.numpy()[0].squeeze()
    )


# --------------------------------------------------
# 4. Plot the comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 7,
    figsize=(16, 3)
)

for ax, (name, img) in zip(
    axes, augmented_images.items()
):

    ax.imshow(
        img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        name,
        fontsize=11,
        fontweight="bold"
    )

    ax.axis("off")


fig.suptitle(
    "Examples of MNIST Data Augmentation",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

# --------------------------------------------------
# 5. Save the figure
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

output_dir = PROJECT_ROOT / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "figure_2_augmentation_examples.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "figure_2_augmentation_examples.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("Figure 2 generated successfully.")
