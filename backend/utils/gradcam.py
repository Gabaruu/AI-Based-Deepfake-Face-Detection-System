import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def get_gradcam_heatmap(img_array, model, last_conv_layer_name="conv2d_2"):
    """
    Generate Grad-CAM heatmap for a given image array and model.
    """
    # Create a model that maps the input image to the activations of the last conv layer
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Compute the gradient of the top predicted class for our input image
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        # Deepfake is class index 0 in our sigmoid setup (binary) or it's a probability
        # For simplicity, we use the prediction value itself
        class_channel = preds[:, 0]

    # Gradient of the output class with regard to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # Mean intensity of the gradient over each feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel in the feature map array by "how important this channel is" 
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img_path, heatmap, output_path, alpha=0.4):
    """
    Overlay the heatmap on the original image.
    """
    img = cv2.imread(img_path)
    heatmap = np.uint8(255 * heatmap)

    # Use jet colormap
    jet = plt.colormaps.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    # Resize heatmap to match original image
    jet_heatmap = cv2.resize(jet_heatmap, (img.shape[1], img.shape[0]))
    jet_heatmap = np.uint8(jet_heatmap * 255)

    # Superimpose
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = np.uint8(superimposed_img)

    cv2.imwrite(output_path, superimposed_img)
    return output_path
