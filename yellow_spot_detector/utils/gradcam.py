import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

CLASSES = ["healthy", "mild", "moderate", "severe"]
IMG_SIZE = 224

TREATMENT = {
    "healthy": {
        "status"  : "No disease detected",
        "action"  : "Continue regular care and monitoring",
        "tips"    : ["Water regularly", "Use balanced fertilizer", "Monitor weekly"],
        "color"   : (0, 200, 0)
    },
    "mild": {
        "status"  : "Early yellow spot detected",
        "action"  : "Apply neem oil spray immediately",
        "tips"    : ["Spray neem oil (5ml/L) every 7 days",
                     "Remove affected leaves",
                     "Avoid overhead watering"],
        "color"   : (0, 200, 255)
    },
    "moderate": {
        "status"  : "Moderate yellow spot damage",
        "action"  : "Apply copper-based fungicide",
        "tips"    : ["Use copper oxychloride (3g/L)",
                     "Spray every 5 days for 3 weeks",
                     "Improve field drainage",
                     "Add potassium fertilizer"],
        "color"   : (0, 165, 255)
    },
    "severe": {
        "status"  : "Severe yellow spot infection",
        "action"  : "Immediate chemical intervention required",
        "tips"    : ["Apply Mancozeb (2.5g/L) + Carbendazim (1g/L)",
                     "Remove and destroy infected plants",
                     "Do not compost infected material",
                     "Consult agricultural officer",
                     "Consider crop rotation next season"],
        "color"   : (0, 0, 255)
    }
}

def preprocess(img_path):
    img = keras_image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = keras_image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def make_gradcam(model, img_array, last_conv="Conv_1"):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        loss = preds[:, pred_index]

    grads     = tape.gradient(loss, conv_out)
    pooled    = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out  = conv_out[0]
    heatmap   = conv_out @ pooled[..., tf.newaxis]
    heatmap   = tf.squeeze(heatmap).numpy()
    heatmap   = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap /= heatmap.max()
    return heatmap, preds.numpy()[0]

def overlay_heatmap(img_path, heatmap):
    orig = cv2.imread(img_path)
    orig = cv2.resize(orig, (IMG_SIZE, IMG_SIZE))
    hmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    hmap = np.uint8(255 * hmap)
    hmap = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
    result = cv2.addWeighted(orig, 0.6, hmap, 0.4, 0)
    return orig, result

def predict_and_explain(img_path, model_path="models/best_model.keras"):
    model     = load_model(model_path)
    img_array = preprocess(img_path)
    heatmap, preds = make_gradcam(model, img_array)
    pred_class = CLASSES[np.argmax(preds)]
    confidence = float(np.max(preds)) * 100
    orig, overlaid = overlay_heatmap(img_path, heatmap)
    treatment = TREATMENT[pred_class]
    return {
        "class"     : pred_class,
        "confidence": confidence,
        "original"  : orig,
        "heatmap"   : overlaid,
        "treatment" : treatment
    }