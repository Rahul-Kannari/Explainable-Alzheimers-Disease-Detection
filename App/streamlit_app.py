from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
import seaborn as sns
import cv2

st.set_page_config(page_title="Alzheimer Detection", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent / "model.h5"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()

# ---------------- CLASS LABELS ----------------
classes = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

# ---------------- PREPROCESS ----------------
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((128,128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def apply_preprocessing_and_segmentation(image):
    # Convert PIL Image to OpenCV format (numpy array)
    img_array = np.array(image.convert('RGB'))
    
    # 1. Grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 2. Preprocessing: Noise reduction and CLAHE (Contrast Enhancement)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    preprocessed_gray = clahe.apply(blurred)
    # Convert back to RGB for display
    preprocessed_rgb = cv2.cvtColor(preprocessed_gray, cv2.COLOR_GRAY2RGB)
    
    # 3. Segmentation: Otsu's Thresholding to find brain mask
    _, thresholded = cv2.threshold(preprocessed_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Apply morphological operations to clean up the mask
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    
    # Highlight segmented region on original image
    segmented = cv2.bitwise_and(img_array, img_array, mask=mask)
    
    return Image.fromarray(preprocessed_rgb), Image.fromarray(segmented)

# ---------------- GRAD-CAM ----------------
def get_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Rebuild the model functionally to avoid Keras Sequential 'output' bugs
    inputs = tf.keras.Input(shape=img_array.shape[1:])
    x = inputs
    last_conv_output = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            last_conv_output = x
            
    grad_model = tf.keras.Model(inputs, [last_conv_output, x])

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()

def draw_gradcam_overlay(img, heatmap, alpha=0.4):
    img_array = np.array(img.convert('RGB'))
    heatmap = np.uint8(255 * heatmap)

    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img_array.shape[1], img_array.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img_array * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    # Find contours for the most active regions to outline them
    _, thresholded = cv2.threshold(heatmap, 150, 255, cv2.THRESH_BINARY)
    thresholded = cv2.resize(thresholded, (img_array.shape[1], img_array.shape[0]))
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours (outline) in red (255, 0, 0)
    cv2.drawContours(superimposed_img, contours, -1, (255, 0, 0), 2)

    return Image.fromarray(superimposed_img)

# ---------------- UI ----------------
st.title("🧠 Alzheimer's Disease Detection System")

mode = st.radio("Select Mode", ["Single Image", "Multiple Images"])

# ---------------- SINGLE IMAGE ----------------
if mode == "Single Image":
    file = st.file_uploader("Upload MRI Image", type=["jpg","png","jpeg"])

    if file:
        image = Image.open(file)
        
        preprocessed_img, segmented_img = apply_preprocessing_and_segmentation(image)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with col2:
            st.image(preprocessed_img, caption="Preprocessed Image", use_container_width=True)
        with col3:
            st.image(segmented_img, caption="Segmented Brain", use_container_width=True)

        if st.button("Predict"):
            pred_array = preprocess_image(image)
            pred = model.predict(pred_array)
            idx = np.argmax(pred)
            conf = np.max(pred)*100

            st.success(f"Diagnosis: {classes[idx]}")
            st.info(f"Confidence: {conf:.2f}%")
            
            # Grad-CAM Visualization
            last_conv_layer_name = None
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer_name = layer.name
                    break
                    
            if last_conv_layer_name:
                heatmap = get_gradcam_heatmap(pred_array, model, last_conv_layer_name)
                gradcam_img = draw_gradcam_overlay(image, heatmap)
                st.write("### Model Focus Region")
                st.image(gradcam_img, caption="Areas influencing the prediction (Outlined)", width=400)

# ---------------- MULTIPLE IMAGE ----------------
elif mode == "Multiple Images":
    files = st.file_uploader("Upload Images", type=["jpg","png","jpeg"], accept_multiple_files=True)

    if files:
        results = []

        for file in files:
            image = Image.open(file)
            preprocessed_img, segmented_img = apply_preprocessing_and_segmentation(image)
            
            st.write(f"### {file.name}")
            
            pred_array = preprocess_image(image)
            pred = model.predict(pred_array)
            idx = np.argmax(pred)
            label = classes[idx]
            
            # Grad-CAM Visualization
            last_conv_layer_name = None
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer_name = layer.name
                    break
            
            if last_conv_layer_name:
                heatmap = get_gradcam_heatmap(pred_array, model, last_conv_layer_name)
                gradcam_img = draw_gradcam_overlay(image, heatmap)
            else:
                gradcam_img = image # fallback

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.image(image, caption="Original", use_container_width=True)
            with col2:
                st.image(preprocessed_img, caption="Preprocessed", use_container_width=True)
            with col3:
                st.image(segmented_img, caption="Segmented", use_container_width=True)
            with col4:
                st.image(gradcam_img, caption=f"Focus ({label})", use_container_width=True)

            results.append(label)
            st.write(f"{file.name} → **{label}**")

        # -------- BAR GRAPH --------
        st.subheader("Prediction Summary")

        summary = pd.Series(results).value_counts()

        fig, ax = plt.subplots()
        summary.plot(kind='bar', ax=ax, edgecolor='black')

        ax.set_title("Prediction Summary")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")

        st.pyplot(fig)




#fully working code
# import streamlit as st
# import tensorflow as tf
# from keras.models import load_model
# from PIL import Image
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import os

# # Load the pre-trained model
# model = load_model('model.h5')
# IMG_SIZE = (128, 128)

# # Custom CSS
# st.markdown(
#     """
#     <style>
#     .title {
#         margin-top:0px;
#         color: #FF5733;
#         font-size: 40px;
#         font-weight: bold;
#         text-align: center;
#         margin-bottom: 10px;
#     }
#     .text {
#         color: #EFA18A;
#         font-size: 20px;
#         font-weight: italic;
#         text-align: center;
#         margin-bottom: 20px;
#     }
#     .prediction {
#         color: #FF5733;
#         font-size: 24px;
#         font-weight: bold;
#         margin-bottom: 10px;
#         text-align: center;
#     }
#     </style>
#     """,
#     unsafe_allow_html=True
# )

# # Title
# st.markdown("<h1 class='title'>Alzheimer's Disease Prediction</h1>", unsafe_allow_html=True)
# st.markdown("<h1 class='text'>Alzheimer's Disease Prediction is a web application that utilizes a pre-trained deep learning model to predict the presence of Alzheimer's disease based on uploaded brain MRI images.</h1>", unsafe_allow_html=True)

# st.sidebar.title("Upload Image")
# st.sidebar.markdown("Please upload an image.")


# def preprocess_image(image):
#     img = image.convert('RGB')
#     img = img.resize((128, 128))
#     img_array = np.array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     return img_array


# def predict(image):
#     img_array = preprocess_image(image)
#     prediction = model.predict(img_array)
#     predicted_idx = np.argmax(prediction, axis=1)[0]
#     return predicted_idx


# upload_option = st.sidebar.radio("Upload Option", ["Upload Files", "Upload Folder Path", "Upload CSV"])

# if upload_option == "Upload Files":
#     uploaded_files = st.sidebar.file_uploader(label="", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)

#     if uploaded_files:
#         cols_per_row = 3
#         cols = st.columns(cols_per_row)
#         class_labels = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']

#         for i, file in enumerate(uploaded_files):
#             image = Image.open(file)
#             name = file.name
#             predicted_idx = predict(image)
#             predicted_label = class_labels[predicted_idx]

#             with cols[i % cols_per_row]:
#                 st.image(image, caption=name, width=200)
#                 st.markdown(f"<p class='prediction'>{predicted_label}</p>", unsafe_allow_html=True)
#     else:
#         st.sidebar.write("Please upload one or more images.")

# elif upload_option == "Upload Folder Path":
#     folder_path = st.sidebar.text_input("Enter folder path (e.g. C:/Users/you/images)")

#     if folder_path:
#         valid_ext = ['.jpg', '.jpeg', '.png']
#         image_files = [
#             os.path.join(folder_path, fname)
#             for fname in os.listdir(folder_path)
#             if os.path.splitext(fname)[1].lower() in valid_ext
#         ]

#         if image_files:
#             cols_per_row = 3
#             cols = st.columns(cols_per_row)
#             class_labels = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']

#             for i, filepath in enumerate(image_files):
#                 image = Image.open(filepath)
#                 name = os.path.basename(filepath)
#                 predicted_idx = predict(image)
#                 predicted_label = class_labels[predicted_idx]

#                 with cols[i % cols_per_row]:
#                     st.image(image, caption=name, width=200)
#                     st.markdown(f"<p class='prediction'>{predicted_label}</p>", unsafe_allow_html=True)
#         else:
#             st.warning("No images found in the folder.")
#     else:
#         st.sidebar.write("Please enter a folder path.")

# elif upload_option == "Upload CSV":
#     csv_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])

#     if csv_file is not None:
#         df = pd.read_csv(csv_file)
#         st.subheader("CSV Data Preview")
#         st.dataframe(df)

#         st.subheader("Graphical Representation")

#         if 'label' in df.columns or 'prediction' in df.columns:
#             col = 'label' if 'label' in df.columns else 'prediction'
#             counts = df[col].value_counts()
#             colors = ['#FF5733', '#FFA07A', '#FFD700', '#90EE90']

#             # Bar chart — full width
#             st.markdown("#### Bar Chart")
#             fig1, ax1 = plt.subplots(figsize=(10, 5))
#             ax1.bar(counts.index, counts.values, color=colors[:len(counts)])
#             ax1.set_title("Class Distribution – Bar Chart", fontsize=16, fontweight='bold')
#             ax1.set_xlabel("Class", fontsize=13)
#             ax1.set_ylabel("Count", fontsize=13)
#             ax1.tick_params(axis='x', rotation=15, labelsize=11)
#             ax1.tick_params(axis='y', labelsize=11)
#             plt.tight_layout()
#             st.pyplot(fig1)

#             # Pie + Horizontal bar side by side
#             st.markdown("#### Pie Chart & Horizontal Bar Chart")
#             fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

#             axes2[0].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
#                          colors=colors[:len(counts)], textprops={'fontsize': 12})
#             axes2[0].set_title("Pie Chart", fontsize=15, fontweight='bold')

#             axes2[1].barh(counts.index, counts.values, color=colors[:len(counts)])
#             axes2[1].set_title("Horizontal Bar Chart", fontsize=15, fontweight='bold')
#             axes2[1].set_xlabel("Count", fontsize=13)
#             axes2[1].tick_params(axis='y', labelsize=11)
#             axes2[1].tick_params(axis='x', labelsize=11)

#             plt.tight_layout()
#             st.pyplot(fig2)

#         else:
#             numeric_cols = df.select_dtypes(include='number').columns.tolist()
#             if numeric_cols:
#                 # Show 2 charts per row so they stay large and readable
#                 cols_per_row = 2
#                 for row_start in range(0, len(numeric_cols), cols_per_row):
#                     batch = numeric_cols[row_start:row_start + cols_per_row]
#                     fig, axes = plt.subplots(1, len(batch), figsize=(8 * len(batch), 5))
#                     if len(batch) == 1:
#                         axes = [axes]
#                     for ax, col in zip(axes, batch):
#                         ax.hist(df[col], bins=20, color='#FF5733', edgecolor='black')
#                         ax.set_title(f"Distribution of {col}", fontsize=14, fontweight='bold')
#                         ax.set_xlabel(col, fontsize=12)
#                         ax.set_ylabel("Frequency", fontsize=12)
#                         ax.tick_params(labelsize=11)
#                     plt.tight_layout()
#                     st.pyplot(fig)
#             else:
#                 st.warning("No numeric or label columns found to plot.")
#     else:
#         st.sidebar.write("Please upload a CSV file.")


































# # import streamlit as st
# # import tensorflow as tf
# # from keras.models import load_model
# # from PIL import Image
# # import numpy as np
# # import pandas as pd
# # import matplotlib.pyplot as plt

# # # Load the pre-trained model
# # model = load_model('model.h5')
# # # Define the image size for model input
# # IMG_SIZE = (128, 128)

# # # Set the app title and sidebar
# # # Add custom CSS for aesthetics
# # st.markdown(
# #     """
# #     <style>
# #     .title {
# #         margin-top:0px;
# #         color: #FF5733; /* Coral */
# #         font-size: 40px;
# #         font-weight: bold;
# #         text-align: center;
# #         margin-bottom: 10px;
# #     }
    
# #     .text {
# #         color: #EFA18A; /* Slate Gray */
# #         font-size: 20px;
# #         font-weight: italic;
# #         text-align: center;
# #         margin-bottom: 20px;
# #     }
    
# #     .uploaded-image {
# #         width: 100%;
# #         max-width: 500px;
# #         margin-bottom: 20px;
# #         border-radius: 10px;
# #         box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
# #     }
    
# #     .prediction {
# #         color: #FF5733; /* Coral */
# #         font-size: 24px;
# #         font-weight: bold;
# #         margin-bottom: 10px;
# #         text-align: center;
# #     }
    
# #     .confidence {
# #         color: #FF5600; /* Coral */
# #         font-size: 18px;
# #         margin-bottom: 20px;
# #         text-align: center;
# #     }
# #     </style>
# #     """,
# #     unsafe_allow_html=True
# # )

# # #st.set_option('deprecation.showPyplotGlobalUse', False)

# # # Display the title
# # st.markdown("<h1 class='title'>Alzheimer's Disease Prediction</h1>", unsafe_allow_html=True)
# # st.markdown("<h1 class='text'>Alzheimer's Disease Prediction is a web application that utilizes a pre-trained deep learning model to predict the presence of Alzheimer's disease based on uploaded brain ultrasound images. Users can upload an image through the sidebar and the app will process the image using the trained model.</h1>", unsafe_allow_html=True)

# # st.sidebar.title("Upload Image")
# # st.sidebar.markdown("Please upload an image.")


# # # def preprocess_image(image):
# # #     # plt.imsave('image2.jpg', image)
# # #     img_array = np.array(image)
# # #     rgb_image = np.repeat(img_array[:, :, np.newaxis], 3, axis=2)
# # #     img = Image.fromarray(img_array.astype('uint8'))


# # #     # img.save('output1.jpg')  # Save the image to a file

# # #     img_array = np.expand_dims(rgb_image, axis=0)
# # #     return img_array


# # def preprocess_image(image):
# #     img = image.convert('RGB')
# #     img = img.resize((128, 128))
# #     img_array = np.array(img)
# #     img_array = np.expand_dims(img_array, axis=0)
# #     return img_array



# # def predict(image):
# #     img_array = preprocess_image(image)
# #     prediction = model.predict(img_array)
# #     # print(prediction)
# #     predicted_idx = np.argmax(prediction, axis=1)[0]
# #     return predicted_idx

# # # Display the file uploader
# # #uploaded_file = st.sidebar.file_uploader(label="", type=['jpg', 'jpeg', 'png'])

# # upload_option = st.sidebar.radio("Upload Option", ["Upload Files", "Upload Folder Path", "Upload CSV"])

# # if upload_option == "Upload CSV":
# #     csv_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])
# #     if csv_file is not None:
# #         df = pd.read_csv(csv_file)
# #         st.subheader("CSV Data Preview")
# #         st.dataframe(df)

# #         st.subheader("Graphical Representation")

# #         # Count plot of predictions/labels
# #         if 'label' in df.columns or 'prediction' in df.columns:
# #             col = 'label' if 'label' in df.columns else 'prediction'
# #             counts = df[col].value_counts()
# #             fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# #             # Bar chart
# #             axes[0].bar(counts.index, counts.values, color=['#FF5733','#FFA07A','#FFD700','#90EE90'])
# #             axes[0].set_title("Bar Chart")
# #             axes[0].set_xlabel("Class")
# #             axes[0].set_ylabel("Count")
# #             axes[0].tick_params(axis='x', rotation=15)

# #             # Pie chart
# #             axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
# #                        colors=['#FF5733','#FFA07A','#FFD700','#90EE90'])
# #             axes[1].set_title("Pie Chart")

# #             # Horizontal bar chart
# #             axes[2].barh(counts.index, counts.values, color=['#FF5733','#FFA07A','#FFD700','#90EE90'])
# #             axes[2].set_title("Horizontal Bar Chart")
# #             axes[2].set_xlabel("Count")

# #             plt.tight_layout()
# #             st.pyplot(fig)

# #         else:
# #             # If no label column, plot all numeric columns
# #             numeric_cols = df.select_dtypes(include='number').columns.tolist()
# #             if numeric_cols:
# #                 fig, axes = plt.subplots(1, len(numeric_cols), figsize=(6 * len(numeric_cols), 5))
# #                 if len(numeric_cols) == 1:
# #                     axes = [axes]
# #                 for ax, col in zip(axes, numeric_cols):
# #                     ax.hist(df[col], bins=20, color='#FF5733', edgecolor='black')
# #                     ax.set_title(f"Distribution of {col}")
# #                     ax.set_xlabel(col)
# #                     ax.set_ylabel("Frequency")
# #                 plt.tight_layout()
# #                 st.pyplot(fig)
# #             else:
# #                 st.warning("No numeric or label columns found to plot.")
# #     else:
# #         st.sidebar.write("Please upload a CSV file.")


# # # Make predictions and display the result
# # # if uploaded_file is not None:
# # #     image = Image.open(uploaded_file)
# # #     st.image(image, caption='Uploaded Image', use_column_width=True)
    
# # #     predicted_idx = predict(image)
    
# # #     class_labels = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']
# # #     predicted_label = class_labels[predicted_idx]

# # #     st.markdown(f"<p class='prediction'>Prediction: {predicted_label}</p>", unsafe_allow_html=True)

# # # else:
# # #     st.sidebar.write("Please upload an image.")

# # if uploaded_file:
# #     cols_per_row = 3  # number of images per row
# #     cols = st.columns(cols_per_row)
# #     class_labels = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']

# #     for i, file in enumerate(uploaded_file):
# #         if isinstance(file, str):
# #             image = Image.open(file)
# #             name = os.path.basename(file)
# #         else:
# #             image = Image.open(file)
# #             name = file.name

# #         predicted_idx = predict(image)
# #         predicted_label = class_labels[predicted_idx]

# #         with cols[i % cols_per_row]:
# #             # st.image(image, caption=name, use_column_width=True)
# #             st.image(image, caption=name, width=200)
# #             st.markdown(f"<p class='prediction'>{predicted_label}</p>", unsafe_allow_html=True)
# # else:
# #     st.sidebar.write("Please upload images or enter a folder path.")


