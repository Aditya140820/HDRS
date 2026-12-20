"""
DL: Handwritten Digit Recognition System
CNN (TensorFlow/Keras) + Streamlit UI
Run:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

DATASET_PATH = "digits_dataset.csv"
MODEL_PATH = "digit_model.keras"
SAMPLE_SIZE = 10000  # rows in the CSV (keeps file ~20 MB, GitHub-friendly)

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="🔢", layout="wide")


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def create_dataset():
    """Export a random MNIST subset to CSV (label + 784 pixel columns)."""
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    rng = np.random.default_rng(42)
    idx = rng.choice(len(x_train), SAMPLE_SIZE, replace=False)
    df = pd.DataFrame(
        x_train[idx].reshape(SAMPLE_SIZE, -1),
        columns=[f"pixel{i}" for i in range(784)],
    )
    df.insert(0, "label", y_train[idx])
    df.to_csv(DATASET_PATH, index=False)


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    if not os.path.exists(DATASET_PATH):
        create_dataset()
    df = pd.read_csv(DATASET_PATH)
    X = df.drop("label", axis=1).values.astype("float32") / 255.0
    X = X.reshape(-1, 28, 28, 1)
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return df, X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


class StreamlitProgress(callbacks.Callback):
    def __init__(self, total_epochs, bar, text):
        super().__init__()
        self.total = total_epochs
        self.bar = bar
        self.text = text

    def on_epoch_end(self, epoch, logs=None):
        self.bar.progress((epoch + 1) / self.total)
        self.text.text(
            f"Epoch {epoch + 1}/{self.total} | "
            f"acc: {logs['accuracy']:.4f} | val_acc: {logs['val_accuracy']:.4f}"
        )


@st.cache_resource(show_spinner=False)
def load_trained_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None


# ----------------------------------------------------------------------------
# Image preprocessing (makes uploaded photos look like MNIST digits)
# ----------------------------------------------------------------------------
def preprocess_image(img, auto_invert=True):
    img = img.convert("L")
    if auto_invert and np.array(img).mean() > 127:  # dark digit on light paper
        img = ImageOps.invert(img)
    arr = np.array(img)

    coords = np.argwhere(arr > 30)
    if coords.size == 0:
        return None
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    digit = arr[y0:y1, x0:x1]

    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    digit_img = Image.fromarray(digit).resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit_img, ((28 - new_w) // 2, (28 - new_h) // 2))
    return np.array(canvas).astype("float32") / 255.0


def show_prediction(model, arr):
    probs = model.predict(arr.reshape(1, 28, 28, 1), verbose=0)[0]
    digit = int(np.argmax(probs))
    c1, c2 = st.columns([1, 2])
    with c1:
        st.image(arr, caption="Processed 28x28 input", width=200, clamp=True)
        st.success(f"Predicted digit: **{digit}**  ({probs[digit] * 100:.1f}% confidence)")
    with c2:
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=range(10)))


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🔢 Handwritten Digit Recognition System")
st.caption("Deep Learning project | CNN built with TensorFlow/Keras | UI with Streamlit")

df, X_train, X_test, y_train, y_test = load_data()
model = load_trained_model()

st.sidebar.header("Project Info")
st.sidebar.write(f"**Dataset rows:** {len(df):,}")
st.sidebar.write(f"**Training samples:** {len(X_train):,}")
st.sidebar.write(f"**Test samples:** {len(X_test):,}")
st.sidebar.write("**Model status:** " + ("✅ Trained" if model else "❌ Not trained yet"))

tab1, tab2, tab3, tab4 = st.tabs(["📘 Overview", "🏋️ Train Model", "📊 Evaluate", "✍️ Predict"])

# ---- Overview ---------------------------------------------------------------
with tab1:
    st.subheader("About the project")
    st.write(
        "This system recognises handwritten digits (0-9) using a Convolutional "
        "Neural Network (CNN). The dataset is a 10,000-image subset of MNIST stored "
        "as a CSV file (one `label` column and 784 pixel columns for each 28x28 image)."
    )
    st.subheader("Dataset preview")
    st.dataframe(df.iloc[:, :12].head(10))
    st.subheader("Class distribution")
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.countplot(x=df["label"], ax=ax, color="#4C78A8")
    ax.set_xlabel("Digit")
    st.pyplot(fig)
    st.subheader("Sample images")
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(df.iloc[i, 1:].values.reshape(28, 28), cmap="gray")
        ax.set_title(int(df.iloc[i, 0]))
        ax.axis("off")
    st.pyplot(fig)

# ---- Train ------------------------------------------------------------------
with tab2:
    st.subheader("Train the CNN")
    epochs = st.slider("Epochs", 3, 30, 10)
    batch_size = st.select_slider("Batch size", options=[32, 64, 128, 256], value=128)

    if st.button("🚀 Start Training", type="primary"):
        net = build_model()
        bar = st.progress(0.0)
        text = st.empty()
        history = net.fit(
            X_train, y_train,
            epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=0,
            callbacks=[
                StreamlitProgress(epochs, bar, text),
                callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                        restore_best_weights=True),
            ],
        )
        net.save(MODEL_PATH)
        load_trained_model.clear()
        st.success("Training complete. Model saved.")

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot(history.history["accuracy"], label="Train")
        ax[0].plot(history.history["val_accuracy"], label="Validation")
        ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
        ax[1].plot(history.history["loss"], label="Train")
        ax[1].plot(history.history["val_loss"], label="Validation")
        ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
        st.pyplot(fig)
        st.info("Reload the page (or switch tabs) to use the new model in the other tabs.")

    with st.expander("Model architecture"):
        lines = []
        build_model().summary(print_fn=lambda s: lines.append(s))
        st.code("\n".join(lines))

# ---- Evaluate ---------------------------------------------------------------
with tab3:
    st.subheader("Model evaluation on unseen test data")
    if model is None:
        st.warning("Train the model first in the 'Train Model' tab.")
    else:
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        m1, m2 = st.columns(2)
        m1.metric("Test Accuracy", f"{acc * 100:.2f}%")
        m2.metric("Test Loss", f"{loss:.4f}")

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

        st.write("**Classification report**")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3))

        st.write("**Confusion matrix**")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d",
                    cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

        wrong = np.where(y_pred != y_test)[0][:10]
        if len(wrong):
            st.write("**Some misclassified examples**")
            fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
            for ax, i in zip(axes.flat, wrong):
                ax.imshow(X_test[i].reshape(28, 28), cmap="gray")
                ax.set_title(f"True {y_test[i]} / Pred {y_pred[i]}", fontsize=9)
                ax.axis("off")
            st.pyplot(fig)

# ---- Predict ----------------------------------------------------------------
with tab4:
    st.subheader("Predict a digit")
    if model is None:
        st.warning("Train the model first in the 'Train Model' tab.")
    else:
        mode = st.radio("Input source", ["Upload an image", "Random test sample"],
                        horizontal=True)

        if mode == "Upload an image":
            st.caption("Tip: write ONE digit with a thick pen on plain paper, take a clear photo, and upload it.")
            auto_invert = st.checkbox("Auto-invert (dark digit on light background)", value=True)
            file = st.file_uploader("Upload PNG/JPG", type=["png", "jpg", "jpeg"])
            if file:
                img = Image.open(file)
                st.image(img, caption="Uploaded image", width=250)
                arr = preprocess_image(img, auto_invert)
                if arr is None:
                    st.error("No digit detected. Try a clearer image.")
                else:
                    show_prediction(model, arr)
        else:
            if "idx" not in st.session_state:
                st.session_state.idx = 0
            if st.button("🎲 Pick random test image"):
                st.session_state.idx = int(np.random.randint(len(X_test)))
            i = st.session_state.idx
            st.write(f"Actual label: **{y_test[i]}**")
            show_prediction(model, X_test[i].reshape(28, 28))
