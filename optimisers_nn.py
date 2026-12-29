# 4_4_optimisers_app.py
# Streamlit app: Compare optimisers on the same 2D classification task with a small Keras MLP

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from matplotlib.colors import ListedColormap

st.set_page_config(page_title="NN Optimisers Comparison", layout="wide")
st.title("4.4 Optimisation Algorithms in NN Training")

# --- Data ---
X, y = make_moons(n_samples=1200, noise=0.25, random_state=7)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=7)

sc = StandardScaler()
Xtr = sc.fit_transform(Xtr)
Xte = sc.transform(Xte)

# --- Sidebar ---
with st.sidebar:
    st.header("Training")
    epochs = st.slider("Epochs", 5, 200, 50, 5)
    batch = st.slider("Batch size", 16, 512, 128, 16)
    lr = st.slider("Learning rate", 1e-4, 1e-1, 1e-3, format="%.5f")
    optimizers = st.multiselect(
        "Choose optimisers to compare",
        ["sgd", "momentum", "rmsprop", "adam"],
        default=["sgd", "adam"]
    )
    hidden = st.text_input("Hidden sizes (e.g., 32,32)", value="32,32")
    activation = st.selectbox("Activation", ["relu", "tanh", "elu"], index=0)

def build_model(hidden_sizes, activation):
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(2,)))
    for h in hidden_sizes:
        model.add(keras.layers.Dense(h, activation=activation))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    return model

hidden_sizes = [int(x) for x in hidden.split(",") if x.strip().isdigit()]
if not hidden_sizes:
    hidden_sizes = [32, 32]

histories = {}
test_accs = {}

for opt_name in optimizers:
    if opt_name == "sgd":
        opt = keras.optimizers.SGD(learning_rate=lr)
    elif opt_name == "momentum":
        opt = keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    elif opt_name == "rmsprop":
        opt = keras.optimizers.RMSprop(learning_rate=lr)
    else:
        opt = keras.optimizers.Adam(learning_rate=lr)

    model = build_model(hidden_sizes, activation)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    h = model.fit(Xtr, ytr, epochs=epochs, batch_size=batch, validation_split=0.2, verbose=0)
    test_acc = model.evaluate(Xte, yte, verbose=0)[1]
    histories[opt_name] = h
    test_accs[opt_name] = test_acc

st.subheader("Test Accuracies")
for k, v in test_accs.items():
    st.write(f"- **{k.upper()}**: {v:.3f}")

# Plot loss curves
fig, ax = plt.subplots(figsize=(7,4))
for k, h in histories.items():
    ax.plot(h.history["val_loss"], label=f"{k} (val)")
ax.set_title("Validation Loss by Optimiser"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(True)
ax.legend()
st.pyplot(fig)

# Decision boundary for the last-trained model
st.caption("Tip: re-run with a single optimiser to see its decision boundary below.")
if histories:
    # rebuild a final model using the last optimiser for boundary viz
    last_opt = list(histories.keys())[-1]
    if last_opt == "sgd":
        opt = keras.optimizers.SGD(learning_rate=lr)
    elif last_opt == "momentum":
        opt = keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    elif last_opt == "rmsprop":
        opt = keras.optimizers.RMSprop(learning_rate=lr)
    else:
        opt = keras.optimizers.Adam(learning_rate=lr)
    model = build_model(hidden_sizes, activation)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, epochs=epochs, batch_size=batch, verbose=0)

    # grid
    cm_light = ListedColormap(["#FFEEEE", "#EEFFEE"])
    cm_bold = ["#CC0000", "#007700"]
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    XY = np.c_[xx.ravel(), yy.ravel()]
    XY = sc.transform(XY)
    Z = (model.predict(XY, verbose=0).ravel() > 0.5).astype(int)
    Z = Z.reshape(xx.shape)

    fig2, ax2 = plt.subplots(figsize=(6,5))
    ax2.contourf(xx, yy, Z, cmap=cm_light, alpha=0.7)
    ax2.scatter(X[:,0], X[:,1], c=y, s=15, edgecolor="k", cmap=ListedColormap(cm_bold))
    ax2.set_title(f"Decision Boundary ({last_opt.upper()})")
    st.pyplot(fig2)
