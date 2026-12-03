import urllib.request, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import models

HERE = Path(__file__).parent
DATA = HERE / "data"
IMAGES = DATA / "images_full"
BASE = "https://huggingface.co/datasets/Matthijs/snacks/resolve/main/"


def fetch(name):
    target = DATA / name
    if not target.exists():
        DATA.mkdir(exist_ok=True)
        part = DATA / (name + ".part")
        urllib.request.urlretrieve(BASE + name, part)
        part.rename(target)
    return target


def train_paths():
    done = IMAGES / ".complete"
    found = sorted((IMAGES / "data" / "train").rglob("*.jpg"))
    if len(found) < 4800 and not done.exists():  # missing or partly extracted
        with zipfile.ZipFile(fetch("images.zip")) as z:
            z.extractall(IMAGES, [n for n in z.namelist() if not n.startswith("__MACOSX")])
        done.touch()
        found = sorted((IMAGES / "data" / "train").rglob("*.jpg"))
    return found


def load_rgb(src):
    return ImageOps.exif_transpose(Image.open(src)).convert("RGB")


@st.cache_resource
def load_model():
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()
    return model.eval(), weights.transforms()


@torch.inference_mode()
def embed(images):
    model, tf = load_model()
    out = model(torch.stack([tf(im) for im in images]))
    return torch.nn.functional.normalize(out, dim=1).numpy()


@st.cache_resource(show_spinner="Building the image index (first start takes several minutes)...")
def build_index():
    paths = train_paths()
    feats = np.concatenate([embed([load_rgb(p) for p in paths[i:i + 32]])
                            for i in range(0, len(paths), 32)])
    return paths, feats


@st.cache_data
def load_credits():
    return pd.read_csv(fetch("credits.csv"), dtype=str).fillna("")


def credit_for(path):
    table = load_credits()
    hit = table[table.agg(" | ".join, axis=1).str.contains(path.stem, regex=False)]
    return " | ".join(hit.iloc[0]) if len(hit) else "See credits.csv"


st.set_page_config(page_title="Snack Visual Search", layout="wide")
st.title("Snack Visual Search")
st.write("Upload a snack photo to see the 5 most similar images.")

paths, feats = build_index()
upload = st.file_uploader("Snack photo", type=["jpg", "jpeg", "png"])

if upload:
    query = load_rgb(upload)
    st.image(query, caption="Your image", width=300)
    scores = feats @ embed([query])[0]
    for col, i in zip(st.columns(5), np.argsort(-scores)[:5]):
        col.image(load_rgb(paths[i]), use_container_width=True)
        col.markdown(f"**{paths[i].parent.name}** ({scores[i]:.2f})")
        col.caption(credit_for(paths[i]))
