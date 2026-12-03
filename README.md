# 🍿 Image Similarity Search for Visual Product Discovery

A visual search tool that retrieves the 5 snack images most similar to a query image. 🔍

🔗 **Repository:** https://github.com/zekramohamed140/snack-image-similarity

🚀 **Live demo:** https://snack-image-similarity-nzmczgpa3s5ywdwfgbqdop.streamlit.app

## 🧠 Methods
- **Baseline:** HSV color histogram (bin count chosen on the validation split)
- **Embeddings:** pretrained ResNet-50 and EfficientNet-B0 from `torchvision`
- **Similarity:** cosine similarity on L2-normalized vectors
- **Bonus:** two embedding models compared, plus FAISS nearest-neighbor search

## 📦 Dataset
[Matthijs/snacks](https://huggingface.co/datasets/Matthijs/snacks), 20 classes.
`train` builds the index, `val` is used for tuning and `test` for evaluation.

Image authors and licenses are listed in [`credits.csv`](credits.csv).

## 📊 Evaluation
**Precision@5:** the share of the 5 retrieved images that have the same class as the query,
averaged over all test images.

| Method | Precision@5 |
|---|---|
| Color histogram | TODO |
| ResNet-50 | TODO |
| EfficientNet-B0 | TODO |

Per-class scores are in [`results/precision_by_class.csv`](results/precision_by_class.csv).

## 🖼️ Sample results
Green titles are the same class as the query; red titles are a different class.

![ResNet-50 sample queries](results/samples_ResNet-50.png)

### ✅ Useful matches
![Useful matches](results/useful_matches.png)

### ❌ Failures
![Failures](results/failures.png)

## ⚙️ How to run
```bash
pip install torch torchvision pillow numpy pandas scikit-learn matplotlib faiss-cpu jupyter
```
1. Download `images.zip` and `credits.csv` from the dataset page into `data/`.
2. Extract the images and set the `IMAGES` and `CREDITS` paths in the data cell.
3. Open `snack_similarity_search.ipynb` and choose **Run All**.

Optional web demo:
```bash
pip install streamlit
streamlit run app.py
```

## ⚠️ Limitations
- Same class is only a proxy for visual relevance.
- The models are pretrained on ImageNet and not fine-tuned.
- Background, plates, hands and clutter can affect matches.
- Center cropping can cut off the product.
- Color histograms ignore shape and texture.
- The dataset is small, so results and speed may not carry over to a real product catalogue.

## 👩‍💻 Author
**Zekra Mohamed**

💼 [LinkedIn](https://www.linkedin.com/in/zekra-mohamed-02b481335/)
🐙 [GitHub](https://github.com/zekramohamed140)
