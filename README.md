# 100 Sports Image Classification (Deep Learning)

Classifying images into **100 sports** with convolutional neural networks built from scratch in TensorFlow/Keras.

## Dataset
[Sports Classification](https://www.kaggle.com/datasets/gpiosenka/sports-classification) on Kaggle: images of 100 sports, already split into train, validation and test folders (500 test images). The notebook downloads it with `kagglehub`.

## What the notebook does
1. Downloads the dataset and explores the class balance and sample images.
2. Loads images lazily with a `tf.data` generator, resized to 224×224 and normalized.
3. Trains three CNN architectures from scratch, with early stopping, learning-rate reduction and checkpointing:
   - **Basic CNN**
   - **Deeper CNN**
   - **Residual-inspired CNN** (skip connections)
4. Evaluates each model on the test split (accuracy, classification report, confusion matrix) and compares them.

## Results
Training from scratch on 100 classes is hard. In the saved run, the best validation accuracy was about **21%** for both the deeper and the residual-inspired CNN, against 1% for random guessing; the basic CNN stopped early at about 4%. The residual model reached about 43% training accuracy, so it was starting to overfit.

## Next steps
- Transfer learning from an ImageNet backbone (for example EfficientNet or ResNet50), which usually reaches far higher accuracy on this dataset
- Stronger data augmentation
- Report the test-set comparison table in this README

## How to run
```bash
git clone https://github.com/AliBadran716/100-Sports-Image-Classification-DL.git
cd 100-Sports-Image-Classification-DL
pip install -r requirements.txt
jupyter notebook AI_ML_Ali_Badran_Task_5.ipynb
```
`kagglehub` needs Kaggle credentials (`~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables). A GPU is strongly recommended.

## License
Code under the [MIT License](LICENSE). The dataset keeps its own license on Kaggle.
