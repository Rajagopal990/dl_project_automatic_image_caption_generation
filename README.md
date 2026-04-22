# Automatic Image Captioning System

Deep learning project for automatic image caption generation using:
- CNN object detection and feature extraction
- ANN label prediction
- GAN-based feature augmentation
- LSTM caption generation
- Prompt-based caption refinement

## Project Structure

```text
AutoImageCaption/
|-- ann_label_predictor.py
|-- cnn_object_detector.py
|-- lstm_caption_generator.py
|-- prompt_engineer.py
|-- gan_cnn_pipeline.py
|-- train.py
|-- main.py
|-- dashboard.py
|-- requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Optional CUDA install:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Run The Project In Dashboard

Start the dashboard:

```bash
python main.py
```

or directly with Streamlit:

```bash
streamlit run dashboard.py
```

The dashboard lets you:
- start the app first and upload an image after the dashboard opens
- run caption generation from the browser
- see the output image inside the dashboard
- view a final caption that states the subject, what the subject is doing, and where the subject is present
- view detected class, labels, raw caption, and refined base caption
- download the generated output image

The output image is also saved locally as `*_dashboard_output.png`.

## Train The Models

```bash
python train.py
```

This saves checkpoints into `checkpoints/`.

## Command Line Inference

```bash
python main.py --dashboard
python main.py --image path/to/your/image.jpg
python main.py --image myimage.jpg --no-pe
python main.py --image myimage.jpg --no-plot
```

## Test Individual Modules

```bash
python ann_label_predictor.py
python cnn_object_detector.py
python lstm_caption_generator.py
python prompt_engineer.py
python gan_cnn_pipeline.py
```

## Dashboard Output

The dashboard now keeps the project output in one place:
- uploaded image preview
- captioned output image with bounding box
- final structured caption with subject, action, and location
- refined base caption
- raw caption
- top predicted labels
- refinement mode and optional creative caption
