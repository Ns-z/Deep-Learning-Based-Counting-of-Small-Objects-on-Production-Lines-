<h1 align="center">Counting Small Objects with Deep Learning</h1>
<p align="center"><strong>Raspberry Pi 5 · OpenCV · SSD MobileNet · TensorFlow Lite</strong><br>
Gebze Technical University &nbsp; / &nbsp; Electronics Engineering &nbsp; / &nbsp; 2024</p>

## Project Overview

I designed and built a camera-based conveyor prototype to automate the counting of small, high-value parts with irregular shapes that need to be counted individually. I used nuts and screws as sample parts to test the design.

The main idea was to use the same conveyor line to teach the system what a new part looks like and then count it automatically. First, a sample part passes under the camera several times. The software captures images and automatically generates bounding box labels. I used these images to train a detector in Google Colab, then loaded the model onto the Raspberry Pi 5 on the same conveyor.

This way, the camera sees the parts from the same angle, under the same lighting and against the same background during both data collection and counting.

<table>
<tr><td width="68%" align="center"><img src="images/conveyor.png" width="100%" alt="Conveyor prototype with the camera mounted above the belt"></td>
<td width="32%" align="center"><img src="images/count.jpeg" width="100%" alt="Three nuts detected in a camera frame"></td></tr>
<tr><td align="center"><b>Conveyor prototype</b></td><td align="center"><b>Counting test</b></td></tr>
</table>

| Training run | Detector input | Training steps | Deployment |
| :---: | :---: | :---: | :---: |
| **SSD MobileNet V2 FPNLite** | **320 × 320 px** | **6,000** | **Raspberry Pi 5** |

[Workflow](#workflow) · [Bounding boxes](#bounding-boxes) · [Model training](#model-training) · [Deployment](#deployment) · [Counting](#counting) · [Hardware](#hardware) · [Interface](#interface) · [Results](#results) · [Project files](#project-files)

## Workflow

I used the conveyor twice. First, I passed one part at a time under the camera to build a dataset. After training, I tested the detector with several parts in the same frame.

```mermaid
flowchart TD
    A[Record conveyor passes] --> B[Extract frames]
    B --> C[Generate XML labels]
    C --> D[Train SSD MobileNet in Colab]
    D --> E[Export TensorFlow Lite model]
    E --> F[Load model on Raspberry Pi 5]
    G[Camera frame] --> H[Detect parts]
    F --> H
    H --> I[Filter boxes and count parts]
    style A fill:#103454,color:#fff,stroke:#4684af
    style D fill:#433878,color:#fff,stroke:#a89de6
    style I fill:#07594f,color:#fff,stroke:#37b9a8
```

| Stage | What happens | Output |
| :--- | :--- | :--- |
| **01 · Capture** | Enter the part name and number of passes. The motor runs during recording. | MP4 videos |
| **02 · Sample** | Extract 10 frames from each recording. | Training images |
| **03 · Label** | Find the largest outer contour and add a margin around it. | XML annotations |
| **04 · Split** | Shuffle the samples and divide them into roughly 70% training, 20% validation and 10% testing. | ZIP archive |
| **05 · Train** | Fine-tune SSD MobileNet in Google Colab and convert the model for the Pi. | `.tflite` model |

### Recording a pass

I used the camera above the belt for both data collection and testing. This kept the viewing angle and background consistent. With the camera fixed, I could change how a part entered the frame by placing it at a different angle on the belt.

The **Export Data** button starts the recording sequence. For each pass, the application starts the motor, records a 10-second clip and extracts up to 10 frames. It uses the length of the video to calculate the interval between samples.

For example, a 300-frame video gives an interval of 30 frames. The program picks frames 0, 30, 60 and so on through 270. This gives me different positions of the same part without saving every frame.

| Example with three passes | Value |
| :--- | :--- |
| Part name | `somun` (nut) |
| Recorded clips | `somun_1.mp4`, `somun_2.mp4`, `somun_3.mp4` |
| Sampled images | Up to 30 JPEG files |
| Example image and label | `somun_1_frame_0.jpg` and `somun_1_frame_0.xml` |

## Bounding boxes

### How I generated the training labels

These four images follow the same nut through the OpenCV pipeline.

| 01 · Camera frame | 02 · Canny edges | 03 · Binary mask | 04 · Bounding box |
| :---: | :---: | :---: | :---: |
| ![Nut on the belt](images/frame.jpeg) | ![Inner and outer edges](images/edges.jpeg) | ![Connected edges](images/mask.jpeg) | ![Green rectangle around the nut](images/box.jpeg) |

**Why use the outer contour?** The hole in a nut creates a second edge. Retrieving only external contours lets the program ignore that inner ring. It then selects the largest contour by area, which works best when one part stands out against the belt.

| OpenCV operation | Setting | Purpose |
| :--- | :--- | :--- |
| Grayscale and Gaussian blur | 5 × 5 kernel | Reduce noise before finding edges |
| Canny | 50 / 150 | Find sharp changes in brightness |
| Dilation and erosion | 2 passes / 1 pass | Close small gaps and thin the edges again |
| Otsu thresholding | Binary mask | Separate the edge pixels from the background |
| External contours | Largest area | Select one part for labeling |
| `boundingRect` | 25 px margin on each side | Save the box corners in XML |

### Where the rectangle starts and ends

OpenCV returns the top-left corner `(x, y)`, width `w` and height `h`. The image origin is at the top left. Adding 25 pixels on each side makes the saved box 50 pixels wider and taller.

![Diagram of the tight rectangle around a nut and the padded XML coordinates](images/geometry.svg)

For example, a box at **(100, 80)** with a size of **60 × 40 px** becomes **(75, 55)** to **(185, 145)** in the XML file.

> The green rectangles above are examples from the project report. The export script saves the coordinates separately, leaving the training images unmarked.

### From a rectangle to a training example

<table>
<tr><td width="30%"><img src="images/screw.jpeg" width="100%" alt="A horizontal screw enclosed by an OpenCV rectangle"></td>
<td width="70%"><b>What changes when the part is a screw?</b>
<p>A nut usually produces a nearly square box. A screw lying across the belt produces a much wider one. I used the same contour method for both shapes because the width and height come directly from the outline.</p>
<p>The screw is an example of automatic labeling. The training run included in this repository uses one class, <code>somun</code>, the Turkish word for nut.</p></td></tr>
</table>

The XML file links the image name to the class and two opposite corners of the box. Here is the object entry for the numerical example above.

```xml
<object>
  <name>somun</name>
  <bndbox>
    <xmin>75</xmin>
    <ymin>55</ymin>
    <xmax>185</xmax>
    <ymax>145</ymax>
  </bndbox>
</object>
```

## Model training

**[Open the original training notebook](Custom_obj_detection.ipynb)**

I used Google Colab for training and the Raspberry Pi for collecting images and running the exported model. The notebook contains the data preparation functions, training configuration, console logs and TensorFlow Lite export steps.

### 1. Prepare the dataset

After uploading the ZIP file, I extracted it into `/content/images/`. Each image has a matching XML file. The notebook reads the annotations into a table so that the image dimensions, class and box coordinates are available together.

```mermaid
flowchart TD
    A[Image and XML pairs] --> B[CSV annotation table]
    B --> C[Normalize box coordinates]
    C --> D[Encode image and label]
    D --> E[TFRecord examples]
    F[Class name: somun] --> G[Label map: ID 1]
    G --> H[SSD training pipeline]
    E --> H
    style H fill:#07594f,color:#fff,stroke:#37b9a8
```

| File format | What I use it for |
| :--- | :--- |
| JPEG | The original pixels from a sampled frame |
| XML | A label and box coordinates for an individual image |
| CSV | A table of annotations for a dataset split |
| TFRecord | Encoded images and their numerical labels for TensorFlow |
| `labelmap.pbtxt` | The link between the class name and its numeric ID |

### 2. Normalize the coordinates

Pixel coordinates depend on image size. To describe a box as a fraction of the image, the notebook divides horizontal coordinates by the image width and vertical coordinates by the image height.

For the example box above, assume the original frame is **400 × 300 pixels**.

| Corner | Pixel position | Normalized position |
| :--- | :--- | :--- |
| Top left | (75, 55) | (0.1875, 0.1833) |
| Bottom right | (185, 145) | (0.4625, 0.4833) |

The left edge is 18.75% of the way across the original image. After resizing to the 320-pixel model input, that same edge sits at pixel 60. This is how the image and its label stay aligned during resizing.

### 3. Fine-tune the detector

I started with a detector pretrained on COCO. MobileNet V2 extracts features from the image, and FPNLite combines features at different scales. This matters for small parts because a nut may occupy only a small area of the camera frame. The SSD detection head predicts a location and a score for each candidate box.

| Training setting | Notebook value |
| :--- | :--- |
| TensorFlow Object Detection API model | `ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8` |
| Starting weights | COCO 2017 detection checkpoint |
| Input resolution | 320 × 320 pixels |
| Object classes | 1 · `somun` |
| Batch size | 16 |
| Training steps | 6,000 |
| Training script | `model_main_tf2.py` |
| Monitoring | TensorBoard and console logs |

I edited the pipeline configuration to point to the label map, checkpoint and dataset files. I then set the class count, batch size and training steps before starting the run.

### 4. Read the training log

![Total training loss at 100-step intervals from step 100 to 6000](images/training.png)

I plotted the 60 recorded values from the notebook, one every 100 steps. Total loss went from **0.2701 at step 100** to **0.1374 at step 6,000**. The curve shows how the training objective changed. I evaluated counting separately on the conveyor.

| Loss at step 6,000 | Value | What it measures |
| :--- | ---: | :--- |
| Classification | 0.02067 | Error in the predicted class scores |
| Localization | 0.00738 | Difference between predicted and labeled boxes |
| Regularization | 0.10940 | Penalty applied to the model weights |
| **Total** | **0.13745** | **Combined training objective** |

## Deployment

### Export from Colab

After training, I used the final checkpoint and the pipeline configuration to export a TensorFlow SavedModel. I set the export limit to **10 detections per frame**. The TensorFlow Lite converter then created the file used by the Raspberry Pi application.

```mermaid
flowchart LR
    A[Checkpoint] --> C[SavedModel]
    B[Pipeline config] --> C
    C --> D[TFLite converter]
    D --> E[detect.tflite]
    E --> F[Pi interpreter]
    style E fill:#07594f,color:#fff,stroke:#37b9a8
```

The last notebook cell packages the following outputs in `custom_model_lite.zip`.

| Generated file | Role |
| :--- | :--- |
| `detect.tflite` | Model loaded by the desktop interface on the Pi |
| `labelmap.txt` | Class names, one per line |
| `labelmap.pbtxt` | TensorFlow class IDs and names |
| `pipeline_file.config` | Settings used for the model and training run |
| `saved_model/` | TensorFlow model used in the conversion step |

### Process a camera frame on the Pi

1. **Load the model.** The application creates a TensorFlow Lite interpreter, allocates tensors and reads the input shape and data type.
2. **Prepare the image.** Convert the color channels to RGB, resize the frame to the model input and add a batch dimension.
3. **Scale the pixels.** For a floating-point input, the application uses `(pixel - 127.5) / 127.5`. A black pixel maps to −1 and a white pixel maps to +1.
4. **Read the predictions.** The model returns box coordinates, class IDs and confidence scores.
5. **Map boxes back to the camera view.** Multiply the horizontal values by the original frame width and the vertical values by its height.

## Counting

During testing, SSD MobileNet predicts several boxes in a frame. Each prediction has a confidence score. The counting logic uses the overlap between boxes to decide whether two predictions refer to the same part.

<table>
<tr><td width="40%" align="center"><img src="images/test.png" width="100%" alt="Three nuts with separate detection boxes"></td>
<td width="60%">
<h3>How overlap affects the count</h3>
<p><b>Intersection over Union (IoU)</b> is the area shared by two boxes divided by the total area they cover.</p>
<p>For example, if two boxes share 600 pixels and together cover 1,000 pixels, their IoU is <b>0.60</b>. The routine treats them as one part.</p>
<p>With no overlap, the IoU is <b>0</b>. Both boxes can count as separate parts.</p>
</td></tr>
</table>

```mermaid
flowchart TD
    A[Next prediction] --> B{Score above 0.99?}
    B -->|No| C[Skip prediction]
    B -->|Yes| D[Convert coordinates to pixels]
    D --> E{Best IoU above 0.30?}
    E -->|Yes| F[Update matching box]
    E -->|No| G[Add a new box]
    F --> H[Keep current count]
    G --> I[Increase count by one]
    style C fill:#663445,color:#fff,stroke:#db8597
    style H fill:#103454,color:#fff,stroke:#4684af
    style I fill:#07594f,color:#fff,stroke:#37b9a8
```

These thresholds come from the Python script. The diagram describes the intended logic for a single frame. Counting every part that passes a fixed point on the belt would also require tracking between frames.

## Hardware

```mermaid
flowchart LR
    A[Pi Camera] -->|Frames| B[Raspberry Pi 5]
    B -->|GPIO| C[L298N driver]
    D[12 V supply] --> C
    C --> E[NEMA 17 motor]
    E --> F[Conveyor belt]
    style B fill:#103454,color:#fff,stroke:#4684af
    style C fill:#07594f,color:#fff,stroke:#37b9a8
```

| Component | Role in the prototype |
| :--- | :--- |
| Raspberry Pi 5 | Runs the camera, Python interface and TensorFlow Lite model |
| Raspberry Pi Camera | Captures the belt from above |
| L298N driver | Receives control signals from GPIO 19, 20, 26 and 21 |
| NEMA 17 HS3401 | Turns the drive roller |
| 12 V DC supply | Powers the motor driver and lighting |

### Motor control sequence

I used four GPIO outputs to control the L298N. Each row shows one state in the sequence passed to the stepper motor class. A value of 1 means the GPIO output is high.

| State | GPIO 19 | GPIO 20 | GPIO 26 | GPIO 21 |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 0 | 1 | 0 |
| 2 | 1 | 0 | 0 | 1 |
| 3 | 0 | 1 | 0 | 1 |
| 4 | 0 | 1 | 1 | 0 |

Repeating the sequence turns the motor and moves the belt. The camera looks down at a fixed area, so the belt motion brings each part into view. The LED strip lights the belt from a consistent position.

## Interface

<table>
<tr><td width="56%"><img src="images/interface.png" width="100%" alt="Tkinter application showing the preview area and control panel"></td>
<td width="44%">
<p><b>1 · Enable Camera</b><br>Check the belt position and focus.</p>
<p><b>2 · Export Data</b><br>Enter a part name and the number of passes to record.</p>
<p><b>3 · Browse / Select Model</b><br>Import a trained model and load it from the list.</p>
<p><b>4 · Run Motor / Stop Motor</b><br>Control belt movement manually.</p>
<p><b>5 · Reset Count</b><br>Clear the displayed value.</p>
</td></tr>
</table>

## Results

| Prototype test | Reported success rate |
| :--- | ---: |
| Locating a part and generating its training label | **75%** |
| Counting parts the model was trained to recognize | **85%** |

These figures come from my 2024 prototype tests. Camera focus and motion blur made the biggest difference when preparing labels. If a part moved too quickly, its outline became harder to separate from the belt. Changing the edge thresholds helped, but different parts needed different settings.

## Project files

| File | What to look for |
| :--- | :--- |
| [Custom_obj_detection.ipynb](Custom_obj_detection.ipynb) | Colab training run, preprocessing, model configuration, logs and export |
| [detect_appE.py](detect_appE.py) | Camera preview, automatic annotation, model selection and counting logic |
| [gpiostepper.py](gpiostepper.py) | GPIO output sequence and step timing |
| [zipleme.py](zipleme.py) | Dataset shuffling, splitting and ZIP creation |
| [images/](images/) | Prototype photos, test frames, coordinate diagram and training curve |

### Run the Raspberry Pi interface

Keep the three Python scripts in the same directory. The interface uses Python 3, Picamera2, OpenCV, NumPy, Pillow, Tkinter, GPIO Zero and TensorFlow. Check the GPIO order against the motor driver connections before starting the application.

```bash
python3 detect_appE.py
```

Use **Enable Camera** to check the view. Choose **Export Data** to collect images or **Browse** to import a trained `.tflite` file. Select the imported model in the list and click **Select Model**.

<details>
<summary><b>Training notebook guide</b></summary>

The notebook preserves the original 2024 Colab session, including its outputs. The first cells specify TensorFlow 2.8.0 and TensorFlow I/O 0.23.1. Use a compatible environment when repeating the experiment.

| Notebook section | Action |
| :--- | :--- |
| Setup | Prepare the TensorFlow Object Detection API and run the model builder test. |
| Upload | Supply a ZIP with `train/`, `validation/` and `test/` directories. |
| Data conversion | Keep the training output at `/content/train.tfrecord`. Set `output_path = '/content/val.tfrecord'` before the validation conversion so each split has its own file. |
| Configuration | Match the class name in the XML files to the label map. Set the checkpoint, batch size and step count. |
| Training | Start TensorBoard and run the training cell. |
| Export | Run the last two export cells and download `custom_model_lite.zip`. |

The dataset and trained weights are separate inputs and outputs of the experiment. The repository includes the notebook and its saved training logs.

</details>

---

## Author

**[Enes Gazioğlu](https://github.com/Ns-z)**  
Electronics Engineer  
Gebze Technical University

Developed as my undergraduate graduation project in 2024.
