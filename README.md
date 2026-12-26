# Autonomous car – vision module

Computer vision for a connected autonomous car, built as a final-year engineering project
(INSA Centre-Val de Loire, team of 4 students). I am in charge of the vision part: the car
sends camera images to a server, which detects stop signs and traffic lights and sends back
a driving decision.

## How it works

```
Camera + Arduino Uno R4 WiFi  --(JPEG images over HTTP)-->  server_cv.py
                                                               |
                                    YOLOv8n (ONNX, run with OpenCV cv2.dnn)
                                                               |
                         decision: go / slow / stop  +  annotated MJPEG video stream
                                                               |
                                              web interface used to drive the car
```

- **`server_cv.py`**: HTTP server. Receives images, runs object detection with a YOLOv8n
  model exported to ONNX and executed by OpenCV (`cv2.dnn`, no PyTorch needed at runtime),
  reads the colour of traffic lights and returns a `go` / `slow` / `stop` decision.
  It also streams the annotated images as MJPEG for the web interface. An option at launch
  saves every processed image with the decision taken, to see exactly what the program saw.
- **`test_client_cv.py`**: simulates the car while the real camera is not available.
  It sends images from a folder or from the PC webcam, degraded like the real camera would
  produce them (320×240, JPEG quality 40).
- **`build_image_bank.py`**: builds the bank of test images (stop signs, traffic lights,
  images without objects) used by the evaluation.
- **`evaluate_cv.py`**: test bench. Degrades the test images (resolution, JPEG
  compression, noise), runs the detection on each one and reports the success rate per class
  and per degradation profile. Annotated images are saved for review.
- **`resultats.csv`**: results of the latest evaluation.
- **`arduino_camera_client/`**: Arduino sketch for the car side (Arduino Uno R4 WiFi),
  which captures camera images and sends them to the server.

## Results

Evaluation on 71 images, profile 320×240, JPEG quality 40, noise 8:

| Class | Detected |
|---|---|
| Stop signs | 35 / 35 |
| Traffic lights | 29 / 35 |
| Image without object | 1 / 1 |
| **Total** | **92 %** |

Known limits: small, distant traffic lights are sometimes missed, and the colour of some
lights is not recognised (classified as "unknown", and a few red lights gave "go").
Next steps: better colour classification and tests with the real camera on the car.

## Run it

```bash
pip install opencv-python numpy
python server_cv.py          # start the vision server
python test_client_cv.py     # in another terminal: send test images or webcam frames
python build_image_bank.py   # build the test image bank (not included in this repository)
python evaluate_cv.py        # run the evaluation on the degraded image set
```

The YOLOv8n model must first be exported to ONNX (for example with the `ultralytics`
package: `yolo export model=yolov8n.pt format=onnx`) and placed next to the scripts.

## Tech

Python · OpenCV · YOLOv8n (ONNX) · HTTP / MJPEG · Arduino Uno R4 WiFi
