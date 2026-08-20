from ultralytics import YOLO
import multiprocessing

if __name__ == '__main__':

    multiprocessing.freeze_support()

    # Create a new YOLO model from scratch
    model = YOLO("yolo11n.yaml")
    data_path = r"D:\PythonProject\BadPixelDetection\ultralytics\ultralytics\cfg\datasets\NEU-DET.yaml"
    # Train the model using the 'coco8.yaml' dataset for 3 epochs
    results = model.train(data=data_path, epochs=50, imgsz=640)

    print("Training finished.")