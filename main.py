from ultralytics.models.yolo import YOLO


def aaaaa():
    # Load a pre-trained YOLOv8 nano model
    model = YOLO("yolov8n.pt")

    # Train on the tilapia dataset
    results = model.train(
        data="dataset/data.yaml",
        epochs=50,  # Start with 50, increase if needed
        imgsz=640,
        batch=16,  # Reduce to 8 if you get memory errors
        device="mps",  # Use your RTX 3070
        project="runs",
        name="tilapia_detection",
    )

    print("Training complete! Best model saved at:")
    print("runs/tilapia_detection/weights/best.pt")
    print(results)


if __name__ == "__main__":
    aaaaa()
