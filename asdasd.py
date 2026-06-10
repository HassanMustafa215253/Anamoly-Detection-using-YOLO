from multiprocessing import freeze_support




if __name__ == '__main__':
    freeze_support()
    from ultralytics import YOLO

    model = YOLO("yolov8s-cls.pt")  # load a pretrained model (recommended for training)
    results = model.train(
        data="Split_Aitex",
        epochs=80,
        imgsz=224,
        batch=16,
        device=0,
        workers=0,
        patience=20
    )


    
    
    


