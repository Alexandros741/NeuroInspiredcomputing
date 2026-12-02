import sys


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "camera"
    if command == "train":
        from train import train_all
        architecture = sys.argv[2] if len(sys.argv) > 2 else "prokrastcnn"
        if len(sys.argv) > 3:
            raise SystemExit("Use: python main.py train [prokrastcnn|alexnet|googlenet]")
        return train_all(architecture=architecture)
    if command == "export":
        from export import export_from_args
        return export_from_args(sys.argv[2:])
    if command != "camera":
        raise SystemExit(
            "Use: python main.py [camera|"
            "train [prokrastcnn|alexnet|googlenet]|"
            "export [checkpoint-name [output-name]]]"
        )

    from camera import run_camera
    from classifier import Classifier

    classifier = Classifier()
    if not classifier:
        print("No ONNX models found. Run training and export first.")
    return run_camera(classifier)


if __name__ == "__main__":
    main()
