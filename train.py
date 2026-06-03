from src.model import train_and_save_model


def main():
    model_path, accuracy, report = train_and_save_model()
    print(f"Saved model to: {model_path}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(report)


if __name__ == "__main__":
    main()
