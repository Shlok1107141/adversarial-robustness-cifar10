from robustbench.utils import load_model


def get_model(name, model_dir, device):
    model = load_model(model_name=name, model_dir=model_dir, dataset="cifar10", threat_model="Linf")
    return model.to(device).eval()  # eval mode: BatchNorm uses running stats, no dropout
