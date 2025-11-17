"""Streamlit app for running MindSpore LeNet inference on PNG images."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from mindspore import Tensor, context, ops
from mindspore.common import dtype as mstype
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from src.config import mnist_cfg
from src.lenet import LeNet5

MEAN = 0.1307
STD = 0.3081
IMAGE_SIZE = (mnist_cfg.image_height, mnist_cfg.image_width)
DEVICE_CHOICES: Tuple[str, ...] = ("CPU", "GPU", "Ascend")
RESAMPLE_METHOD = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


@st.cache_resource(show_spinner=False)
def load_lenet_model(ckpt_path: str, device_target: str) -> LeNet5:
    """Load LeNet5 parameters from checkpoint with caching."""
    context.set_context(mode=context.GRAPH_MODE, device_target=device_target)
    network = LeNet5(num_class=mnist_cfg.num_classes)
    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(network, param_dict)
    network.set_train(False)
    return network


def _checkpoint_sort_key(path: Path) -> Tuple[int, ...]:
    numbers = [int(num) for num in re.findall(r"\d+", path.stem)]
    if not numbers:
        return (0,)
    return tuple(numbers)


def find_latest_checkpoint(search_dir: Path = Path("ckpt")) -> str:
    """Return the numerically latest ckpt file path if available."""
    if not search_dir.exists():
        return ""
    candidates = list(search_dir.glob("*.ckpt"))
    if not candidates:
        return ""
    latest = max(candidates, key=_checkpoint_sort_key)
    return str(latest)


def preprocess_image(image: Image.Image, invert_colors: bool) -> Tuple[Tensor, Image.Image]:
    """Convert raw image to MindSpore tensor following training normalization."""
    grayscale = image.convert("L")
    if invert_colors:
        grayscale = ImageOps.invert(grayscale)
    resized = ImageOps.fit(grayscale, IMAGE_SIZE, method=RESAMPLE_METHOD)
    array = np.array(resized).astype(np.float32)
    normalized = (array / 255.0 - MEAN) / STD
    normalized = normalized.reshape(1, 1, IMAGE_SIZE[0], IMAGE_SIZE[1])
    tensor = Tensor(normalized, mstype.float32)
    return tensor, resized


def predict_digits(model: LeNet5, input_tensor: Tensor) -> np.ndarray:
    softmax = ops.Softmax(axis=1)
    probabilities = softmax(model(input_tensor))
    return probabilities.asnumpy().squeeze()


def format_topk(probabilities: np.ndarray, top_k: int = 3) -> Iterable[Tuple[int, float]]:
    ranked = np.argsort(probabilities)[::-1][:top_k]
    for idx in ranked:
        yield idx, float(probabilities[idx])


def main() -> None:
    st.set_page_config(page_title="MNIST PNG 推理", page_icon="🔢", layout="centered")
    st.title("推理图片尝试")
    st.write("上传一张手写数字的 PNG 图片，查看模型的预测结果。")

    default_ckpt = find_latest_checkpoint()
    with st.sidebar:
        st.header("推理配置")
        ckpt_path = st.text_input(
            "Checkpoint 路径",
            value=default_ckpt,
            help="填写 .ckpt 文件路径，默认使用 ckpt 目录下最新的模型。",
        )
        device_target = st.selectbox("推理设备", options=DEVICE_CHOICES, index=DEVICE_CHOICES.index("CPU"))
        # invert_colors = st.checkbox("反相颜色（白底黑字图片时勾选）", value=False)

    uploaded_file = st.file_uploader("上传 PNG 图片", type=["png"])  # 限定 PNG

    ckpt_file = Path(ckpt_path).expanduser() if ckpt_path else None
    model = None
    if ckpt_file and ckpt_file.is_file():
        try:
            model = load_lenet_model(str(ckpt_file), device_target)
        except Exception as exc:  # noqa: BLE001
            st.error(f"模型加载失败：{exc}")
    else:
        st.info("请在侧边栏指定有效的 .ckpt 模型文件路径。")

    if uploaded_file is not None:
        original_image = Image.open(uploaded_file)
        st.subheader("原始图片预览")
        st.image(original_image, width=256, caption="上传的 PNG 图像")

        tensor, resized = preprocess_image(original_image, invert_colors)
        st.subheader("送入模型的 32×32 图像")
        st.image(resized, width=128, clamp=True)

        if model is None:
            st.warning("模型尚未准备好，无法推理。")
            return

        with st.spinner("推理中..."):
            probabilities = predict_digits(model, tensor)

        predicted_digit = int(np.argmax(probabilities))
        confidence = probabilities[predicted_digit]
        st.success(f"预测结果：{predicted_digit}（置信度 {confidence * 100:.2f}%）")

        st.caption("Top-K 置信度：")
        for idx, prob in format_topk(probabilities, top_k=5):
            st.write(f"数字 {idx}：{prob * 100:.2f}%")
    else:
        st.warning("请上传一张 PNG 图片开始推理。")


if __name__ == "__main__":
    main()
