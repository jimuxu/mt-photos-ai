import os
import sys
import numpy as np
from PIL import Image, ImageFile
from typing import Union, List
import onnxruntime
ImageFile.LOAD_TRUNCATED_IMAGES = True

current_folder = os.path.dirname(os.path.abspath(__file__))
import bert_tokenizer as bert


def join_path(folder_path, file_name):
    return os.path.join(folder_path, file_name)


model_folder_path = join_path(current_folder, "utils")
img_onnx_model_path = join_path(model_folder_path, "vit-b-16.img.fp32.onnx")
txt_onnx_model_path = join_path(model_folder_path, "vit-b-16.txt.fp32.onnx")
img_rknn_model_path = join_path(model_folder_path, "vit-b-16.img.rknn")
txt_rknn_model_path = join_path(model_folder_path, "vit-b-16.txt.rknn")
RKNN_DEVICE = os.getenv("RKNN_DEVICE", "on") == "on"

IMG_SIZE = 224

_tokenizer = bert.FullTokenizer()
mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def single_image_transform(image, image_size):
    image = Image.fromarray(np.uint8(image)).resize((image_size, image_size), Image.BICUBIC)
    image = np.array(Image.fromarray(np.uint8(image)).convert('RGB'))
    image = np.array(image, dtype=np.float32) / 255.0
    image = (image - mean) / std
    return image.astype(np.float32)


def image_processor(image_batch, image_size=224):
    transformed_batch = [single_image_transform(img, image_size) for img in image_batch]
    transformed_batch = np.array(transformed_batch, dtype=np.float32)  # Shape would be (N, H, W, C)

    # Reorder dimensions to (N, C, H, W)
    transformed_batch = np.transpose(transformed_batch, (0, 3, 1, 2))

    return transformed_batch


def tokenize_numpy(texts: Union[str, List[str]], context_length: int = 52) -> np.ndarray:
    """
    Returns the tokenized representation of given input string(s)
    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize
    context_length : int
        The context length to use; all baseline models use 52 as the context length
    Returns
    -------
    A two-dimensional numpy array containing the resulting tokens, shape = [number of input strings, context_length]
    """
    if isinstance(texts, str):
        texts = [texts]

    all_tokens = []
    for text in texts:
        all_tokens.append([_tokenizer.vocab['[CLS]']] + _tokenizer.convert_tokens_to_ids(_tokenizer.tokenize(text))[
                                                        :context_length - 2] + [_tokenizer.vocab['[SEP]']])

    result = np.zeros((len(all_tokens), context_length), dtype=np.int64)

    for i, tokens in enumerate(all_tokens):
        assert len(tokens) <= context_length
        result[i, :len(tokens)] = np.array(tokens)

    return result


class RknnClipSession(object):
    """Minimal onnxruntime-like wrapper around RKNNLite for CLIP models."""

    def __init__(self, rknn_path, is_image):
        import threading
        from rknnlite.api import RKNNLite
        self.is_image = is_image
        self.rknn_path = rknn_path
        self._lock = threading.Lock()
        self._lite = RKNNLite()
        if self._lite.load_rknn(rknn_path) != 0:
            raise RuntimeError("load_rknn failed: %s" % rknn_path)
        if self._lite.init_runtime() != 0:
            raise RuntimeError("init_runtime failed: %s" % rknn_path)
        print("[clip] RKNN loaded %s" % rknn_path, flush=True)

    def run(self, output_names, feed):
        x = np.asarray(next(iter(feed.values())))
        if self.is_image:
            x = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)).astype(np.float32))
        else:
            x = np.ascontiguousarray(x)
        with self._lock:
            r = self._lite.inference(inputs=[x])
        if r is None:
            raise RuntimeError("rknn inference returned None")
        return [np.asarray(o) for o in r]


def load_img_model(use_dml):
    if RKNN_DEVICE and os.path.exists(img_rknn_model_path):
        try:
            return RknnClipSession(img_rknn_model_path, True)
        except Exception as e:
            print("[clip] img RKNN failed (%r), falling back to onnxruntime" % (e,), flush=True)
    img_sess_options = onnxruntime.SessionOptions()
    img_run_options = onnxruntime.RunOptions()
    img_run_options.log_severity_level = 2
    providers = ["CPUExecutionProvider"]
    if use_dml:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]

    return onnxruntime.InferenceSession(img_onnx_model_path,
                                        sess_options=img_sess_options,
                                        providers=providers)


def process_image(img, img_model):
    inputs = image_processor([img], image_size=IMG_SIZE)
    input = inputs[0:1, :, :, :]
    image_feature = img_model.run(["unnorm_image_features"], {"image": input})[0].tolist()[0]
    return image_feature


def load_txt_model(use_dml):
    if RKNN_DEVICE and os.path.exists(txt_rknn_model_path):
        try:
            return RknnClipSession(txt_rknn_model_path, False)
        except Exception as e:
            print("[clip] txt RKNN failed (%r), falling back to onnxruntime" % (e,), flush=True)
    txt_sess_options = onnxruntime.SessionOptions()
    txt_run_options = onnxruntime.RunOptions()
    txt_run_options.log_severity_level = 2
    providers = ["CPUExecutionProvider"]
    if use_dml:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    return onnxruntime.InferenceSession(txt_onnx_model_path,
                                        sess_options=txt_sess_options,
                                        providers=providers)


def process_txt(txt, text_model):
    input = tokenize_numpy([txt], 52)
    embeddings = text_model.run(["unnorm_text_features"], {"text": input})[0].tolist()[0]
    return embeddings
