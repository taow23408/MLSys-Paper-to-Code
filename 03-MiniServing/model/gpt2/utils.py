import json
import os
import re

import numpy as np
import torch

from .encoder import get_encoder


def load_gpt2_params_from_tf_ckpt(tf_ckpt_path, hparams, device="cuda"):
    import tensorflow as tf

    def set_in_nested_dict(d, keys, val):
        if not keys:
            return val
        if keys[0] not in d:
            d[keys[0]] = {}
        d[keys[0]] = set_in_nested_dict(d[keys[0]], keys[1:], val)
        return d

    params = {"blocks": [{} for _ in range(hparams["n_layer"])]}
    reader = tf.compat.v1.train.NewCheckpointReader(tf_ckpt_path)
    for name in reader.get_variable_to_shape_map():
        array = np.squeeze(reader.get_tensor(name))
        array = torch.as_tensor(array, dtype=torch.float32, device=device)
        name = name[len("model/") :]
        if name.startswith("h"):
            m = re.match(r"h([0-9]+)/(.*)", name)
            n = int(m[1])
            sub_name = m[2]
            set_in_nested_dict(params["blocks"][n], sub_name.split("/"), array)
        else:
            set_in_nested_dict(params, name.split("/"), array)

    return params


def load_encoder_hparams_and_params(model_size, models_dir, device="cuda"):
    assert model_size in ["124M", "355M", "774M", "1558M"]

    model_dir = os.path.join(models_dir, model_size)
    if not os.path.isfile(os.path.join(model_dir, "checkpoint")):
        raise FileNotFoundError(
            f"缺少 {model_dir} 下的 checkpoint。请先在项目根目录运行 python download_weights.py。"
        )
    import tensorflow as tf

    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    if not tf_ckpt_path:
        raise FileNotFoundError(f"No local GPT-2 checkpoint in {model_dir}")

    encoder = get_encoder(model_size, models_dir)
    with open(os.path.join(model_dir, "hparams.json"), encoding="utf-8") as f:
        hparams = json.load(f)
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, hparams, device=device)

    return encoder, hparams, params
