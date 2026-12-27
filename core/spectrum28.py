"""Request-local hidden-state prediction for 28-step Euler presets."""
from collections import deque

import numpy as np
import torch
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.moss_image.model import modulated_rms_norm


class Spectrum28:
    def __init__(self, net, mode, *, moss):
        self.net = net
        self.moss = moss
        self.history = {True: deque(maxlen=8), False: deque(maxlen=8)}
        self.predicted = set()
        if mode == 'speed':
            self.predicted = {6, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23, 25}
        elif mode == 'safe':
            self.predicted = set(range(12 if moss else 8, 25, 2))

    @staticmethod
    def forecast(history, step):
        indices = np.array([index for index, _ in history])
        design = np.polynomial.chebyshev.chebvander(indices * 2 / 27 - 1, 4)
        target = np.polynomial.chebyshev.chebvander(step * 2 / 27 - 1, 4)[0]
        weights = design @ np.linalg.solve(design.T @ design + 0.1 * np.eye(5), target)
        ratio = (step - indices[-1]) / (indices[-1] - indices[-2])
        weights[-2:] += [-ratio, 1 + ratio]
        result = torch.zeros_like(history[-1][1], dtype=torch.float32)
        for (_, feature), weight in zip(history, weights):
            result.add_(feature, alpha=float(weight) * 0.5)
        return result.to(history[-1][1].dtype)

    def project(self, hidden, x, sigma):
        net = self.net
        if self.moss:
            vec = net.time_embedding(timestep_embedding(sigma, 256).to(x.dtype))
            shift, scale = net.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)
            norm = modulated_rms_norm(hidden, net.final_norm_video, scale, shift)
            return net.final_linear_video(norm).transpose(1, 2).reshape_as(x)
        vec, ada = net.t_embedder[1](net.t_embedder[0](sigma[:, None]).to(x.dtype))
        out = net.final_layer(hidden, net.t_embedding_norm(vec), adaln_lora_B_T_3D=ada)
        return net.unpatchify(out)

    def evaluate(self, step, positive, x, sigma, context, options):
        if not self.predicted:
            return self.net(x, sigma, context, transformer_options=options).float()
        history = self.history[positive]
        if step in self.predicted:
            return self.project(self.forecast(history, step), x, sigma).float()

        def record(module, inputs, output):
            feature = output[:, : x.shape[-1] * x.shape[-2]].clone() if self.moss else inputs[0].detach()
            history.append((step, feature))

        layer = self.net.layers[-1] if self.moss else self.net.final_layer
        with layer.register_forward_hook(record):
            return self.net(x, sigma, context, transformer_options=options).float()
