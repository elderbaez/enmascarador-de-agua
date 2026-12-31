"""Etiqueta fotos con un modelo grande, para entrenar con ellas el pequeño.

    python etiquetar.py tips_v2_oss_l14_vision.npz carpeta_dpt fotos/ladi

Usa TIPSv2 ViT-L/14 con la cabecera DPT de segmentación para ADE20K, publicados por sus
autores. Pasa la foto por teselas y guarda la probabilidad de agua en `etiquetas/`.
Falla cuando una tesela es solo agua lisa y turbia, sin nada alrededor: hay que repasar el
resultado y corregir esas fotos a mano antes de entrenar.
"""
import glob
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from red import PATCH, ViT

TILE, OVERLAP, LONG_SIDE = 448, 64, 832
WATER = [21, 26, 60, 109, 113, 128]  # agua, mar, río, piscina, cascada y lago, en ADE20K


class ResidualUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class Fusion(nn.Module):
    def __init__(self, c, first):
        super().__init__()
        self.main_unit = ResidualUnit(c)
        self.out_conv = nn.Conv2d(c, c, 1)
        if not first:
            self.residual_unit = ResidualUnit(c)

    def forward(self, x, skip=None):
        if skip is not None:
            x = x + self.residual_unit(F.interpolate(skip, size=x.shape[-2:], mode='bilinear', align_corners=False))
        return self.out_conv(F.interpolate(self.main_unit(x), scale_factor=2, mode='bilinear', align_corners=True))


class DPT(nn.Module):
    """Cabecera de segmentación. Los nombres son los de los archivos .npy originales."""

    def __init__(self, dim=1024, channels=(128, 256, 512, 1024), width=256, classes=150):
        super().__init__()
        self.reassemble = nn.Module()
        self.reassemble.readout_projects = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in channels)
        self.reassemble.out_projections = nn.ModuleList(nn.Conv2d(dim, c, 1) for c in channels)
        self.reassemble.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(channels[0], channels[0], 4, 4),
            nn.ConvTranspose2d(channels[1], channels[1], 2, 2),
            nn.Identity(),
            nn.Conv2d(channels[3], channels[3], 3, 2, 1),
        ])
        self.convs = nn.ModuleList(nn.Conv2d(c, width, 3, 1, 1, bias=False) for c in channels)
        self.fusion_blocks = nn.ModuleList(Fusion(width, i == 0) for i in range(4))
        self.project = nn.Conv2d(width, width, 3, 1, 1)
        self.segmentation_head = nn.Linear(width, classes)

    def load(self, folder):
        files = glob.glob(os.path.join(folder, '*.npy'))
        self.load_state_dict({os.path.basename(f)[:-4]: torch.from_numpy(np.load(f, allow_pickle=False)) for f in files})
        return self

    def forward(self, features, h, w):
        head, x = self.reassemble, None
        levels = []
        for i, (patches, first) in enumerate(features):
            t = torch.cat([patches, first.expand_as(patches)], -1)
            t = F.gelu(head.readout_projects[i](t), approximate='tanh')
            t = head.out_projections[i](t.transpose(1, 2).reshape(t.shape[0], -1, h, w))
            levels.append(self.convs[i](head.resize_layers[i](t)))
        for block, level in zip(self.fusion_blocks, reversed(levels)):
            x = block(level) if x is None else block(x, level)
        return self.segmentation_head(self.project(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def starts(length):
    n = 1 if length <= TILE else int(np.ceil((length - OVERLAP) / (TILE - OVERLAP)))
    return [round(i * (length - TILE) / max(1, n - 1)) // PATCH * PATCH for i in range(n)]


def water_probability(encoder, head, image):
    """`image`: RGB. Devuelve la probabilidad a la mitad de la resolución de trabajo."""
    height, width = image.shape[:2]
    scale = LONG_SIDE / max(height, width)
    w, h = (max(TILE, round(v * scale / PATCH) * PATCH) for v in (width, height))
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
    half, grid = TILE // 2, TILE // PATCH
    ramp = 1 - (torch.arange(half) + 0.5 - half / 2).abs() / (half / 2)
    window = (ramp[:, None] * ramp[None]).clamp_min(1e-3)
    total, weight = torch.zeros(h // 2, w // 2), torch.zeros(h // 2, w // 2)
    for top in starts(h):
        for left in starts(w):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                features = encoder(x[:, :, top:top + TILE, left:left + TILE], (6, 12, 18, 24), first=True)
                logits = head(features, grid, grid)
            logits = F.interpolate(logits.float(), size=(half, half), mode='bilinear', align_corners=False)
            area = (slice(top // 2, top // 2 + half), slice(left // 2, left // 2 + half))
            total[area] += logits.softmax(1)[0, WATER].sum(0) * window
            weight[area] += window
    return (total / weight.clamp_min(1e-6)).numpy()


@torch.no_grad()
def main(vit_weights, dpt_folder, folder):
    encoder = ViT(1024, 24, 16).load_tips(vit_weights).eval()
    head = DPT().load(dpt_folder).eval()
    os.makedirs(os.path.join(folder, 'etiquetas'), exist_ok=True)
    for path in sorted(glob.glob(os.path.join(folder, 'fotos', '*.jpg'))):
        target = os.path.join(folder, 'etiquetas', os.path.splitext(os.path.basename(path))[0] + '.png')
        if os.path.exists(target):
            continue
        water = water_probability(encoder, head, cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
        cv2.imwrite(target, np.minimum(254, np.round(water * 255)).astype(np.uint8))
        print(target, f'{water.mean():.0%} agua', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
