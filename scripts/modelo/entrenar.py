"""Entrena el detector de agua. Funciona en CPU (mejor con AMX) o en una GPU.

    python entrenar.py salida.pt --pasos 1000 --tips tips_oss_s14_highres_distilled_vision.npz \
        --grupo noaa:0.35:0.42-1.7:cenital fotos/noaa --grupo ladi:0.65:0.42-1.7 fotos/ladi
    python entrenar.py final.pt --pasos 600 --inicio salida.pt --grupo ... --grupo propias:0.35:0.25-1.25:cenital:exactas fotos/propias

Cada `--grupo` lleva nombre:peso:escalas[:cenital][:exactas] y su carpeta (ver datos.py).
En los grupos «exactos», marcados a mano al píxel, las orillas pesan más; en los
etiquetados por otro modelo pesan menos, porque ahí sus bordes no son fiables.
"""
import argparse
import copy
import math
import queue
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from datos import IGNORE, load_group, random_crop
from red import Agua


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('salida')
    p.add_argument('--pasos', type=int, default=1000)
    p.add_argument('--tips', help='pesos originales de TIPS ViT-S/14, para empezar de cero')
    p.add_argument('--inicio', help='pesos de un entrenamiento anterior')
    p.add_argument('--grupo', nargs=2, action='append', required=True, metavar=('AJUSTES', 'CARPETA'))
    p.add_argument('--lote', type=int, default=8)
    p.add_argument('--lado', type=int, default=448)
    p.add_argument('--lr', type=float, default=6e-5, help='última capa del codificador')
    p.add_argument('--lr-decodificador', type=float, default=1.5e-3)
    p.add_argument('--semilla', type=int, default=0)
    return p.parse_args()


def parameter_groups(model, lr_encoder, lr_decoder, decay=0.8, weight_decay=0.05):
    """Las primeras capas del codificador, más generales, se mueven menos que las últimas."""
    depth = len(model.vit.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith('vit.'):
            layer = depth if name.startswith('vit.norm') else int(name.split('.')[2]) + 1 if name.startswith('vit.blocks') else 0
            lr = lr_encoder * decay ** (depth - layer)
        else:
            lr = lr_decoder
        plain = p.ndim < 2 or name in ('vit.pos', 'vit.cls', 'vit.reg')
        groups.setdefault((lr, 0.0 if plain else weight_decay), []).append(p)
    return [{'params': ps, 'lr': lr, 'base': lr, 'weight_decay': wd} for (lr, wd), ps in groups.items()]


class Sampler:
    def __init__(self, specs, size, batch, seed):
        self.rng = random.Random(seed)
        self.size, self.batch = size, batch
        self.groups = []
        for settings, folder in specs:
            name, weight, scales, *flags = settings.split(':')
            wet, dry = [], []
            for item in load_group(folder):
                label = item[1][1]
                water = (label[label != IGNORE] > 127).mean() if (label != IGNORE).any() else 0
                (wet if water > 0.004 else dry).append(item)
            print(f'{name}: {len(wet)} fotos con agua y {len(dry)} sin ella', flush=True)
            self.groups.append((float(weight), wet, dry, tuple(map(float, scales.split('-'))), 'cenital' in flags, 'exactas' in flags))
        self.ready = queue.Queue(12)
        threading.Thread(target=self.work, daemon=True).start()

    def crop(self):
        _, wet, dry, scales, nadir, exact = self.rng.choices(self.groups, [g[0] for g in self.groups])[0]
        # Las fotos sin agua enseñan a no confundirse, pero como mucho son un tercio.
        share = min(len(dry) / (len(wet) + len(dry)), 1 / 3)
        item = self.rng.choice(dry if not wet or self.rng.random() < share else wet)
        # Se prefieren recortes con algo de cada clase, sin renunciar a los que son todo agua o todo tierra.
        for _ in range(6):
            x, y = random_crop(item, self.size, self.rng, scales, nadir)
            valid = y != IGNORE
            water = (y[valid] > 127).mean() if valid.any() else 0
            if valid.mean() > 0.35 and (0.03 < water < 0.97 or self.rng.random() < 0.3):
                break
        return x, y, float(exact)

    def work(self):
        while True:
            x, y, exact = zip(*(self.crop() for _ in range(self.batch)))
            self.ready.put((torch.from_numpy(np.stack(x)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(y)), torch.tensor(exact)))


def loss_fn(logits, aux, y, exact):
    valid = (y != IGNORE).float()[:, None]
    target = (y.float() / 254).clamp(max=1)[:, None] * valid
    exact = exact[:, None, None, None]
    hard = (target > 0.5).float()
    shore = ((F.max_pool2d(hard, 13, 1, 6) + F.max_pool2d(1 - hard, 13, 1, 6)) > 1).float()
    weight = valid * (exact * (1 + 3 * shore) + (1 - exact) * (1 - 0.6 * shore))
    logits = F.interpolate(logits.float(), size=y.shape[-2:], mode='bilinear', align_corners=False)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * weight).sum() / weight.sum().clamp_min(1)
    p = logits.sigmoid() * valid
    overlap = 2 * (p * target).sum((1, 2, 3)) + 50
    dice = 1 - overlap / ((p * p).sum((1, 2, 3)) + (target * target).sum((1, 2, 3)) + 50)
    # La salida auxiliar, muy reducida, obliga al codificador a separar agua y tierra por sí solo.
    small = F.adaptive_avg_pool2d(target, aux.shape[-2:])
    share = F.adaptive_avg_pool2d(valid, aux.shape[-2:])
    known = (share > 0.5).float()
    coarse = F.binary_cross_entropy_with_logits(aux.float(), small / share.clamp_min(0.1), reduction='none')
    return bce + 0.5 * dice.mean() + 0.3 * (coarse * known).sum() / known.sum().clamp_min(1)


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.semilla)
    sampler = Sampler(args.grupo, args.lado, args.lote, args.semilla)
    model = Agua()
    if args.inicio:
        model.load_state_dict(torch.load(args.inicio, map_location='cpu', weights_only=True))
    else:
        model.vit.load_tips(args.tips)
    model.to(device).train()
    # Media móvil de los pesos: es la que se guarda, más estable que los pesos del último paso.
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.lr_decodificador), betas=(0.9, 0.98))
    start, recent = time.time(), []
    for step in range(args.pasos):
        rate = min(1, (step + 1) / 60) * (0.485 * (1 + math.cos(math.pi * step / args.pasos)) + 0.03)
        for g in optimizer.param_groups:
            g['lr'] = g['base'] * rate
        x, y, exact = (t.to(device) for t in sampler.ready.get())
        with torch.autocast(device, dtype=torch.bfloat16):
            logits, aux = model(x.float() / 255, aux=True)
        loss = loss_fn(logits, aux, y, exact)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            mix = 1 - min(0.997, (step + 1) / (step + 10))
            for a, b in zip(average.state_dict().values(), model.state_dict().values()):
                a.lerp_(b, mix) if a.dtype.is_floating_point else a.copy_(b)
        recent = [*recent[-19:], loss.item()]
        if step % 20 == 19:
            pace = (time.time() - start) / (step + 1)
            print(f'{step + 1}: pérdida {np.mean(recent):.3f}, quedan {pace * (args.pasos - step - 1) / 60:.0f} min', flush=True)
        if step % 250 == 249 or step == args.pasos - 1:
            torch.save(average.state_dict(), args.salida)


if __name__ == '__main__':
    main()
