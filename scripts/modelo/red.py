"""Red del detector de agua.

Un transformer de visión pequeño (TIPS ViT-S/14, de Google DeepMind) entiende la
escena y una rama convolucional ligera conserva el detalle de las orillas. El
decodificador junta ambos y da la probabilidad de agua a la mitad de la
resolución de entrada.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 14
GRID = 32  # la incrustación de posición original es de 32 × 32


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.g1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.g2 = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.g1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.g2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViT(nn.Module):
    """Codificador de TIPS. Entrada RGB en 0..1, sin normalizar."""

    def __init__(self, dim=384, depth=12, heads=6):
        super().__init__()
        self.dim = dim
        self.patch = nn.Conv2d(3, dim, PATCH, PATCH)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.reg = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + GRID * GRID, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def load_tips(self, path):
        """Pesos originales (.npz) publicados por los autores de TIPS."""
        names = {
            'patch_embed.proj.': 'patch.', 'cls_token': 'cls', 'register_tokens': 'reg', 'pos_embed': 'pos',
            'attn.qkv': 'qkv', 'attn.proj': 'proj', 'ls1.gamma': 'g1', 'ls2.gamma': 'g2', 'mlp.': '',
        }
        state = {}
        with np.load(path, allow_pickle=False) as weights:
            for key in weights.files:
                if key == 'mask_token':
                    continue
                name = key
                for old, new in names.items():
                    name = name.replace(old, new)
                state[name] = torch.from_numpy(weights[key])
        self.load_state_dict(state)
        return self

    def positions(self, h, w):
        """Incrustación de posición para una rejilla de h × w teselas."""
        pos = self.pos[:, 1:]
        if (h, w) == (GRID, GRID):
            return pos
        pos = pos.reshape(1, GRID, GRID, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(h, w), mode='bilinear', align_corners=False, antialias=True)
        return pos.permute(0, 2, 3, 1).reshape(1, h * w, -1)

    def forward(self, x, layers, first=False):
        """Teselas de las capas pedidas; con `first`, también el símbolo de clase de cada una."""
        b, _, height, width = x.shape
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.positions(height // PATCH, width // PATCH)
        start = (self.cls + self.pos[:, :1]).expand(b, -1, -1)
        tokens = torch.cat([start, self.reg.expand(b, -1, -1), tokens], 1)
        out = []
        for i, block in enumerate(self.blocks, 1):
            tokens = block(tokens)
            if i in layers:
                normed = self.norm(tokens)
                out.append((normed[:, 2:], normed[:, :1]) if first else normed[:, 2:])
        return out


def conv(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = conv(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


def upsample(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode='bilinear', align_corners=False)


class Agua(nn.Module):
    LAYERS = (3, 6, 9, 12)

    def __init__(self, c=(24, 48, 96, 160)):
        super().__init__()
        self.vit = ViT()
        # Rama de detalle, a 1/2, 1/4 y 1/8 de la entrada
        self.s1 = nn.Sequential(conv(3, c[0], 2), conv(c[0], c[0]))
        self.s2 = nn.Sequential(conv(c[0], c[1], 2), conv(c[1], c[1]))
        self.s3 = nn.Sequential(conv(c[1], c[2], 2), conv(c[2], c[2]))
        # Decodificador
        self.red = nn.Conv2d(len(self.LAYERS) * self.vit.dim, c[3], 1)
        self.top = Residual(c[3])
        self.l8 = nn.Conv2d(c[3], c[2], 1)
        self.f8 = nn.Sequential(conv(2 * c[2], c[2]), Residual(c[2]))
        self.l4 = nn.Conv2d(c[2], c[1], 1)
        self.f4 = nn.Sequential(conv(2 * c[1], c[1]), Residual(c[1]))
        self.l2 = nn.Conv2d(c[1], c[0], 1)
        self.f2 = nn.Sequential(conv(2 * c[0], c[0]), conv(c[0], c[0]))
        self.out = nn.Conv2d(c[0], 1, 1)
        self.aux = nn.Conv2d(c[3], 1, 1)  # solo ayuda a entrenar
        nn.init.constant_(self.out.bias, -0.5)

    def forward(self, x, aux=False):
        """`x`: RGB en 0..1 con lados múltiplos de 14 y de 8. Devuelve logits a 1/2."""
        b, _, height, width = x.shape
        tokens = torch.cat(self.vit(x, self.LAYERS), -1).transpose(1, 2)
        tokens = tokens.reshape(b, -1, height // PATCH, width // PATCH)
        a = self.s1(x * 2 - 1)
        e = self.s2(a)
        g = self.s3(e)
        top = self.top(self.red(tokens))
        z = self.f8(torch.cat([upsample(self.l8(top), g), g], 1))
        z = self.f4(torch.cat([upsample(self.l4(z), e), e], 1))
        z = self.f2(torch.cat([upsample(self.l2(z), a), a], 1))
        z = self.out(z)
        return (z, self.aux(top)) if aux else z
