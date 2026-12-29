"""Train a world model that predicts latents: LeWorldModel (Maes et al. 2026), as in the paper. Needs a GPU with 8 GB, for 30 to 45 minutes.

    python train_latents.py --data data/noise-1 --out models/latent-noise-one-1.pt
    python train_latents.py --data data/noise-1 --inputs both --encoder models/latent-noise-one-1.pt --out models/latent-noise-both-1.pt

Instead of data/noise-1, hub:noise:1 uses our published drives. To try the program on a CPU, use a few drives (simulate.py train --transitions 5000) and --steps 10.

The first command trains the image encoder together with a predictor that sees one image. The second one keeps this encoder as it is and trains
another predictor on its latents, in 5 to 7 minutes: "frames" sees three images, "both" also the two actions between them. So all predictors are read
in the same latents.

The model itself is in driveeffect/example.py. Added here is what only the training needs. SIGReg and the dropout follow
https://github.com/lucas-maes/le-wm (MIT license, see LICENSE-le-wm).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from driveeffect.example import DIM, Attention, ImageEncoder, LeWorldModel
from torch import nn

from drives import INPUTS, STEPS, batches, load

RATE, DECAY, SIGREG, DROPOUT = 5e-5, 1e-3, 0.03, 0.1


class SIGReg(nn.Module):
    """Keeps the latents close to a normal distribution, which prevents that all images get the same latent."""

    def __init__(self, knots=17, directions=1024):
        super().__init__()
        t, step = torch.linspace(0, 3, knots), 3 / (knots - 1)
        weights = torch.full((knots,), 2 * step)
        weights[[0, -1]] = step
        self.directions = directions
        self.register_buffer("t", t), self.register_buffer("normal", torch.exp(-t ** 2 / 2)), self.register_buffer("weights", weights * self.normal)

    def forward(self, z):
        """z [times, batch, DIM]"""
        a = torch.randn(z.shape[-1], self.directions, device=z.device)
        x = (z @ (a / a.norm(dim=0))).unsqueeze(-1) * self.t
        error = (x.cos().mean(-3) - self.normal) ** 2 + x.sin().mean(-3) ** 2
        return ((error @ self.weights) * z.shape[-2]).mean()


class TrainedEncoder(ImageEncoder):
    """The positions are learned on a grid of 16 x 16 and stretched to the 4 x 64 patches of our images."""

    def stretched(self):
        grid = self.position[:, 1:].reshape(1, 16, 16, DIM).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(4, 64), mode="bicubic", align_corners=False)
        return torch.cat((self.position[:, :1], grid.permute(0, 2, 3, 1).reshape(1, 256, DIM)), 1)

    def forward(self, x):
        x = torch.cat((self.cls.expand(len(x), -1, -1), self.patch(x).flatten(2).transpose(1, 2)), 1) + self.stretched()
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class TrainedAttention(Attention):
    def forward(self, x):
        q, k, v = (t.unflatten(-1, (16, 64)).transpose(1, 2) for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=DROPOUT if self.training else 0.0, is_causal=True)
        return self.to_out(x.transpose(1, 2).flatten(2))


def new_model(images):
    """LeWorldModel with dropout and with the initial weights of the original."""
    model = LeWorldModel(images)
    model.encoder = TrainedEncoder()
    for part in model.encoder.modules():
        if isinstance(part, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(part.weight, std=0.02), nn.init.zeros_(part.bias)
    nn.init.trunc_normal_(model.encoder.cls, std=0.02), nn.init.trunc_normal_(model.encoder.position, std=0.02)
    nn.init.normal_(model.predictor.pos_embedding)
    for block in model.predictor.transformer["layers"]:
        block.attn = TrainedAttention()
        block.attn.to_out.append(nn.Dropout(DROPOUT))
        block.mlp.net[3] = nn.Dropout(DROPOUT)
        block.mlp.net.append(nn.Dropout(DROPOUT))
        nn.init.zeros_(block.adaLN_modulation[1].weight), nn.init.zeros_(block.adaLN_modulation[1].bias)
    return model


def encoded(model, images):
    """Latents of gray images [n, 32, 512]."""
    x = images[:, None].expand(-1, 3, -1, -1).float() / 255
    mean, std = (x.new_tensor(v).view(3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return model.projector(model.encoder((x - mean) / std))


def predicted(model, latents, actions):
    """Next latent from the latents [n, images, DIM] and the actions [n, images, 2], both oldest first."""
    x = model.predictor(latents, model.action_encoder(actions))
    return model.pred_proj(x.flatten(0, 1)).unflatten(0, x.shape[:2])[:, -1]


def loss_of(model, sigreg, now, following, action):
    """Error of the predicted latent plus SIGReg, for one image [n, 32, 512] and the next one."""
    with torch.autocast(now.device.type, dtype=torch.bfloat16):
        z = encoded(model, torch.stack((now, following), 1).flatten(0, 1)).unflatten(0, (-1, 2))
        guess = predicted(model, z[:, :1], action[:, None])
    error = ((guess.float() - z[:, 1].float()) ** 2).mean()
    return error + SIGREG * sigreg(z.float().transpose(0, 1)), error


def train(data, inputs, seed, steps, device, encoder=None):
    d, (images, actions) = load(data), INPUTS[inputs]
    store = torch.from_numpy(d["images"]).to(device)
    before, after, driven = (torch.from_numpy(d[k]).to(device) for k in ("before", "after", "actions"))
    before, driven = before[:, 3 - images:], driven[:, 3 - images:].clone()
    driven[:, :images - actions] = 0  # "frames" does not receive the two previous actions
    torch.manual_seed(seed)
    model = new_model(images)
    if encoder:
        model.encoder = ImageEncoder()
        model.load_state_dict({k: v for k, v in encoder.items() if k.startswith(("encoder.", "projector."))}, strict=False)
        model.encoder.requires_grad_(False), model.projector.requires_grad_(False)
    model, sigreg = model.to(device).train(), SIGReg().to(device)
    if encoder:
        model.encoder.eval(), model.projector.eval()
        with torch.inference_mode():
            print(f"Computing the latents of {len(store):,} images, once (seconds on a GPU, minutes on a CPU)", flush=True)
            latents = torch.cat([encoded(model, x) for x in store.split(512)])
        latents = latents.clone()  # a normal tensor again
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer, began = torch.optim.AdamW(trained, lr=RATE, weight_decay=DECAY), time.time()
    for step, rows in enumerate(batches(len(after), seed, steps), 1):
        rows = torch.from_numpy(rows).to(device)
        if encoder:
            with torch.autocast(device, dtype=torch.bfloat16):
                guess = predicted(model, latents[before[rows]], driven[rows])
            loss = error = ((guess.float() - latents[after[rows]]) ** 2).mean()
        else:
            loss, error = loss_of(model, sigreg, store[before[rows, 0]], store[after[rows]], driven[rows, 0])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 500 == 0 or step == steps:
            print(json.dumps({"step": step, "prediction_error": round(error.item(), 5), "minutes": round((time.time() - began) / 60, 1)}), flush=True)
    state = model.state_dict()
    if not encoder:
        state["encoder.position"] = model.encoder.stretched().detach()  # as driveeffect expects it
    return {k: v.cpu() for k, v in state.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder of simulate.py or highd.py, or for example hub:noise:1 for our published drives")
    p.add_argument("--inputs", choices=tuple(INPUTS), default="one", help="one image, three images, or three images and the two actions between them")
    p.add_argument("--encoder", type=Path, help="model with one image whose encoder is kept")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=STEPS, help=f"training steps, {STEPS:,} in the paper. table1.py leaves out models with fewer")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.inputs != "one" and not a.encoder:
        p.error("Models with three images need --encoder")
    encoder = torch.load(a.encoder, map_location="cpu", weights_only=True)["model"] if a.encoder else None
    state = train(a.data, a.inputs, a.seed, a.steps, "cuda" if torch.cuda.is_available() else "cpu", encoder)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "predicts": "latents", "inputs": a.inputs, "seed": a.seed, "data": a.data, "trained_steps": a.steps}, a.out)


if __name__ == "__main__":
    main()
