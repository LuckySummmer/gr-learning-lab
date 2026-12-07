"""PyTorch Residual Quantized VAE (RQ-VAE) with K-means codebook init and 4th-digit disambiguation."""

from __future__ import annotations

import numpy as np
from gr_lab.rq_kmeans import assign_disambiguation_codes

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows importing in CPU-only/no-torch environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:
        raise ImportError("RQ-VAE 需要 PyTorch，请先在云端/本地安装 torch。")


if nn is not None:

    class VectorQuantizerLayer(nn.Module):
        def __init__(self, codebook_size: int = 256, dim: int = 64, beta: float = 0.25) -> None:
            super().__init__()
            self.codebook_size = codebook_size
            self.dim = dim
            self.beta = beta
            self.embedding = nn.Embedding(codebook_size, dim)
            nn.init.uniform_(self.embedding.weight, -1.0 / codebook_size, 1.0 / codebook_size)
            self.register_buffer("initialized", torch.tensor(False))

        @torch.no_grad()
        def kmeans_init(self, x: torch.Tensor, n_iters: int = 20) -> None:
            """Initialize codebook centers via k-means on latent vectors to prevent collapse."""
            n = x.shape[0]
            k = min(self.codebook_size, n)
            perm = torch.randperm(n, device=x.device)[:k]
            centers = x[perm].clone()
            for _ in range(n_iters):
                dists = torch.cdist(x, centers)
                assign = dists.argmin(dim=1)
                for c in range(k):
                    mask = assign == c
                    if mask.any():
                        centers[c] = x[mask].mean(dim=0)
            self.embedding.weight.data[:k].copy_(centers)
            self.initialized.fill_(True)

        def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if self.training and not bool(self.initialized.item()):
                self.kmeans_init(z.detach())

            # Squared Euclidean distance: [B, K]
            w = self.embedding.weight
            dists = (
                z.pow(2).sum(dim=1, keepdim=True)
                + w.pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * (z @ w.t())
            )
            codes = dists.argmin(dim=1)
            z_q = self.embedding(codes)

            commit_loss = F.mse_loss(z_q.detach(), z)
            codebook_loss = F.mse_loss(z_q, z.detach())
            vq_loss = codebook_loss + self.beta * commit_loss

            # Straight-through estimator
            z_q_st = z + (z_q - z).detach()
            return z_q_st, codes, vq_loss

    class RQVAE(nn.Module):
        """3-layer RQ-VAE matching Phase 1 spec (3 layers x 256 codebook + 1 disambiguation digit)."""

        def __init__(
            self,
            input_dim: int,
            hidden_dims: tuple[int, ...] = (256, 128),
            latent_dim: int = 64,
            n_layers: int = 3,
            codebook_size: int = 256,
            beta: float = 0.25,
        ) -> None:
            super().__init__()
            self.n_layers = n_layers
            self.codebook_size = codebook_size

            enc_layers: list[nn.Module] = []
            prev = input_dim
            for h in hidden_dims:
                enc_layers.extend([nn.Linear(prev, h), nn.ReLU()])
                prev = h
            enc_layers.append(nn.Linear(prev, latent_dim))
            self.encoder = nn.Sequential(*enc_layers)

            self.quantizers = nn.ModuleList(
                [VectorQuantizerLayer(codebook_size=codebook_size, dim=latent_dim, beta=beta) for _ in range(n_layers)]
            )

            dec_layers: list[nn.Module] = []
            prev = latent_dim
            for h in reversed(hidden_dims):
                dec_layers.extend([nn.Linear(prev, h), nn.ReLU()])
                prev = h
            dec_layers.append(nn.Linear(prev, input_dim))
            self.decoder = nn.Sequential(*dec_layers)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            z = self.encoder(x)
            residual = z
            z_q_total = torch.zeros_like(z)
            codes_list: list[torch.Tensor] = []
            total_vq_loss = torch.tensor(0.0, device=x.device)

            for quantizer in self.quantizers:
                z_q_i, code_i, vq_loss_i = quantizer(residual)
                residual = residual - z_q_i
                z_q_total = z_q_total + z_q_i
                codes_list.append(code_i)
                total_vq_loss = total_vq_loss + vq_loss_i

            x_hat = self.decoder(z_q_total)
            recon_loss = F.mse_loss(x_hat, x)
            codes = torch.stack(codes_list, dim=1)
            return x_hat, codes, recon_loss, total_vq_loss


def train_rqvae(
    X: np.ndarray,
    n_layers: int = 3,
    codebook_size: int = 256,
    latent_dim: int = 64,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 1e-3,
    beta: float = 0.25,
    seed: int = 42,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train RQ-VAE on item embeddings and return (4-digit Semantic IDs, reconstructed X)."""
    _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    x_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    model = RQVAE(
        input_dim=x_tensor.shape[1],
        latent_dim=latent_dim,
        n_layers=n_layers,
        codebook_size=codebook_size,
        beta=beta,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dataset = torch.utils.data.TensorDataset(x_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Full-batch K-means init on encoder outputs before epoch 1
    model.train()
    with torch.no_grad():
        init_x = x_tensor[: min(len(x_tensor), 4096)].to(dev)
        z = model.encoder(init_x)
        res = z
        for q in model.quantizers:
            q.kmeans_init(res)
            z_q, _, _ = q(res)
            res = res - z_q

    for _ in range(epochs):
        model.train()
        for (batch_x,) in loader:
            batch_x = batch_x.to(dev)
            _, _, recon_loss, vq_loss = model(batch_x)
            loss = recon_loss + vq_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    all_codes: list[np.ndarray] = []
    all_recon: list[np.ndarray] = []
    eval_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (batch_x,) in eval_loader:
            x_hat, codes, _, _ = model(batch_x.to(dev))
            all_codes.append(codes.cpu().numpy())
            all_recon.append(x_hat.cpu().numpy())

    codes_3layer = np.concatenate(all_codes, axis=0)
    recon = np.concatenate(all_recon, axis=0)
    codes_4layer = assign_disambiguation_codes(codes_3layer)
    return codes_4layer, recon
