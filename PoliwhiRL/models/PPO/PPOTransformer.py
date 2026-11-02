# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from PoliwhiRL.environment import obs_layout as L
from PoliwhiRL.models.CNN.GameBoy import TileGridCNN


def _orthogonal_init(module, gain):
    """Orthogonal weight init with zero bias — standard PPO practice for
    keeping the policy near-uniform and the value head well-conditioned
    at initialisation."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.25)


class MemoryBlock(nn.Module):
    """Pre-LayerNorm Transformer-XL block over a sliding window of the last
    ``mem_len`` steps.

    Recency is a learned per-head bias on the attention scores, indexed by how
    many steps back a key is. Because that bias depends only on the query-key
    distance, a whole training segment is ONE causal attention call and gives
    exactly what single-step rollout computed for each of its frames: query i
    sees keys at distances 0..mem_len, and nothing from before an episode
    reset. The replay check in _minibatch.py relies on that equality.

    The memory carried between calls is this block's INPUT stream, detached
    (standard Transformer-XL). Slots that are all zeros are empty -- a fresh
    episode, or history cleared at a reset -- and are masked out, not attended
    as zero vectors.
    """

    def __init__(self, d_model, n_heads, mem_len, dropout=0.0):
        super().__init__()
        self.mem_len = int(mem_len)
        self.n_heads = int(n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        # Zero-init: no recency preference until the optimiser wants one.
        self.rel_bias = nn.Parameter(torch.zeros(self.n_heads, self.mem_len + 1))

    def forward(self, x, mem, reset_after=None):
        B, T, D = x.shape
        M = mem.size(1)
        ext = torch.cat([mem, x], dim=1)  # (B, M+T, D), key position p = j - M
        q, k, v = self.qkv(self.norm1(ext)).chunk(3, dim=-1)
        q = q[:, M:]

        def heads(t):
            return t.view(B, t.size(1), self.n_heads, D // self.n_heads).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)

        qpos = torch.arange(T, device=x.device)
        kpos = torch.arange(M + T, device=x.device) - M
        dist = qpos[:, None] - kpos[None, :]  # (T, M+T)
        window = (dist >= 0) & (dist <= self.mem_len)
        key_ok = torch.cat(
            [mem.abs().sum(-1) > 0, torch.ones(B, T, dtype=torch.bool, device=x.device)], dim=1
        )  # (B, M+T)
        visible = window[None] & key_ok[:, None, :]  # (B, T, M+T)
        cut = None
        if reset_after is not None:
            # cut[b, i] = last segment position < i whose episode ended; query i
            # may only see keys after it (the rollout cleared its history there).
            r = reset_after.to(torch.bool)
            idx = torch.where(
                r, qpos[None].expand(B, T), torch.full_like(r, -M - 1, dtype=torch.long)
            )
            last_reset = torch.cummax(idx, dim=1).values  # last reset at or before i
            cut = torch.cat([torch.full_like(last_reset[:, :1], -M - 1), last_reset[:, :-1]], dim=1)
            visible = visible & (kpos[None, None, :] > cut[:, :, None])
        bias = self.rel_bias[:, dist.clamp(0, self.mem_len)]  # (H, T, M+T)
        mask = bias[None].masked_fill(~visible[:, None], float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).reshape(B, T, D)
        y = x + self.out(attn)
        y = y + self.ffn(self.norm2(y))

        new_mem = ext[:, -self.mem_len :]
        if reset_after is not None and bool(reset_after.any()):
            # Clear everything at or before the segment's last reset.
            last = (
                torch.where(
                    reset_after.to(torch.bool),
                    qpos[None].expand(B, T),
                    torch.full((B, T), -M - 1, dtype=torch.long, device=x.device),
                )
                .max(dim=1)
                .values
            )  # (B,)
            mpos = torch.arange(T - self.mem_len, T, device=x.device)
            keep = mpos[None, :] > last[:, None]
            new_mem = new_mem * keep[:, :, None]
        return y, new_mem.detach()


class EventMemoryReader(nn.Module):
    """Cross-attention from the trunk's output to the episode's event log
    (obs_layout EVENTS section). Slots are encoded from their raw
    descriptors on every forward, so the gradient reaches every slot however
    old it is. A learned null slot is always visible, so an empty log is
    well-defined."""

    def __init__(self, d_model, n_heads, map_dim):
        super().__init__()
        self.type_emb = nn.Embedding(L.N_EVENT_TYPES, d_model)
        self.detail_emb = nn.Embedding(L.EVENT_DETAIL_VOCAB, d_model)
        self.map_proj = nn.Linear(map_dim, d_model)
        self.num_proj = nn.Linear(3, d_model)  # x, y, age
        self.slot_norm = nn.LayerNorm(d_model)
        self.null = nn.Parameter(torch.zeros(1, 1, d_model))
        self.query_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

    def forward(self, h, events, map_emb):
        """h: (N, d_model); events: (N, EVENT_SLOTS * EVENT_FIELDS); map_emb:
        the RAM branch's map-id embedding, shared so a map means the same
        thing in the current-map input and in a memory slot (passed in rather
        than registered here, so the state_dict holds it once)."""
        ev = events.view(events.size(0), L.EVENT_SLOTS, L.N_EVENT_FIELDS)
        kind = ev[..., 0].long().clamp(0, L.N_EVENT_TYPES - 1)
        slots = (
            self.type_emb(kind)
            + self.map_proj(map_emb(ev[..., 1].long().clamp(0, L.MAP_VOCAB - 1)))
            + self.num_proj(ev[..., 2:5])
            + self.detail_emb(ev[..., 5].long().clamp(0, L.EVENT_DETAIL_VOCAB - 1))
        )
        slots = torch.cat([self.null.expand(ev.size(0), 1, -1), self.slot_norm(slots)], dim=1)
        empty = torch.cat([torch.zeros_like(kind[:, :1], dtype=torch.bool), kind == 0], dim=1)
        q = self.query_norm(h).unsqueeze(1)
        out, _ = self.attn(q, slots, slots, key_padding_mask=empty, need_weights=False)
        return h + out.squeeze(1)


class RAMEncoder(nn.Module):
    """MLP over the typed non-image inputs: the scalar features, the story
    flags, and embeddings of the current map id and music track (categories,
    so they are looked up rather than fed as magnitudes)."""

    MAP_DIM = 16
    BGM_DIM = 16

    def __init__(self, output_dim, hidden_dim=128):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.map_emb = nn.Embedding(L.MAP_VOCAB, self.MAP_DIM)
        self.bgm_emb = nn.Embedding(L.BGM_VOCAB, self.BGM_DIM)
        in_dim = L.N_SCALARS + L.N_FLAGS + self.MAP_DIM + self.BGM_DIM
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
        )

    def forward(self, ram):
        cat = ram[:, L.CATEGORICAL].long()
        x = torch.cat(
            [
                ram[:, L.SCALARS],
                ram[:, L.FLAGS],
                self.map_emb(cat[:, 0].clamp(0, L.MAP_VOCAB - 1)),
                self.bgm_emb(cat[:, 1].clamp(0, L.BGM_VOCAB - 1)),
            ],
            dim=-1,
        )
        return self.net(x)


class PPOTransformer(nn.Module):
    """
    (screen, observation vector) -> image + RAM encoders -> fused d_model ->
    short-term memory blocks -> event-memory read -> actor / critic heads,
    plus an auxiliary head that predicts the next action outcome.

    Two memories, for two time scales:
      * ``mem_len`` steps of short-term context in the MemoryBlocks (what just
        happened on screen), carried by the caller as per-layer tensors:
        reset at episode start, carried across rollout steps, snapshotted at
        segment starts for replay at update time;
      * the event log (obs_layout EVENTS), which rides in the observation and
        reaches back thousands of steps.
    """

    def __init__(
        self,
        input_shape,
        action_size,
        ram_dim,
        d_model=128,
        d_ram=128,
        n_heads=4,
        num_layers=2,
        dropout=0.0,
        mem_len=64,
        ram_hidden_dim=128,
        **kwargs,
    ):
        super().__init__()
        if int(ram_dim) != L.OBS_DIM:
            raise ValueError(f"ram_dim {ram_dim} != obs_layout.OBS_DIM {L.OBS_DIM}")
        self.action_size = action_size
        self.input_shape = input_shape
        self.ram_dim = int(ram_dim)
        self.d_model = d_model
        self.d_ram = d_ram
        self.num_layers = num_layers
        self.mem_len = mem_len
        self.ram_hidden_dim = int(ram_hidden_dim)

        self.cnn = TileGridCNN(input_shape, d_model)
        self.ram_encoder = RAMEncoder(d_ram, hidden_dim=self.ram_hidden_dim)
        self.fuse = nn.Linear(d_model + d_ram, d_model)
        self.blocks = nn.ModuleList(
            [MemoryBlock(d_model, n_heads, mem_len, dropout) for _ in range(num_layers)]
        )
        self.events = EventMemoryReader(d_model, n_heads, RAMEncoder.MAP_DIM)
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_actor = nn.Linear(d_model, action_size)
        self.fc_critic = nn.Linear(d_model, 1)
        # Auxiliary: from (state, action) predict what the action will do
        # (obs_layout.OUTCOME_CLASSES). Dense, self-labelled supervision for
        # recognising walls, doors, NPCs and battles.
        self.outcome_head = nn.Sequential(
            nn.Linear(d_model + action_size, d_model),
            nn.GELU(),
            nn.Linear(d_model, L.N_OUTCOMES),
        )
        # The trunk output of the last forward, (B, T, d_model), for the
        # auxiliary loss.
        self.last_hidden = None

        self._reset_parameters()

    def _reset_parameters(self):
        hidden_gain = math.sqrt(2)
        for module in self.modules():
            if module is self.fc_actor or module is self.fc_critic:
                continue
            _orthogonal_init(module, hidden_gain)
        # Actor head: small gain (~0.01) → near-uniform initial action probs.
        _orthogonal_init(self.fc_actor, gain=0.01)
        _orthogonal_init(self.fc_critic, gain=1.0)

    def init_mems(self, batch_size, device):
        return [
            torch.zeros(batch_size, self.mem_len, self.d_model, device=device)
            for _ in range(self.num_layers)
        ]

    def predict_outcome(self, hidden, actions):
        """Logits over OUTCOME_CLASSES for taking ``actions`` (B, T) from
        ``hidden`` (B, T, d_model)."""
        a = F.one_hot(actions.long(), self.action_size).to(hidden.dtype)
        return self.outcome_head(torch.cat([hidden, a], dim=-1))

    def forward(self, x_image, x_ram, mems=None, reset_after=None):
        """Args:
        x_image:     (B, T, C, H, W) float — screen sequences.
        x_ram:       (B, T, OBS_DIM) float — observation vectors.
        mems:        per-layer list of (B, mem_len, d_model) or None.
        reset_after: (B, T) bool, optional. A true entry clears each layer's
                     history after that position, matching collection's
                     memory reset on episode end.

        Returns per-position action_probs (B, T, A), value (B, T, 1) and the
        new per-layer memories.
        """
        B, T = x_image.size()[:2]
        if mems is None:
            mems = self.init_mems(B, x_image.device)

        ram = x_ram.reshape(B * T, self.ram_dim)
        grid = ram[:, L.GRID_CLASS].reshape(B * T, L.GRID_ROWS, L.GRID_COLS)
        visited = ram[:, L.GRID_VISITED].reshape(B * T, L.GRID_ROWS, L.GRID_COLS)
        img = self.cnn(x_image.reshape(B * T, *self.input_shape), grid, visited)
        x = self.fuse(torch.cat([img, self.ram_encoder(ram)], dim=-1)).reshape(B, T, -1)

        new_mems = []
        for block, mem in zip(self.blocks, mems):
            x, nm = block(x, mem, reset_after=reset_after)
            new_mems.append(nm)

        h = self.events(x.reshape(B * T, -1), ram[:, L.EVENTS], self.ram_encoder.map_emb)
        h = self.final_norm(h).reshape(B, T, -1)
        self.last_hidden = h
        action_probs = torch.softmax(self.fc_actor(h), dim=-1)
        value = self.fc_critic(h)
        return action_probs, value, new_mems
