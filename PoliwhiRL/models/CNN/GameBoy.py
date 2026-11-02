# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torch.nn import functional as F

from PoliwhiRL.environment.obs_layout import N_GRID_CLASSES


def _make_norm(num_channels, max_groups=8):
    """GroupNorm with a sensible group count. BatchNorm is a known PPO
    pitfall: rollout-time batches (size N) differ from update-time batches
    (size W*N), and the running stats accumulate across mismatched dists,
    silently biasing the policy. GroupNorm is batch-size-independent."""
    num_groups = min(max_groups, num_channels)
    # Walk down until num_channels is divisible by num_groups.
    while num_channels % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


class TileGridResidualBlock(nn.Module):
    """Constant-resolution PRE-ACTIVATION residual block: GroupNorm -> ReLU ->
    3x3 conv on the branch, identity on the skip, and nothing after the add.
    Every body conv is stride 1 so the feature grid stays locked to the tile
    grid the stem established; the single downsample lives in TileGridCNN.down,
    where 2x2 tiles become the 16px metatile a player step moves.

    Pre-activation rather than ``relu(x + relu(norm(conv(x))))``: that post-
    activation form ReLU'd the residual stream after the first block, throwing
    away the signed patch content the linear stem deliberately keeps, and its
    branch could only ever ADD to the stream, never subtract. Here the skip
    carries the signed stem output through the whole body untouched."""

    def __init__(self, channels):
        super(TileGridResidualBlock, self).__init__()
        self.norm = _make_norm(channels)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        return x + self.conv(F.relu(self.norm(x)))


class TileGridCNN(nn.Module):
    """Tile-grid-aligned CNN -- the only image encoder this project builds.

    The stride-2 3x3 conv this stem replaces ran on a half-scaled frame, so its
    feature grid was aligned to neither the 8x8 Game Boy tile grid nor the 16x16
    metatile grid, and every later layer mixed partial tiles. Here the stem
    is a LINEAR PATCHIFY with kernel == stride == 4 scaled px == one 8x8 tile at
    scaling_factor 0.5: one output vector per tile, no overlap, and deliberately
    no norm and no activation (a norm would mix statistics across tiles, an
    activation would throw away the signed patch content before the body sees
    it).

    Alignment is measured, not assumed: the patch grid sits on the tile grid at
    offset (0,0) on 28/28 settled frames across 10/10 maps (SCX/SCY are 0 mod
    16), and the camera does NOT clamp on small maps -- it drives SCX/SCY
    negative and holds the player at a fixed screen cell -- so the alignment
    holds on interiors too.

    Receptive field: the patchify stem is exactly 1 tile, and the three stride-1
    3x3 body blocks add 2 scaled px of radius each, so after the body it is
    4 + 3*8 = 28 scaled px = exactly 7 tiles. The 2x2 stride-2 down adds one
    tile, so a metatile cell sees 8 tiles (32 scaled px).

    The down is kernel == stride == 2 with padding 0, NOT a 3x3 stride-2 conv:
    SCX/SCY are 0 mod 16, so metatile m covers tiles 2m and 2m+1 exactly, and a
    3x3/s2/p1 kernel would read tiles 2m-1..2m+1 -- one tile of the neighbouring
    metatile, lopsided to one side. 2x2/s2 makes each cell exactly one player
    step, the same patchify argument the stem makes for tiles.

    FLATTEN, do not pool. The screen is centred on the player and the camera
    never clamps, so a cell's grid position means a fixed direction-and-distance
    from the player; global pooling would discard exactly the information the
    alignment buys.

    Terrain grid. ``forward`` optionally takes the env's screen grid at one
    cell per player step, ``grid_shape`` = (H/8, W/8): a terrain-class id per
    cell (obs_layout.GRID_CLASSES: floor, grass, wall, water, door, ledge by
    direction, NPC, ...) and a visited-this-episode bit per cell. Each cell's
    class embedding (plus a learned "visited" vector) is added onto its 2x2
    tiles, so the body sees walls, doors and NPCs at the same positions as
    their pixels.
    """

    # One 8x8 Game Boy tile at scaling_factor 0.5 (160->80 and 144->72 are both
    # exact integer halvings), i.e. 4x4 scaled px.
    TILE_PX = 4
    # One player step (16px metatile) = 2x2 tiles = 8 scaled px.
    STEP_PX = 2 * TILE_PX

    def __init__(self, input_shape, output_dim):
        super(TileGridCNN, self).__init__()
        channels = int(input_shape[0])
        height = int(input_shape[1])
        width = int(input_shape[2])
        if height % self.TILE_PX != 0 or width % self.TILE_PX != 0:
            raise ValueError(
                "TileGridCNN cannot patchify input_shape "
                f"{(channels, height, width)}: the tile-grid stem needs each spatial side to "
                f"be a multiple of {self.TILE_PX} (one Game Boy tile at scaling_factor 0.5) "
                "and does not silently pad."
            )
        # Linear patchify: one vector per Game Boy tile, no norm, no activation.
        self.stem = nn.Conv2d(
            channels, 32, kernel_size=self.TILE_PX, stride=self.TILE_PX, padding=0
        )
        self.blocks = nn.ModuleList([TileGridResidualBlock(32) for _ in range(3)])
        # After this one feature cell == one player step (a 16px metatile).
        self.down = nn.Conv2d(32, 64, kernel_size=2, stride=2, padding=0)
        self.down_norm = _make_norm(64)
        self.squeeze = nn.Conv2d(64, 16, kernel_size=1)
        self.squeeze_norm = _make_norm(16)
        with torch.no_grad():
            sample_input = torch.zeros(1, *input_shape)
            sample_output = self._features(sample_input)
            self.flat_features = sample_output.view(1, -1).size(1)
        self.fc = nn.Linear(self.flat_features, output_dim)
        # Terrain grid -> stem width. Built last so the conv stride schedule
        # (and seeded init) of the image path is unchanged by it.
        self.grid_shape = (height // self.STEP_PX, width // self.STEP_PX)
        self.grid_class_emb = nn.Embedding(N_GRID_CLASSES, 32)
        self.grid_visited = nn.Parameter(torch.zeros(32))

    def _features(self, x, grid=None, visited=None):
        """stem (+ grid) -> body -> down -> squeeze, i.e. everything but the
        head. Split out of forward so the two alignment properties this design
        exists for -- tile isolation of the stem and translation equivariance
        of stem+body -- can be asserted on the grid itself."""
        x = self.stem(x)
        if grid is not None:
            # (B, H/8, W/8) class ids -> (B, 32, H/8, W/8)
            g = self.grid_class_emb(grid.long().clamp(0, N_GRID_CLASSES - 1))
            if visited is not None:
                g = g + visited.unsqueeze(-1) * self.grid_visited
            g = g.permute(0, 3, 1, 2).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            if g.shape[-2:] != x.shape[-2:]:
                # Only for a non-env image size (small test frames); at the
                # env's 72x80 the step grid is exactly 2x2 tiles per cell.
                g = F.interpolate(g, size=x.shape[-2:], mode="nearest")
            x = x + g
        for block in self.blocks:
            x = block(x)
        x = F.relu(self.down_norm(self.down(x)))
        return F.relu(self.squeeze_norm(self.squeeze(x)))

    def forward(self, x, grid=None, visited=None):
        # The screen arrives as uint8 0-255 and conv WEIGHT gradients scale with
        # the input magnitude, which at 0-255 dominated the shared grad-norm clip
        # and starved the trunk and heads (2026-10-23 review F10). Normalise once,
        # here, for every caller.
        x = x / 255.0
        x = self._features(x, grid, visited)
        x = x.view(-1, self.flat_features)
        return F.relu(self.fc(x))
